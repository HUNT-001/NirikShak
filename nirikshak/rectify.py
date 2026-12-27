"""Camera photo -> straight, evenly lit 640x640 board image, using four ArUco corner markers.

A sheet carries four markers of DICT_4X4_50 next to the board corners. Marker id = 4 * sheet + corner
(0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left) and sheet = 2 * board + copy (copy 0 is the known-good
print, 1 the defective print). The inspector is told the BOARD, so it picks the right golden image. The copy is
only used to refuse a defective print as golden and to score test runs; it never influences a decision.

The markers fix position, rotation, tilt and scale. Uneven light is removed by dividing by the local paper white.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SIZE = 640                 # board image side in px, the scale the defect model was trained on
PAD = 10                   # px of bare margin kept around the board, so copper at its edge is compared like any other
MIN_SIDE = 480             # smallest board side in the photo, px; a reference photo needs SIZE
BOARD_MM, MARK_MM, GAP_MM = 150.0, 16.0, 6.0
MAX_SHEETS = 12            # 50 marker ids / 4
MAX_BEND = 14.0           # marker corners this far (board px) from a flat sheet: too bent to follow
MIN_FOCUS = 0.17           # edge steepness of the straightened board; simulated photos: 0.31 sharp, 0.13 badly blurred


@dataclass
class View:
    sheet: int | None                 # None: no marker at all
    img: np.ndarray | None = None     # rectified grey board, None if it could not be made
    problem: str = ""
    corners: np.ndarray | None = None  # board corners in the photo, 4x2
    side: float = 0.0                 # shortest board side in the photo, px

    @property
    def board(self) -> int | None:
        return None if self.sheet is None else self.sheet // 2

    @property
    def name(self) -> str:
        return "no-board" if self.sheet is None else f"board{self.sheet // 2}{'B' if self.sheet % 2 else 'A'}"


def marker_layout() -> np.ndarray:
    """Marker corners (4 markers x 4 corners x 2) in board pixels; the board covers 0..SIZE."""
    k = SIZE / BOARD_MM
    m, left, right, low = MARK_MM * k, -(GAP_MM + MARK_MM) * k, SIZE + GAP_MM * k, SIZE - MARK_MM * k
    sq = np.float32([[0, 0], [m, 0], [m, m], [0, m]])
    return np.stack([sq + np.float32(o) for o in ((left, 0), (right, 0), (right, low), (left, low))])


def dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def flatten_light(g: np.ndarray, block: int = 40) -> np.ndarray:
    """Divide by the paper white around each point (bright percentile per block, smoothed)."""
    h, w = g.shape
    ny, nx = h // block, w // block     # a remainder smaller than a block takes its neighbour's white
    cells = g[:ny * block, :nx * block].reshape(ny, block, nx, block).swapaxes(1, 2).reshape(ny, nx, -1)
    white = np.percentile(cells, 95, axis=2).astype(np.float32)
    # A block that is all copper has no paper in it: let its neighbours speak for it.
    white = cv2.dilate(white, np.ones((3, 3), np.uint8))
    white = cv2.resize(cv2.GaussianBlur(white, (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(g * (245.0 / np.maximum(white, 1.0)), 0, 255).astype(np.uint8)


def focus(g: np.ndarray) -> float:
    """Steepness of the sharpest edges as a share of the contrast per px. Nearly independent of the board pattern."""
    b = cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)
    lo, hi = np.percentile(b[::2, ::2], (2, 98))
    m = cv2.magnitude(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1))
    return float(np.percentile(m, 99)) / 8.0 / max(1.0, float(hi - lo))


class Rectifier:
    def __init__(self) -> None:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(dictionary(), p)
        self.layout = marker_layout()

    def __call__(self, photo: np.ndarray | None) -> View:
        if photo is None or not photo.size:
            return View(None, problem="image could not be read")
        g = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY) if photo.ndim == 3 else photo
        quads, ids, _ = self.det.detectMarkers(g)
        found: dict[int, dict[int, np.ndarray]] = {}
        for q, i in zip(quads, [] if ids is None else ids.ravel().tolist(), strict=False):
            if i < 4 * MAX_SHEETS:
                found.setdefault(i // 4, {})[i % 4] = q.reshape(4, 2)
        if not found:
            return View(None, problem="no board markers in the photo")
        full = [s for s, m in found.items() if len(m) >= 3]  # three markers fix the view; the fourth may be cut off
        if len(full) > 1:
            return View(full[0], problem="more than one board in the photo")
        if not full:
            s = max(found, key=lambda s: len(found[s]))
            return View(s, problem=f"only {len(found[s])} of 4 corner markers readable (cut off, covered or blurred)")
        s = full[0]
        seen = sorted(found[s])
        src, dst = np.concatenate([found[s][c] for c in seen]), self.layout[seen].reshape(-1, 2)
        H, _ = cv2.findHomography(src, dst, 0)
        if H is None:
            return View(s, problem="corner markers do not fit together")
        fit = cv2.perspectiveTransform(src[None], H)[0] - dst
        box = np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]])
        corners = cv2.perspectiveTransform(box[None], np.linalg.inv(H))[0]
        if np.abs(fit).max() > MAX_BEND:
            return View(s, problem="board is bent or not flat", corners=corners)
        if corners.min() < 0 or (corners > (g.shape[1] - 1, g.shape[0] - 1)).any():
            return View(s, problem="part of the board is outside the photo", corners=corners)
        sides = np.linalg.norm(corners - np.roll(corners, 1, 0), axis=1)
        if sides.min() < MIN_SIDE:
            return View(s, problem="board too small in the photo, move the camera closer", corners=corners)
        # Warp at twice the size and average down, so a sharp high-resolution photo does not alias.
        out = SIZE + 2 * PAD
        big = cv2.warpPerspective(g, np.float64([[2, 0, 2 * PAD], [0, 2, 2 * PAD], [0, 0, 1]]) @ H, (2 * out, 2 * out),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img = flatten_light(cv2.resize(big, (out, out), interpolation=cv2.INTER_AREA))
        if focus(img) < MIN_FOCUS:  # absolute check: a blurred golden image would hide a blurred photo
            return View(s, problem="out of focus or moving", corners=corners)
        return View(s, img, corners=corners, side=float(sides.min()))


def placements(frames: Iterable[tuple[str, np.ndarray | None]], rect: Rectifier | None = None, still_px: float = 6.0,
               patience: int = 5, keep: Callable[[], bool] | None = None) -> Iterator[tuple[View, np.ndarray | None, bool]]:
    """Turn a live stream into one judgement per board put under the camera.

    Yields (view, photo, ready). `ready` is True once per placement: when all markers stood still in two frames in
    a row, or when the board could not be read for `patience` frames in a row (its problem is then reported).
    An empty table is never reported. Taking the board away, or moving it, arms the next judgement.
    A camera held in the hand moves all the time: while `keep()` is true, moving does not count, only another sheet does.
    """
    rect = rect or Rectifier()
    last: View | None = None
    done, bad, judged = False, 0, None
    for _, photo in frames:
        v = rect(photo)
        still = (last is not None and v.sheet == last.sheet and v.corners is not None and last.corners is not None
                 and float(np.abs(v.corners - last.corners).max()) < still_px)
        if v.sheet is None and photo is not None:      # empty table
            done, bad = done and keep is not None, 0
        elif v.problem:
            bad += 1
            if last is not None and v.sheet != last.sheet:
                bad = 1
                done = done and keep is not None and v.sheet == judged
        else:
            bad = 0
            if not still and (keep is None or not keep() or v.sheet != judged):
                done = False
        ready = not done and (bad >= patience or (still and not v.problem and not last.problem))
        if ready:
            judged = v.sheet
        done = done or ready
        last = v
        yield v, photo, ready


def golden_path(folder: str | Path, board: int) -> Path:
    return Path(folder) / f"board{board}.png"


def outline(photo: np.ndarray, v: View) -> np.ndarray:
    """The camera picture with the board marked, for the dashboard while waiting."""
    out = photo.copy() if photo.ndim == 3 else cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)
    k = 960 / max(out.shape[:2])
    out = cv2.resize(out, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    if v.corners is not None:
        cv2.polylines(out, [np.int32(v.corners * k)], True, (60, 180, 60), 2)
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (20, 20, 20), -1)
    cv2.putText(out, "Put a board under the camera" if v.sheet is None else v.problem or f"{v.name}: hold still",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    return out
