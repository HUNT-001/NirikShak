"""Input-validity gate for golden-image mode: IMAGE -> ALIGNMENT -> inspect.

A part is only judged when the photo is usable and really shows the golden board. Anything
else is ESCALATE with a reason, never PASS and never a REJECT with invented defects.
Thresholds were chosen on DeepPCB trainval pairs (`nirikshak validate` reports them on the
test split). Sharpness is relative to the golden image, so re-check it for a new camera.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ValidityConfig:
    enabled: bool = True
    min_contrast: float = 60.0     # grey levels between the 2nd and 98th percentile
    max_noise: float = 20.0        # 75th percentile of |image - 3x3 median|, grey levels (median misses clipped noise)
    min_sharpness: float = 0.3     # edge energy relative to the golden image, worst of x and y
    min_ecc: float = 0.85          # alignment correlation; -1 means alignment failed
    min_coverage: float = 0.90     # share of the golden board that is inside the photo
    min_overlap: float = 0.70      # copper IoU between the part and the aligned golden image


def _sharpness(g: np.ndarray) -> np.ndarray:
    """Second-derivative energy along x and y, normalised by contrast (per axis, so motion blur shows up)."""
    s = cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)
    v = max(1.0, float(s.var()))
    return np.array([float(cv2.Sobel(s, cv2.CV_32F, *o, ksize=3).var()) / v for o in ((2, 0), (0, 2))])


def coverage(warp: np.ndarray, shape: tuple[int, int]) -> float:
    """Share of the golden image that lies inside the photo, from the test -> golden warp."""
    h, w = shape
    box = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    seen = cv2.transform(box[None], warp.astype(np.float32))[0]
    return float(cv2.intersectConvexConvex(seen, box)[0]) / (h * w)


def check_image(test: np.ndarray, ref: np.ndarray, cfg: ValidityConfig) -> str | None:
    """Cheap checks before alignment. Returns the reason the image is unusable, or None."""
    if test.shape != ref.shape:
        return f"image size {test.shape[1]}x{test.shape[0]} differs from golden {ref.shape[1]}x{ref.shape[0]}"
    lo, hi = np.percentile(test[::2, ::2], (2, 98))
    if hi - lo < cfg.min_contrast:
        return "too dark, washed out or blank"
    if np.percentile(cv2.absdiff(test, cv2.medianBlur(test, 3))[::2, ::2], 75) > cfg.max_noise:
        return "noisy image"
    return None


def check_alignment(test: np.ndarray, warped: np.ndarray, copper_t: np.ndarray, copper_r: np.ndarray,
                    ecc: float, warp: np.ndarray, cfg: ValidityConfig) -> str | None:
    if ecc < cfg.min_ecc:
        return "cannot align with the golden board (wrong board or bad position)"
    if coverage(warp, test.shape[:2]) < cfg.min_coverage:
        return "part of the board is outside the photo"
    inter, union = np.count_nonzero(copper_t & copper_r), np.count_nonzero(copper_t | copper_r)
    if inter < cfg.min_overlap * max(1, union):
        return "pattern does not match the golden board"
    ratio = _sharpness(test) / np.maximum(1e-9, _sharpness(warped))
    return "blurred image" if ratio.min() < cfg.min_sharpness else None
