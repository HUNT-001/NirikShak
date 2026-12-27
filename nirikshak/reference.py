"""Golden-template inspection (PCB AOI style), CPU only.

1. Align the golden image to the test image: phase correlation for the coarse
   shift, then ECC affine refinement (tries the other shift sign only if the first fit is poor, keeps the better
   correlation).
2. Binarise both and take tolerant differences: "extra" copper (in test, not
   within `tol` px of reference copper) and "missing" copper (vice versa). The
   tolerance absorbs residual registration error at edges.
3. Merge fragments into candidates and describe each with topology features:
   change in connected copper pieces (open / short), enclosed holes (pin-hole),
   whether extra copper touches existing copper (spur vs spurious copper),
   whether missing copper reaches the board background (mousebite vs pin-hole),
   plus size and shape.
4. A small random forest (OpenCV ml.RTrees, trained on DeepPCB trainval) labels
   each candidate as one of the six defect types or as a false alarm (class 0),
   and gives a vote-share confidence. Box sizes follow a learned linear map to
   the annotation convention.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .validity import ValidityConfig, check_alignment, check_image

CLASSES = ("background", "open", "short", "mousebite", "spur", "copper", "pin-hole")
N_FEAT = 26


@dataclass
class RefConfig:
    tol: int = 3            # tolerance kernel (px); 3 keeps tiny defects, the classifier removes noise
    min_px: int = 4         # raw differing pixels per candidate
    merge: int = 7          # fragments closer than this merge into one candidate
    novel_px: int = 60      # a difference this big that the model calls harmless still goes to a person; 0 = off
    win: int = 16           # context margin around a candidate for topology features
    copper_dark: bool = True  # DeepPCB: copper is black on white
    ecc_iters: int = 40
    ecc_good: float = 0.98  # good enough: do not also try the opposite shift direction
    ecc_scale: float = 0.5  # run ECC at this scale for speed, then lift the warp
    flatten: bool = True    # follow gentle bending after the affine fit (paper, lens)
    patch: int = 8          # >0: append patch x patch appearance maps to the features


@dataclass
class Candidate:
    box: tuple[int, int, int, int]   # x1, y1, x2, y2 (tight)
    feat: np.ndarray
    label: str = "defect"
    conf: float = 1.0
    out_box: tuple[float, float, float, float] | None = None


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def align(test: np.ndarray, ref: np.ndarray, cfg: RefConfig) -> tuple[np.ndarray, float]:
    return align_warp(test, ref, cfg)[:2]


def align_warp(test: np.ndarray, ref: np.ndarray, cfg: RefConfig) -> tuple[np.ndarray, float, np.ndarray]:
    """`ref` warped into `test` coordinates, the ECC correlation (-1 if ECC failed), and the 2x3 test -> ref warp."""
    t, r = _gray(test).astype(np.float32), _gray(ref).astype(np.float32)
    small = [cv2.resize(i, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for i in (r, t)]
    dx, dy = (2 * d for d in cv2.phaseCorrelate(*small)[0])      # only the starting point for ECC: half size is enough
    if abs(dx) > 0.1 * t.shape[1] or abs(dy) > 0.1 * t.shape[0]:
        dx = dy = 0.0
    s = cfg.ecc_scale
    ts = cv2.GaussianBlur(cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    rs = cv2.GaussianBlur(cv2.resize(r, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.ecc_iters, 1e-5)
    best_cc, best_W = -1.0, np.float32([[1, 0, -dx], [0, 1, -dy]])
    for sg in (1.0, -1.0):
        W0 = np.float32([[1, 0, sg * dx * s], [0, 1, sg * dy * s]])
        try:
            cc, W = cv2.findTransformECC(ts, rs, W0, cv2.MOTION_AFFINE, crit, None, 1)
        except cv2.error:
            continue
        if cc > best_cc:
            best_cc, best_W = cc, W.copy()
            best_W[:, 2] /= s
        if best_cc >= cfg.ecc_good or (best_cc >= 0.9 and max(abs(dx), abs(dy)) < 8):   # a small shift: same answer from both
            break
    warped = cv2.warpAffine(_gray(ref), best_W, (t.shape[1], t.shape[0]),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return warped, float(best_cc), best_W


CALM = 100.0               # results on real photos are the same from 20 to 500


def flatten_warp(test: np.ndarray, ref: np.ndarray, max_shift: float = 16.0) -> np.ndarray:
    """Bend `ref` (already roughly aligned) onto `test` with one smooth polynomial surface for x and one for y.

    Paper is never quite flat and lenses bend straight lines, which moves tracks by a few px in places. The surfaces
    (cubic, then degree 5: 42 numbers for the whole board) are fitted to all edges at once by robust Gauss-Newton, so a
    defect, which is local, cannot be bent away. The first pass is blurred more, to catch shifts wider than a track.
    """
    h, w = test.shape
    half = [cv2.resize(i, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for i in (test, ref)]
    n = 41                                             # the surface is smooth: a coarse grid of it is enough
    X, Y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    grid = np.zeros((n * n, 2), np.float32)            # shift at the grid points, half-scale px

    def powers(x: np.ndarray, deg: int) -> list[np.ndarray]:
        out = [np.ones(x.shape, np.float32), x.astype(np.float32)]
        while len(out) <= deg:
            out.append(out[-1] * out[1])
        return out

    def basis(x: np.ndarray, y: np.ndarray, deg: int) -> np.ndarray:
        """One row per term x^i y^j with i + j <= deg."""
        px, py = powers(x, deg), powers(y, deg)
        return np.stack([px[i] * py[j] for i in range(deg + 1) for j in range(deg + 1 - i)])

    def at(f: np.ndarray, x: np.ndarray, y: np.ndarray, hh: float, ww: float) -> np.ndarray:
        return cv2.remap(f.reshape(n, n).astype(np.float32), (x * ((n - 1) / ww)).astype(np.float32),
                         (y * ((n - 1) / hh)).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    blurred = 0.0
    for deg, blur, iters in ((3, 3.0, 5), (3, 1.5, 4), (5, 1.5, 5), (5, 1.0, 5)):
        if blur != blurred:
            blurred = blur
            t, r = (cv2.GaussianBlur(i, (0, 0), blur).astype(np.float32) for i in half)
            gx, gy = (cv2.Sobel(t, cv2.CV_32F, *o, ksize=3, scale=0.125) for o in ((1, 0), (0, 1)))
            edge = np.flatnonzero(cv2.magnitude(gx, gy) > 6)
            if len(edge) < 500:
                return ref
            # Evenly spread over the board, always the same ones. Fewer (3000-6000) turned a good photo into a reject.
            ys, xs = np.unravel_index(edge[np.linspace(0, len(edge) - 1, min(len(edge), 12000)).astype(int)], t.shape)
            x0, y0 = (a.reshape(1, -1).astype(np.float32) for a in (xs, ys))
            ex, ey, te = gx[ys, xs], gy[ys, xs], t[ys, xs]
            gg = np.stack([ex * ex, ex * ey, ey * ey], 1)
            px, py = xs / (w / 4) - 1, ys / (h / 4) - 1
        # The normal equations only need sums of weight * gradients * x^a y^b: 66 sums instead of a 42-column product.
        terms = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]
        big = {(i, j): k for k, (i, j) in enumerate((i, j) for i in range(2 * deg + 1) for j in range(2 * deg + 1 - i))}
        pick = np.array([[big[a + c, b + d] for c, d in terms] for a, b in terms])
        M = basis(px, py, 2 * deg)
        B = M[[big[k] for k in terms]]
        sx, sy = (at(grid[:, k], x0, y0, h / 2, w / 2) for k in (0, 1))
        p = np.zeros((2, len(terms)), np.float32)
        # Where the board has no copper nothing holds the surface, and it used to run off by 100 px and more. A weak pull
        # towards "no shift", the same everywhere, keeps it calm there and is far too weak to matter where there are edges.
        G = basis(X.ravel(), Y.ravel(), deg).astype(np.float64)
        calm = CALM * (G @ G.T)
        for _ in range(iters):
            u, v = p @ B
            e = te - cv2.remap(r, x0 + sx + u[None], y0 + sy + v[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
            wt = np.minimum(1.0, 15.0 / np.maximum(np.abs(e), 1e-3))
            S = (M @ (gg * wt[:, None])).astype(np.float64)
            xx, xy, yy = (S[:, k][pick] for k in range(3))
            N = np.block([[xx, xy], [xy, yy]])
            we = wt * e
            rhs = np.concatenate([B @ (ex * we) - calm @ p[0], B @ (ey * we) - calm @ p[1]])
            d = np.linalg.solve(N + np.kron(np.eye(2), calm), rhs.astype(np.float64))
            p += d.reshape(2, -1).astype(np.float32)
            if np.abs(d).max() < 0.02:
                break
        grid += (p @ G).T.astype(np.float32)
    if 2 * np.abs(grid).max() > max_shift:             # not gentle bending: leave it to the validity checks
        return ref
    def between(size: int) -> np.ndarray:              # linear interpolation from the n grid points to every pixel
        q = np.arange(size, dtype=np.float32) * ((n - 1) / size)
        i = q.astype(int)
        m = np.zeros((size, n), np.float32)
        m[np.arange(size), i] = 1 - (q - i)
        m[np.arange(size), i + 1] = q - i
        return m
    up, across = between(h), between(w).T
    fx, fy = (up @ (2 * grid[:, k].reshape(n, n).astype(np.float32)) @ across for k in (0, 1))
    return cv2.remap(ref, fx + np.arange(w, dtype=np.float32), fy + np.arange(h, dtype=np.float32)[:, None],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _copper(gray: np.ndarray, dark: bool) -> np.ndarray:
    _, b = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (b == 0) if dark else (b == 1)


def _ncomp(mask: np.ndarray) -> int:
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1


def _nholes(cu: np.ndarray) -> int:
    """Background components not touching the window border (= enclosed holes)."""
    n, lab = cv2.connectedComponents((~cu).astype(np.uint8), connectivity=4)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist())
    return sum(1 for i in range(1, n) if i not in border)


def _ring_frac(mask: np.ndarray, where: np.ndarray) -> float:
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~mask
    return float(where[ring].mean()) if ring.any() else 0.0


def _touching(mask: np.ndarray, cu: np.ndarray) -> int:
    """Number of distinct copper pieces adjacent to `mask` (2+ around missing copper = open, around extra = short)."""
    if not mask.any():
        return 0
    n, lab = cv2.connectedComponents((cu & ~mask).astype(np.uint8), connectivity=8)
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~mask
    return len(set(np.unique(lab[ring]).tolist()) - {0})


def _width(mask: np.ndarray, cu: np.ndarray) -> float:
    """Max copper half-width (distance transform) in a band around `mask`."""
    if not mask.any() or not cu.any():
        return 0.0
    dt = cv2.distanceTransform(cu.astype(np.uint8), cv2.DIST_L2, 3)
    band = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return float(dt[band].max())


def candidates(test: np.ndarray, ref_aligned: np.ndarray, cfg: RefConfig) -> list[Candidate]:
    tc, rc = _copper(_gray(test), cfg.copper_dark), _copper(ref_aligned, cfg.copper_dark)
    K = np.ones((cfg.tol, cfg.tol), np.uint8)
    extra = tc & ~cv2.dilate(rc.astype(np.uint8), K).astype(bool)
    miss = rc & ~cv2.dilate(tc.astype(np.uint8), K).astype(bool)
    raw = (extra | miss).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(raw, np.ones((cfg.merge, cfg.merge), np.uint8)))
    H, W = raw.shape
    out: list[Candidate] = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        sel = lab[y:y + h, x:x + w] == i
        ex, mi = extra[y:y + h, x:x + w] & sel, miss[y:y + h, x:x + w] & sel
        a_ex, a_mi = int(ex.sum()), int(mi.sum())
        if a_ex + a_mi < cfg.min_px:
            continue
        ys, xs = np.nonzero(ex | mi)
        x1, y1, x2, y2 = x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1
        m = cfg.win
        X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
        tw, rw = tc[Y1:Y2, X1:X2], rc[Y1:Y2, X1:X2]
        exw = np.zeros_like(tw)
        miw = np.zeros_like(tw)
        exw[y - Y1:y - Y1 + h, x - X1:x - X1 + w] = ex  # window always contains the merged box
        miw[y - Y1:y - Y1 + h, x - X1:x - X1 + w] = mi
        bw, bh = x2 - x1, y2 - y1
        tot = a_ex + a_mi
        f = np.array([
            a_ex / tot, np.log1p(tot), np.log1p(bw), np.log1p(bh), max(bw, bh) / max(1, min(bw, bh)),
            tot / float(bw * bh),
            _ncomp(tw) - _ncomp(rw), _nholes(tw) - _nholes(rw),
            _ring_frac(exw, rw) if a_ex else -1.0,      # extra copper touching reference copper (spur)
            _ring_frac(miw, ~rw) if a_mi else -1.0,     # missing copper reaching background (mousebite)
            _ncomp(exw) if a_ex else 0, _ncomp(miw) if a_mi else 0,
            float(rw.mean()), float(tw.mean()),
            _ring_frac(exw, tw & ~exw) if a_ex else -1.0,
            _ring_frac(miw, tw) if a_mi else -1.0,
            float(cv2.countNonZero(cv2.morphologyEx((ex | mi).astype(np.uint8), cv2.MORPH_OPEN,
                                                    np.ones((3, 3), np.uint8)))) / tot,
            float(min(x1, y1, W - x2, H - y2) < m),
            _touching(exw, rw), _touching(miw, tw), _touching(miw, rw),
            _width(miw, rw), _width(miw, tw), _width(exw, rw), _width(exw, tw),
            0.0,
        ], np.float32)
        f[-1] = f[22] / max(0.5, f[21])  # remaining / original copper width at a missing region
        if cfg.patch:
            # Appearance: square crop around the defect, resized, for extra / missing / reference copper.
            cx, cy, half = (x1 + x2) // 2, (y1 + y2) // 2, max(12, (max(bw, bh) + 2 * m) // 2)
            sl = (slice(max(0, cy - half), cy + half), slice(max(0, cx - half), cx + half))
            pat = [cv2.resize(a[sl].astype(np.float32), (cfg.patch, cfg.patch), interpolation=cv2.INTER_AREA).ravel()
                   for a in (extra, miss, rc)]
            f = np.concatenate([f, *pat]).astype(np.float32)
        out.append(Candidate(box=(int(x1), int(y1), int(x2), int(y2)), feat=f))
    return out


def solid_px(c: Candidate) -> int:
    """Differing px that survive a 3x3 opening: real area, not the thin rim left by a small misalignment."""
    return int(round(float(np.expm1(c.feat[1]) * c.feat[16])))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class RefModel:
    """RTrees defect-type classifier + box-size regression."""

    def __init__(self) -> None:
        self.rf = None
        self.box = {"w": [1.0, 12.0], "h": [1.0, 12.0], "min_w": 20.0, "min_h": 20.0}

    def expand(self, b: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        w = max(self.box["min_w"], self.box["w"][0] * (b[2] - b[0]) + self.box["w"][1])
        h = max(self.box["min_h"], self.box["h"][0] * (b[3] - b[1]) + self.box["h"][1])
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def fit(self, cands: list[Candidate], gts: list[list[tuple]], trees: int = 300, depth: int = 24) -> dict:
        X, y, dw, dh = [], [], [], []
        for cs, gs in zip(cands, gts, strict=False):
            for c in cs:
                # Match on a generously padded box so labelling does not depend on the box map.
                pb = (c.box[0] - 8, c.box[1] - 8, c.box[2] + 8, c.box[3] + 8)
                best = max(((iou(pb, g[:4]), g) for g in gs), default=(0.0, None))
                lab = best[1][4] if best[0] > 0.2 else 0
                X.append(c.feat)
                y.append(lab)
                if lab:
                    g = best[1]
                    dw.append((c.box[2] - c.box[0], g[2] - g[0]))
                    dh.append((c.box[3] - c.box[1], g[3] - g[1]))
        for k, d in (("w", dw), ("h", dh)):
            a = np.array(d, float)
            self.box[k] = np.polyfit(a[:, 0], a[:, 1], 1).tolist()
            self.box["min_" + k] = float(np.percentile(a[:, 1], 5))
        X, y = np.array(X, np.float32), np.array(y, np.int32)
        rf = cv2.ml.RTrees_create()
        rf.setMaxDepth(depth)
        rf.setMinSampleCount(2)
        rf.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, trees, 0))
        rf.setCalculateVarImportance(False)
        rf.train(cv2.ml.TrainData_create(X, cv2.ml.ROW_SAMPLE, y))
        self.rf = rf
        return {"samples": int(len(y)), "per_class": np.bincount(y, minlength=7).tolist()}

    def predict(self, cands: list[Candidate]) -> None:
        if not cands:
            return
        X = np.stack([c.feat for c in cands]).astype(np.float32)
        votes = self.rf.getVotes(X, 0)  # row 0 = class ids, rows 1.. = vote counts
        ids, v = votes[0], votes[1:].astype(np.float32)
        v /= np.maximum(1.0, v.sum(1, keepdims=True))
        ids = [int(i) for i in ids]
        bg = ids.index(0) if 0 in ids else None
        for c, row in zip(cands, v, strict=False):
            p0 = float(row[bg]) if bg is not None else 0.0
            fg = [(row[k], ids[k]) for k in range(len(ids)) if ids[k] != 0]
            c.label = CLASSES[max(fg)[1]] if fg else "background"  # best defect type; `conf` decides if it counts
            c.conf = 1.0 - p0
            c.out_box = self.expand(c.box)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        self.rf.save(str(p.with_suffix(".rtrees.yml.gz")))
        p.with_suffix(".json").write_text(json.dumps({"box": self.box, "classes": CLASSES}))

    @classmethod
    def load(cls, path: str | Path) -> RefModel:
        p, m = Path(path), cls()
        m.rf = cv2.ml.RTrees_load(str(p.with_suffix(".rtrees.yml.gz")))
        m.box = json.loads(p.with_suffix(".json").read_text())["box"]
        return m


def inspect_pair(test: np.ndarray, ref: np.ndarray, model: RefModel | None, cfg: RefConfig | None = None,
                 min_conf: float = 0.5, validity: ValidityConfig | None = None) -> tuple[list[Candidate], dict]:
    """Candidates with conf >= min_conf, plus info. info["invalid"] is a reason when the image was not judged."""
    cfg = cfg or RefConfig()
    t0 = time.perf_counter()
    test, ref = _gray(test), _gray(ref)
    gate = validity if validity is not None and validity.enabled else None
    if gate and (why := check_image(test, ref, gate)):
        return [], {"ecc_cc": -1.0, "n_candidates": 0, "invalid": why}
    warped, cc, W = align_warp(test, ref, cfg)
    ta = time.perf_counter()
    if cfg.flatten:
        warped = flatten_warp(test, warped)
    if gate and (why := check_alignment(test, warped, _copper(test, cfg.copper_dark), _copper(warped, cfg.copper_dark),
                                        cc, W, gate)):
        return [], {"ecc_cc": cc, "n_candidates": 0, "invalid": why}
    t1 = time.perf_counter()
    cs = candidates(test, warped, cfg)
    t2 = time.perf_counter()
    if model is not None:
        model.predict(cs)
        # The model only knows the six DeepPCB defect types. A long extra line on a real print scored 0.25 "defect".
        novel = [c for c in cs if c.conf < min_conf and cfg.novel_px and solid_px(c) >= cfg.novel_px]
        cs = [c for c in cs if c.label != "background" and c.conf >= min_conf]
    else:
        novel = []
        for c in cs:
            c.out_box = RefModel().expand(c.box)
    return cs, {"ecc_cc": cc, "n_candidates": len(cs), "invalid": None, "novel": novel,
                "ms": {"align": (ta - t0) * 1e3, "bend": (t1 - ta) * 1e3, "compare": (t2 - t1) * 1e3,
                       "classify": (time.perf_counter() - t2) * 1e3}}
