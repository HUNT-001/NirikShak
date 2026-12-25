"""Simulated phone photos of the printed sheets: how much tilt, uneven light and blur can the camera path take?

  python scripts/sim_camera.py [--shots 5] [--report docs/sim_camera.json]

This is a rehearsal for the software, NOT evidence about real photos: ink, paper, lens and light are simple models.
The golden image is itself a simulated photo, taken at another pose, as it will be on the real rig.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from nirikshak.pipeline import Config, Inspector
from nirikshak.rectify import PAD, Rectifier
from nirikshak.reference import iou

# long side px, tilt deg, light falloff (share lost at the dark edge), blur sigma px, noise, barrel distortion
SETUPS = {
    "steady rig, 12 MP": dict(px=4000, tilt=3, fall=0.15, blur=1.5, noise=4, k1=-0.01),
    "steady rig, 1080p": dict(px=1920, tilt=3, fall=0.15, blur=0.8, noise=4, k1=-0.01),
    "tilted 15 deg, 1080p": dict(px=1920, tilt=15, fall=0.15, blur=0.8, noise=4, k1=-0.01),
    "tilted 30 deg, 1080p": dict(px=1920, tilt=30, fall=0.15, blur=0.8, noise=4, k1=-0.01),
    "strong side light, 1080p": dict(px=1920, tilt=5, fall=0.6, blur=0.8, noise=5, k1=-0.01),
    "strong lens distortion, 1080p": dict(px=1920, tilt=5, fall=0.15, blur=0.8, noise=4, k1=-0.05),
    "slightly out of focus, 1080p": dict(px=1920, tilt=3, fall=0.15, blur=2.0, noise=4, k1=-0.01),
    "clearly out of focus, 1080p": dict(px=1920, tilt=3, fall=0.15, blur=5.0, noise=4, k1=-0.01),
    "720p": dict(px=1280, tilt=3, fall=0.15, blur=0.8, noise=4, k1=-0.01),
}


def shoot(page: np.ndarray, rng: np.random.Generator, px: int, tilt: float, fall: float, blur: float, noise: float,
          k1: float) -> np.ndarray:
    """One 4:3 photo of an A4 page: random turn, shift and tilt direction, perspective, lens, light, noise, JPEG."""
    h, w = page.shape
    W, H = px, px * 3 // 4
    k = 25.4 / (w / 210 * 25.4)                      # mm per page px
    cx, cy = 105.0, 40.0 + 75.0                      # look at the middle of the board
    a, d = rng.uniform(0, 2 * np.pi), np.deg2rad(tilt)
    R, _ = cv2.Rodrigues(np.array([np.cos(a), np.sin(a), 0]) * d)
    Rz, _ = cv2.Rodrigues(np.array([0, 0, np.deg2rad(rng.uniform(-8, 8) + (180 if rng.random() < .5 else 0))]))
    f = 1.2 * W
    dist = f * 235.0 / W * (1 + 0.012 * tilt)        # 235 mm across the photo, further away when tilted
    t = np.array([rng.uniform(-6, 6), rng.uniform(-6, 6), dist])
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    M = np.array([[k, 0, -cx], [0, k, -cy], [0, 0, 1.0]])
    RT = R @ Rz
    P = K @ np.column_stack([RT[:, 0], RT[:, 1], t]) @ M
    # map every photo pixel (with barrel distortion) back to the page
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    x, y = (u - W / 2) / (W / 2), (v - H / 2) / (W / 2)
    s = 1 + k1 * (x * x + y * y)
    u, v = x / s * W / 2 + W / 2, y / s * W / 2 + H / 2
    Q = np.linalg.inv(P).astype(np.float32)
    z = Q[2, 0] * u + Q[2, 1] * v + Q[2, 2]
    src = cv2.GaussianBlur(page, (0, 0), max(0.6, 0.35 * 235 / k / W))   # pixel footprint
    img = cv2.remap(src, (Q[0, 0] * u + Q[0, 1] * v + Q[0, 2]) / z, (Q[1, 0] * u + Q[1, 1] * v + Q[1, 2]) / z,
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=90).astype(np.float32)
    img = cv2.GaussianBlur(35 + img * (175 / 255), (0, 0), blur)         # ink is dark grey, paper is not pure white
    b = rng.uniform(0, 2 * np.pi)
    img *= 1 - fall * (0.5 + 0.5 * np.clip(x * np.cos(b) + y * np.sin(b), -1, 1))
    img += cv2.resize(rng.normal(0, noise, (H // 2, W // 2)).astype(np.float32), (W, H)) + rng.normal(0, noise / 2, (H, W))
    return cv2.imdecode(cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [1, 88])[1], 0)


def score(res, defects: list[dict]) -> int:
    """True defects that have a found region on them."""
    def grow(b, m=8, o=0):
        return (b[0] - m + o, b[1] - m + o, b[2] + m + o, b[3] + m + o)
    found = [grow((r.bbox[0], r.bbox[1], r.bbox[0] + r.bbox[2], r.bbox[1] + r.bbox[3])) for r in res.regions]
    return sum(any(iou(grow(d["box"], 0, PAD), f) > 0.1 for f in found) for d in defects)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="docs/print/nirikshak_sheets.pdf")
    ap.add_argument("--truth", default="data/sheets.json")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--only", default="")
    ap.add_argument("--report")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["pdftoppm", "-r", "300", "-gray", a.pdf, f"{td}/p"], check=True)
        pages = [cv2.GaussianBlur(cv2.imread(str(p), 0), (0, 0), 1.2) for p in sorted(Path(td).glob("p*"))]
    truth = json.loads(Path(a.truth).read_text())
    cfg = Config(db=":memory:")
    cfg.product.ref_model = "models/deeppcb_ref"
    insp, rect, out = Inspector(cfg, advise=False), Rectifier(), {}
    for si, (name, kw) in enumerate(SETUPS.items()):
        if a.only not in name:
            continue
        rng = np.random.default_rng(100 + si)
        n = {"good": {}, "defective": {}}
        hit = tot = 0
        why: dict[str, int] = {}
        for b, t in enumerate(truth):
            gold = rect(shoot(pages[2 * b], rng, **kw))
            insp.template = gold.img
            for _ in range(a.shots):
                for copy, kind in enumerate(("good", "defective")):
                    v = rect(shoot(pages[2 * b + copy], rng, **kw))
                    if v.img is None:
                        n[kind]["ESCALATE"] = n[kind].get("ESCALATE", 0) + 1
                        why[v.problem] = why.get(v.problem, 0) + 1
                        continue
                    r = insp.inspect(v.img)
                    n[kind][r.decision] = n[kind].get(r.decision, 0) + 1
                    if r.reason:
                        why[r.reason] = why.get(r.reason, 0) + 1
                    elif copy:
                        hit, tot = hit + score(r, t["defects"]), tot + len(t["defects"])
        out[name] = {**n, "defects_found": hit, "defects_total": tot, "reasons": why}
        print(f"{name:32s} good {n['good']}  defective {n['defective']}  defects {hit}/{tot}  {why or ''}", flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
