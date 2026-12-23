"""Printable A4 test sheets from DeepPCB test-split boards: a known-good and a defective print of each board.

  python scripts/make_sheets.py --root PCBData            -> docs/print/nirikshak_sheets.pdf + data/sheets.json

Print at 100% ("Actual size"), black and white, plain matt paper. Page 1 is board 0 good, page 2 board 0 defective, ...
DeepPCB is MIT licensed (c) 2018 tangsanli5201. sheets.json holds the true defects, for scoring only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from nirikshak.rectify import BOARD_MM, GAP_MM, MARK_MM, MAX_SHEETS, dictionary
from nirikshak.reference import CLASSES

DPI, TOP_MM = 300, 40.0


def page(board_img: np.ndarray, sheet: int, title: str) -> np.ndarray:
    k = DPI / 25.4
    a4 = np.full((round(297 * k), round(210 * k)), 255, np.uint8)
    x0, y0, n, m = round(30 * k), round(TOP_MM * k), round(BOARD_MM * k), round(MARK_MM * k)
    big = cv2.resize(board_img, (n, n), interpolation=cv2.INTER_CUBIC)
    a4[y0:y0 + n, x0:x0 + n] = np.where(big > 127, 255, 0)
    left, right, low = x0 - round((GAP_MM + MARK_MM) * k), x0 + n + round(GAP_MM * k), y0 + n - m
    for c, (x, y) in enumerate(((left, y0), (right, y0), (right, low), (left, low))):
        a4[y:y + m, x:x + m] = cv2.aruco.generateImageMarker(dictionary(), 4 * sheet + c, m)
    cv2.putText(a4, title, (x0, round(25 * k)), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 0, 5, cv2.LINE_AA)
    y = round((TOP_MM + BOARD_MM + 14) * k)
    cv2.line(a4, (x0, y), (x0 + round(100 * k), y), 0, 4)
    cv2.putText(a4, "This line must measure 100 mm. Keep the sheet flat; do not cut off the square markers.",
                (x0, y + round(8 * k)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3, cv2.LINE_AA)
    return a4


def pick(root: Path, n: int) -> list[tuple[Path, Path, list]]:
    """One board per group in turn, preferring boards that show the most defect types."""
    groups: dict[str, list] = {}
    for line in (root / "test.txt").read_text().split("\n"):
        if not line.strip():
            continue
        img, ann = line.split()
        stem = root / img[:-4]
        boxes = [list(map(int, r.split())) for r in (root / ann).read_text().split("\n") if r.strip()]
        gold = cv2.imread(f"{stem}_temp.jpg", 0)
        fill = float((gold < 128).mean())
        if 0.15 < fill < 0.6:    # skip nearly empty and nearly solid boards
            groups.setdefault(img.split("/")[0], []).append((-len({b[4] for b in boxes}), -len(boxes), str(stem), boxes))
    order = [sorted(g)[0] for g in groups.values()]
    order.sort()
    return [(Path(f"{s}_temp.jpg"), Path(f"{s}_test.jpg"), b) for _, _, s, b in order[:n]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--boards", type=int, default=MAX_SHEETS // 2)
    ap.add_argument("--pdf", default="docs/print/nirikshak_sheets.pdf")
    ap.add_argument("--truth", default="data/sheets.json")
    a = ap.parse_args()
    pages, truth = [], []
    for i, (gold, test, boxes) in enumerate(pick(Path(a.root), min(a.boards, MAX_SHEETS // 2))):
        pages.append(page(cv2.imread(str(gold), 0), 2 * i, f"Board {i}  A  (good)"))
        pages.append(page(cv2.imread(str(test), 0), 2 * i + 1, f"Board {i}  B  (defective)"))
        truth.append({"board": i, "source": test.name, "defects": [{"box": b[:4], "label": CLASSES[b[4]]} for b in boxes]})
    Path(a.pdf).parent.mkdir(parents=True, exist_ok=True)
    ims = [Image.fromarray(p).convert("1", dither=Image.Dither.NONE) for p in pages]
    ims[0].save(a.pdf, save_all=True, append_images=ims[1:], resolution=DPI)
    Path(a.truth).write_text(json.dumps(truth, indent=1) + "\n")
    print(len(pages), "pages;", [(t["source"], sorted({d["label"] for d in t["defects"]})) for t in truth])


if __name__ == "__main__":
    main()
