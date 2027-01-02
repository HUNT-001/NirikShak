#!/usr/bin/env python3
"""Golden-image mode on HRIPCB (Peking University), with the model trained on DeepPCB only. Nothing is trained here.

  python scripts/test_hripcb.py images/HRIPCB/PCB_DATASET [--report docs/hripcb.json] [--recaptured] [--part 0/3]

HRIPCB has 10 real boards and 693 photos with defects added in an image editor. The clean board in PCB_USED is the golden
image. Green channel, pads and white print clipped to track brightness, scale 0.6: chosen on boards 01 and 08, which are
left out of the result. --recaptured turns, shifts and adds noise to the tested photo in software (up to 1 degree, 6 px,
sd 5), and also inspects clean boards that way, because the original pairs are the same photo pixel by pixel.
"""
from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from nirikshak import validate
from nirikshak.reference import RefConfig, RefModel, inspect_pair

NAMES = {"Mouse_bite": "mousebite", "Open_circuit": "open", "Short": "short", "Spur": "spur", "Spurious_copper": "copper",
         "Missing_hole": "missing hole"}          # the model does not know missing holes: they count as found, never as named
TUNED_ON, SCALE = ("01", "08"), 0.6
REJECT, ASK = 0.5, 0.3
_model: RefModel | None = None


def prepare(img: np.ndarray) -> np.ndarray:
    g = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)[..., 1]
    g = np.minimum(g, np.percentile(g, 75) * 1.15)
    lo = np.percentile(g, 2)
    return np.clip((g - lo) * 255 / max(1.0, g.max() - lo), 0, 255).astype(np.uint8)


def recapture(g: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return validate._noise(validate._rot(g, rng.uniform(-1, 1), *rng.uniform(-6, 6, 2)), 5, seed)


def inspect(test: np.ndarray, gold: np.ndarray) -> tuple[list, str]:
    global _model
    cv2.setNumThreads(1)
    _model = _model or RefModel.load("models/deeppcb_ref")
    cfg = RefConfig()
    cfg.copper_dark = False
    cs, info = inspect_pair(test, gold, _model, cfg, min_conf=ASK)
    top = max((c.conf for c in cs), default=0.0)
    return [c for c in cs if c.conf >= REJECT], "REJECT" if top >= REJECT else "ESCALATE" if top or info.get("novel") else "PASS"


def defective(job: tuple[str, str, int | None]) -> dict:
    root, f, seed = Path(job[0]), Path(job[1]), job[2]
    board, kind = f.name[:2], f.parent.name
    test, gold = prepare(cv2.imread(str(f))), prepare(cv2.imread(str(root / f"PCB_USED/{board}.JPG")))
    cs, decision = inspect(test if seed is None else recapture(test, seed), gold)
    row = {"board": board, "kind": kind, "decision": decision}
    if seed is not None:                        # boxes would have to be moved as well: only the decision is scored
        return row
    used: set[int] = set()
    named = 0
    boxes = [[float(o.find(f"bndbox/{k}").text) * SCALE for k in ("xmin", "ymin", "xmax", "ymax")]
             for o in ET.parse(root / f"Annotations/{kind}/{f.stem}.xml").iter("object")]
    for x1, y1, x2, y2 in boxes:                # found: the centre of a detection lies in the marked box
        for i, c in enumerate(cs):
            x, y = (c.out_box[0] + c.out_box[2]) / 2, (c.out_box[1] + c.out_box[3]) / 2
            if i not in used and x1 - 4 <= x <= x2 + 4 and y1 - 4 <= y <= y2 + 4:
                used.add(i)
                named += c.label == NAMES[kind]
                break
    return {**row, "defects": len(boxes), "found": len(used), "right_type": named, "false": len(cs) - len(used)}


def good(job: tuple[str, str, int]) -> dict:
    gold = prepare(cv2.imread(job[1]))
    cs, decision = inspect(recapture(gold, job[2]), gold)
    return {"board": Path(job[1]).stem, "kind": "good", "decision": decision, "false": len(cs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--report")
    ap.add_argument("--recaptured", action="store_true")
    ap.add_argument("--part", default="0/1", help="k/n: only every n-th photo, starting at k")
    a = ap.parse_args()
    k, n = map(int, a.part.split("/"))
    photos = [f for f in sorted((a.root / "images").rglob("*.jpg")) if f.name[:2] not in TUNED_ON][k::n]
    with Pool(max(1, (os.cpu_count() or 2))) as pool:
        rows = pool.map(defective, [(str(a.root), str(f), i if a.recaptured else None) for i, f in enumerate(photos)], chunksize=4)
        if a.recaptured:
            clean = [f for f in sorted((a.root / "PCB_USED").glob("*")) if f.stem not in TUNED_ON]
            rows += pool.map(good, [("", str(f), i) for f in clean for i in range(k, 15, n)])
    for kind in [*NAMES, "good"]:
        q = [r for r in rows if r["kind"] == kind]
        if q:
            d = {x: sum(r["decision"] == x for r in q) for x in ("PASS", "ESCALATE", "REJECT")}
            print(f"{kind:16s} {len(q):4d} photos  {d}",
                  *(f"{x} {sum(r[x] for r in q)}" for x in ("defects", "found", "right_type", "false") if x in q[0]))
    if a.report:
        Path(a.report).write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
