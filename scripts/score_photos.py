#!/usr/bin/env python3
"""Score a folder of ordinary photos of the printed sheets. The markers say which sheet each photo shows.

  python scripts/score_photos.py images/ALL [--report docs/photos.json] [--any-size]

The earliest usable photo of each good (A) sheet becomes that board's reference and is not scored. Everything else is
inspected as in `nirikshak run --sheets`; data/sheets.json holds the true defects and is used for scoring only.
--any-size drops the minimum board size, to look at small previews. Such results are not reported as performance.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_camera import score  # noqa: E402

from nirikshak import rectify  # noqa: E402
from nirikshak.pipeline import Config, Inspector  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--truth", default="data/sheets.json")
    ap.add_argument("--report")
    ap.add_argument("--any-size", action="store_true")
    a = ap.parse_args()
    if a.any_size:
        rectify.MIN_SIDE = 0
    need = 0 if a.any_size else rectify.SIZE
    truth, rect = json.loads(Path(a.truth).read_text()), rectify.Rectifier()
    cfg = Config(db=":memory:")
    cfg.product.ref_model = "models/deeppcb_ref"
    insp, gold, rows = Inspector(cfg, advise=False), {}, []
    files = sorted(p for p in a.folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    views = [(p, rect(cv2.imread(str(p)))) for p in files]
    for p, v in views:
        if v.img is not None and v.sheet % 2 == 0 and v.side >= need:
            gold.setdefault(v.board, (p, v.img))
    for p, v in views:
        if v.board in gold and gold[v.board][0] == p:
            rows.append({"photo": p.name, "sheet": v.name, "side": round(v.side), "decision": "reference"})
            continue
        insp.template = gold[v.board][1] if v.img is not None and v.board in gold else None
        r = insp.inspect(v.img, p.name, v.problem)
        row = {"photo": p.name, "sheet": v.name, "side": round(v.side), "decision": r.decision, "reason": r.reason}
        if not r.reason:
            row["found"] = [f"{x.label} {x.label_prob:.2f}" for x in r.regions[:4]]
            if v.sheet % 2:
                row["true_found"], row["true_total"] = score(r, truth[v.board]["defects"]), len(truth[v.board]["defects"])
        rows.append(row)
    for r in rows:
        extra = f"defects {r['true_found']}/{r['true_total']}" if "true_total" in r else ", ".join(r.get("found", []))
        print(f"{r['photo'][:34]:34s} {r['sheet']:9s} {r['side']:5d} px  {r['decision']:9s} {r.get('reason') or extra}")
    judged = [r for r in rows if r["decision"] != "reference" and not r.get("reason")]
    out = {"photos": len(rows), "references": len(gold),
           "good sheets, judged": dict(Counter(r["decision"] for r in judged if r["sheet"].endswith("A"))),
           "defective sheets, judged": dict(Counter(r["decision"] for r in judged if r["sheet"].endswith("B"))),
           "true defects found": [sum(r.get("true_found", 0) for r in judged), sum(r.get("true_total", 0) for r in judged)],
           "sent to a person, photo not usable": dict(Counter(r["reason"] for r in rows if r.get("reason")))}
    print(json.dumps(out, indent=1))
    if a.report:
        Path(a.report).write_text(json.dumps({**out, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
