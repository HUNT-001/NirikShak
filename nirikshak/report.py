"""Shift report: what was inspected in a period, in numbers taken from the log. One board counts once."""
from __future__ import annotations

import csv
import io
import statistics
import time
from collections import Counter

from .agent.ask import PERIODS, _window
from .store import Store

KINDS = {"PASS": "pass", "REJECT": "reject", "ESCALATE": "check"}


def report(store: Store, period: str = "today", now: float | None = None) -> dict:
    now = now or time.time()
    period = period if period in PERIODS else "today"
    rows = store.between(*_window(period, now))
    judged = [r for r in rows if r["mode"] != "invalid"]
    n = Counter(KINDS[r["decision"]] for r in judged)
    step = "%Y-%m-%d" if period in ("week", "all") else "%Y-%m-%d %H"
    times: dict[str, Counter] = {}
    for r in judged:
        times.setdefault(time.strftime(step, time.localtime(r["ts"])), Counter())[KINDS[r["decision"]]] += 1
    asked = [r for r in judged if r["decision"] == "ESCALATE"]
    return {"period": period, "words": PERIODS[period], "from": rows[0]["ts"] if rows else None, "to": rows[-1]["ts"] if rows else None,
            "boards": len(judged), **{k: n[k] for k in ("pass", "reject", "check")}, "unusable": len(rows) - len(judged),
            "types": Counter(r["top_label"] for r in judged if r["decision"] != "PASS" and r["top_label"]).most_common(),
            "times": [{"t": t, **{k: c[k] for k in ("pass", "reject", "check")}} for t, c in sorted(times.items())][-31:],
            "person": {"good": sum(r["review"] == "good" for r in asked), "bad": sum(r["review"] == "bad" for r in asked),
                       "open": sum(r["review"] is None for r in asked),
                       "wrong_reject": sum(r["review"] == "good" for r in judged if r["decision"] == "REJECT"),
                       "wrong_pass": sum(r["review"] == "bad" for r in judged if r["decision"] == "PASS")},
            "median_ms": round(statistics.median(r["latency_ms"] for r in judged)) if judged else None}


def as_csv(store: Store, period: str = "today", now: float | None = None) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["id", "time", "board", "decision", "main_defect", "severity", "defects", "action", "person", "ms"])
    for r in store.between(*_window(period if period in PERIODS else "today", now or time.time())):
        name = str(r["frame"] or "")
        w.writerow([r["id"], time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["ts"])),
                    "'" + name if name.startswith(("=", "+", "-", "@")) else name,     # a spreadsheet must not run it
                    "UNUSABLE PHOTO" if r["mode"] == "invalid" else r["decision"], r["top_label"] or "", r["top_severity"] or "",
                    len(r["regions"]), (r["advice"] or {}).get("action", ""), r["review"] or "", r["latency_ms"]])
    return out.getvalue()
