"""Where on the board do defects keep appearing, and what does that point to?

One defect says what is wrong with a board. The pattern over many boards says what is wrong with the process:
  - the same spot on several boards of one design: the phototool, or dirt on the exposure frame
  - a narrow strip along one direction: a damaged conveyor wheel or a partly blocked spray nozzle
  - no pattern in place, but nearly always missing copper, or nearly always extra copper: the etch or resist step as a whole
  - no pattern at all: single particles or handling
Rules after K. Dietz, "Karl's Tech Talk: Repeat Defects", PCB007 (spot and strip); the last two are our own reading of
the defect types. Each pattern must be very unlikely by chance before it is shown. It is a hint where to look first, not proof.
"""
from __future__ import annotations

import math
import re

import numpy as np

SIDE = 660                 # board image side, px (rectify.SIZE + 2 * PAD)
NEAR = 25.0                # px: centres this close are the same spot
STRIP = 40.0               # px: width of a strip
P_MAX = 0.01               # chance of seeing such a pattern anywhere on the board if defects fell at random
MISSING, EXTRA = {"open", "mousebite", "pin-hole"}, {"short", "spur", "copper"}


def design(frame: str | None) -> str:
    """Which board design a log entry shows. Positions can only be compared within one design. "" is the product set in the
    config, which is the only one when the camera looks at unmarked boards."""
    f = frame or ""
    if m := re.match(r"(board\d+)[AB]?\b", f):
        return m[1]                                  # marked sheet: "board1B #4"
    return f if re.search(r"_test\.\w+$", f) else ""   # test pairs: every file is another board


def _tail(k: int, n: int, p: float) -> float:
    """P(at least k of n) when each has probability p."""
    p = min(1.0, p)
    return min(1.0, sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def _points(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r["decision"] == "PASS" or r.get("mode") == "invalid":
            continue
        for g in r["regions"]:
            x, y, w, h = g["bbox"]
            if g["label"] in MISSING | EXTRA:
                out.append({"board": r["id"], "design": design(r.get("frame")), "x": x + w / 2, "y": y + h / 2, "label": g["label"]})
    return out


def _spots(pts: list[dict], boards: dict[str, int]) -> list[dict]:
    found = []
    for name in {p["design"] for p in pts}:
        left = [p for p in pts if p["design"] == name]
        n, per_board = boards[name], len(left) / max(1, len({p["board"] for p in left}))
        tries = len(left)
        xy, ids = np.array([[p["x"], p["y"]] for p in left]), np.array([p["board"] for p in left])
        close, free = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) <= NEAR, np.ones(len(left), bool)
        chance = min(1.0, per_board * math.pi * NEAR ** 2 / SIDE ** 2)     # another board has something here by accident
        while free.any():
            counts = [len(set(ids[close[i] & free].tolist())) if free[i] else 0 for i in range(len(left))]
            sel = close[int(np.argmax(counts))] & free
            near, hit = [p for p, s in zip(left, sel, strict=True) if s], max(counts)
            if hit < 3 or tries * _tail(hit - 1, n - 1, chance) > P_MAX:
                break
            free &= ~sel
            labels = [q["label"] for q in near]
            found.append({"design": name, "x": sum(q["x"] for q in near) / len(near), "y": sum(q["y"] for q in near) / len(near),
                          "boards": hit, "of": n, "label": max(set(labels), key=labels.count)})
    return sorted(found, key=lambda s: -s["boards"])


def _strip(pts: list[dict]) -> dict | None:
    if len(pts) < 5:
        return None
    best, ids = None, np.array([p["board"] for p in pts])
    for axis, along in (("x", "y"), ("y", "x")):
        a, b = np.array([p[axis] for p in pts]), np.array([p[along] for p in pts])
        for p in pts:
            sel = (a >= p[axis]) & (a <= p[axis] + STRIP)
            c = int(sel.sum())
            if c < 5 or c < 1.5 * len(pts) * STRIP / SIDE or len(set(ids[sel].tolist())) < 3 or np.ptp(b[sel]) < SIDE / 3:
                continue
            chance = 2 * len(pts) * _tail(c - 1, len(pts) - 1, STRIP / SIDE)
            if chance <= P_MAX and (best is None or chance < best["p"]):
                best = {"axis": axis, "at": p[axis] + STRIP / 2, "defects": c, "of": len(pts), "p": chance}
    return best


def analyse(rows: list[dict]) -> dict:
    """`rows`: one per board, as from Store.recent(n, boards=True). Returns the points, the patterns and what to check."""
    judged = [r for r in rows if r.get("mode") != "invalid"]
    boards: dict[str, int] = {}
    for r in judged:
        d = design(r.get("frame"))
        boards[d] = boards.get(d, 0) + 1
    pts = _points(rows)
    spots = _spots(pts, boards)
    rest = [p for p in pts if not any(p["design"] == s["design"] and math.hypot(p["x"] - s["x"], p["y"] - s["y"]) <= 2 * NEAR
                                      for s in spots)]                    # a known spot must not also count as something else
    strip = _strip(rest)
    if strip:
        rest = [p for p in rest if not strip["at"] - STRIP / 2 <= p[strip["axis"]] <= strip["at"] + STRIP / 2]
    out = []
    if spots:
        s = spots[0]
        more = f" and {len(spots) - 1} more spot{'s' if len(spots) > 2 else ''}" if len(spots) > 1 else ""
        out.append({"kind": "spot", "title": "Same spot on several boards",
                    "text": f"{s['label']} at the same place on {s['boards']} of {s['of']} boards{more}.",
                    "check": "the phototool (scratch, dirt), then the exposure frame. Clean both and see if it stays away."})
    if strip:
        out.append({"kind": "strip", "title": "Defects lie in a narrow strip",
                    "text": f"{strip['defects']} of {strip['of']} {'other ' if spots else ''}defects lie in one "
                            f"{'upright' if strip['axis'] == 'x' else 'level'} strip.",
                    "check": "if boards travel in that direction, a damaged conveyor wheel or a partly blocked spray nozzle."})
    if len(rest) >= 8:
        miss = sum(p["label"] in MISSING for p in rest)
        for n, word, check in ((miss, "missing", "etch too strong or too long, or resist not sticking (surface cleaning, lamination)."),
                               (len(rest) - miss, "extra", "etch too weak or too short, or resist left after developing.")):
            if _tail(n, len(rest), 0.5) <= P_MAX / 2 and n >= 0.8 * len(rest):
                out.append({"kind": word, "title": f"Mostly {word} copper, spread out",
                            "text": f"{n} of {len(rest)} defects without a fixed place are {word} copper.", "check": check})
    if not out and len(pts) >= 5:
        out.append({"kind": "random", "title": "No pattern", "text": f"{len(pts)} defects, no fixed place and no main type.",
                    "check": "single particles or handling: cleanliness of boards, resist and work area."})
    return {"boards": len(judged), "side": SIDE, "patterns": out, "strip": strip,
            "points": [{"x": round(p["x"]), "y": round(p["y"]), "extra": p["label"] in EXTRA, "design": p["design"]} for p in pts],
            "spots": [{"x": round(s["x"]), "y": round(s["y"]), "boards": s["boards"], "design": s["design"]} for s in spots]}
