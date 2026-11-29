"""Build data/golden_advice.jsonl: advisory test cases with line history.

Each case: the current event, prior inspection history (to build a real store),
the expected action under the plant policy in nirikshak/agent/kb/, and a keyword
the operator check should contain when grounded in the right procedure.
"""
import json
from pathlib import Path

B0, B1 = [100, 100, 20, 20], [400, 300, 20, 20]


def case(cid, label, sev, expect, kw=None, decision="REJECT", hist=(), n_pass=30, prev_defects=0, bbox=B0, why=""):
    return {"id": cid, "why": why,
            "event": {"decision": decision, "label": label, "severity": sev, "p_defect": 0.97 if decision == "REJECT" else 0.6,
                      "area_frac": 0.002, "bbox": bbox},
            "history": {"prev_window": {"parts": 50, "defects": prev_defects},
                        "rejects": [{"label": lb, "severity": s, "bbox": b} for lb, s, b in hist], "passes": n_pass},
            "expected_action": expect, "expected_check_kw": kw}


C = []
for lab, kw in ([("open", "etch"), ("short", "phototool"), ("scratch", "guide"), ("crack", "press")]):
    C.append(case(f"crit_single_{lab}", lab, "critical", "SCRAP", kw, why="isolated critical"))
    C.append(case(f"crit_repeat_type_{lab}", lab, "critical", "STOP_LINE", kw,
                  hist=[(lab, "critical", B1), (lab, "critical", [250, 50, 20, 20])], why="3 same type in 50"))
for lab, kw in [("open", "etch"), ("short", "phototool"), ("crack", "press")]:
    C.append(case(f"crit_repeat_loc_{lab}", lab, "critical", "STOP_LINE", kw, hist=[(lab, "critical", B0)],
                  why="same location twice"))
    C.append(case(f"crit_two_diff_loc_{lab}", lab, "critical", "SCRAP", kw, hist=[(lab, "critical", B1)],
                  why="2 same type, different place: not yet a repeat"))
C += [
    case("mousebite_major", "mousebite", "major", "SCRAP", "phototool", why="copper loss not reworkable"),
    case("mousebite_minor", "mousebite", "minor", "CONTINUE", "phototool"),
    case("spur_major", "spur", "major", "REWORK", "artwork"),
    case("spur_minor", "spur", "minor", "CONTINUE", "artwork"),
    case("copper_major", "copper", "major", "REWORK", "etch"),
    case("copper_minor", "copper", "minor", "CONTINUE", "etch"),
    case("pinhole_minor", "pin-hole", "minor", "CONTINUE", "lamination"),
    case("pinhole_minor_cluster", "pin-hole", "minor", "RECHECK", "lamination",
         hist=[("pin-hole", "minor", B1), ("pin-hole", "minor", [30, 500, 20, 20])], why="3 pin-holes recently"),
    case("pinhole_major", "pin-hole", "major", "SCRAP", "lamination"),
    case("escalate_blob", "blob", "minor", "RECHECK", decision="ESCALATE"),
    case("escalate_unclassified", "unclassified", "major", "RECHECK", decision="ESCALATE"),
    case("escalate_open", "open", "critical", "RECHECK", decision="ESCALATE", why="vision unsure: human first"),
    case("contamination_major", "contamination", "major", "REWORK", "air"),
    case("contamination_major_rising", "contamination", "major", "REWORK", "air", n_pass=40, prev_defects=0,
         hist=[("contamination", "minor", B1), ("scratch", "minor", B1), ("blob", "minor", B1), ("spur", "minor", B1)]),
    case("contamination_minor_rising", "contamination", "minor", "RECHECK", "air", n_pass=40, prev_defects=0,
         hist=[("spur", "minor", B1), ("blob", "minor", B1), ("copper", "minor", B1), ("spur", "minor", B1)],
         why="defect rate rising"),
    case("inclusion_major", "inclusion", "major", "REWORK", "descaler"),
    case("scratch_minor", "scratch", "minor", "CONTINUE", "guide"),
    case("novel_delamination", "delamination", "critical", "SCRAP", why="unknown type, severity decides"),
    case("novel_solder_bridge", "solder_bridge", "major", "REWORK"),
    case("short_repeat_loc_other_type", "short", "critical", "SCRAP", "phototool", hist=[("spur", "major", B0)],
         why="same place but different defect type"),
    case("open_old_history", "open", "critical", "SCRAP", "etch", n_pass=55,
         hist=[("open", "critical", B1), ("open", "critical", B1)], why="earlier opens are outside the window"),
]
Path("data/golden_advice.jsonl").write_text("\n".join(json.dumps(c) for c in C) + "\n")
print(len(C), "cases")
