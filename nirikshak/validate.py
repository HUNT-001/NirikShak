"""Validation report for golden-image mode on DeepPCB. Thresholds come from trainval, results from test.

1. threshold : leave-one-board-group-out on trainval, so every confidence comes from a model that never saw that group
2. detection : per-class precision / recall / F1 / AP on the test split at IoU 0.33 and 0.5, confusion matrix, and
               separately for board groups present in and absent from training
3. boards    : PASS / REJECT / ESCALATE on defective test boards and on good boards derived from the golden images
4. inputs    : unusable inputs (must never PASS) and mild disturbance (should still be judged)
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .bench import detection_scores, load_deeppcb
from .gate import ESCALATE, PASS, REJECT, wilson_upper
from .reference import CLASSES, RefConfig, RefModel, align, candidates, inspect_pair, iou

IOU = 0.33
CONFS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
_M: dict = {}


def _group(item: tuple) -> str:
    return item[0].parts[-3]


def _init(model: str, cfg) -> None:
    cv2.setNumThreads(1)
    _M.update(m=RefModel.load(model), cfg=cfg)


def _cands(item: tuple) -> list:
    cv2.setNumThreads(1)
    t, r = cv2.imread(str(item[0]), 0), cv2.imread(str(item[1]), 0)
    cfg = _M["cfg"].reference if _M else RefConfig()
    return candidates(t, align(t, r, cfg)[0], cfg)


# ---------------------------------------------------------------- input disturbances
def _rot(g: np.ndarray, deg: float, dx: float = 0, dy: float = 0) -> np.ndarray:
    h, w = g.shape
    A = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    A[:, 2] += (dx, dy)
    return cv2.warpAffine(g, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _noise(g: np.ndarray, sd: float, seed: int) -> np.ndarray:
    return np.clip(g + np.random.default_rng(seed).normal(0, sd, g.shape), 0, 255).astype(np.uint8)


def _motion(g: np.ndarray) -> np.ndarray:
    k = np.zeros((25, 25), np.float32)
    k[12] = 1 / 25
    return cv2.filter2D(g, -1, k)


UNUSABLE = {
    "wrong board": None,  # golden image of another board group
    "blank (black)": lambda g, s: np.zeros_like(g),
    "blank (white)": lambda g, s: np.full_like(g, 255),
    "very dark": lambda g, s: (g * 0.08).astype(np.uint8),
    "defocus, sigma 4 px": lambda g, s: cv2.GaussianBlur(g, (0, 0), 4),
    "defocus, sigma 8 px": lambda g, s: cv2.GaussianBlur(g, (0, 0), 8),
    "motion blur, 25 px": lambda g, s: _motion(g),
    "heavy noise, sd 60": lambda g, s: _noise(g, 60, s),
    "rotated 90 deg": lambda g, s: cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE),
    "shifted 150 px": lambda g, s: cv2.warpAffine(g, np.float32([[1, 0, 150], [0, 1, 90]]), g.shape[::-1], borderValue=255),
    "zoomed 1.25x": lambda g, s: cv2.resize(g, None, fx=1.25, fy=1.25)[:g.shape[0], :g.shape[1]],
}
MILD = {
    "as captured": lambda g, s: g,
    "rotated 1 deg": lambda g, s: _rot(g, 1),
    "rotated 3 deg": lambda g, s: _rot(g, 3),
    "contrast halved": lambda g, s: (64 + g * 0.5).astype(np.uint8),
    "noise, sd 10": lambda g, s: _noise(g, 10, s),
    "defocus, sigma 0.7 px": lambda g, s: cv2.GaussianBlur(g, (0, 0), 0.7),
}


def _judge(t: np.ndarray, r: np.ndarray) -> tuple[str, list]:
    p = _M["cfg"].product
    cs, info = inspect_pair(t, r, _M["m"], _M["cfg"].reference, min_conf=p.escalate_conf, validity=_M["cfg"].validity)
    if info["invalid"]:
        return "INVALID", []
    top = max((c.conf for c in cs), default=0.0)
    return (REJECT if top >= p.reject_conf else ESCALATE if cs or info["novel"] else PASS), cs


def _test_job(job: tuple) -> dict:
    i, item, other = job
    t, r = cv2.imread(str(item[0]), 0), cv2.imread(str(item[1]), 0)
    out: dict = {"unusable": {}, "mild": {}, "good": {}}
    cs, _ = inspect_pair(t, r, _M["m"], _M["cfg"].reference, min_conf=0.0)
    out["dets"] = [(*c.out_box, c.conf, CLASSES.index(c.label)) for c in cs]
    o = cv2.imread(str(other), 0)
    for k, fn in UNUSABLE.items():
        out["unusable"][k] = _judge(t, o)[0] if fn is None else _judge(fn(t, i), r)[0]
    # A good board: the golden image re-captured with a small random pose change and sensor noise.
    rng = np.random.default_rng(i)
    good = _noise(_rot(r, rng.uniform(-1, 1), *rng.uniform(-6, 6, 2)), 5, i)
    for k, fn in MILD.items():
        out["mild"][k], out["good"][k] = _judge(fn(t, i), r)[0], _judge(fn(good, i), r)[0]
    return out


# ---------------------------------------------------------------- metrics
def _rate(k: int, n: int) -> dict:
    """k failures or successes in n, with Wilson 95% bounds."""
    return {"k": int(k), "n": int(n), "rate": round(k / max(1, n), 4),
            "lo": round(1 - wilson_upper(n - k, n), 4), "hi": round(wilson_upper(k, n), 4)}


def _per_class(dets: list, gts: list, conf: float, thr: float) -> dict:
    out = {}
    kept = [[d for d in ds if d[4] >= conf] for ds in dets]
    for c in range(1, 7):
        d1 = [[d for d in ds if d[5] == c] for ds in kept]
        g1 = [[g for g in gs if g[4] == c] for gs in gts]
        s = detection_scores(d1, g1, True, thr)
        n = sum(map(len, g1))
        out[CLASSES[c]] = {"defects": n, "precision": s["precision"], "f1": s["f1"], "ap": s["mAP"],
                           "recall": _rate(round(s["recall"] * n), n)}
    return out


def _confusion(dets: list, gts: list, conf: float) -> tuple[list[list[int]], int]:
    """Rows: true type. Columns: missed, then predicted type. Plus the number of false alarms."""
    M, fa = np.zeros((7, 7), int), 0
    for ds, gs in zip(dets, gts, strict=True):
        used: set[int] = set()
        for d in sorted((d for d in ds if d[4] >= conf), key=lambda d: -d[4]):
            best = max(((iou(d[:4], g[:4]), j) for j, g in enumerate(gs) if j not in used), default=(0.0, -1))
            if best[0] > IOU:
                used.add(best[1])
                M[gs[best[1]][4], d[5]] += 1
            else:
                fa += 1
        for j, g in enumerate(gs):
            M[g[4], 0] += j not in used
    return M[1:].tolist(), fa


def _summary(dets: list, gts: list, conf: float) -> dict:
    kept = [[d for d in ds if d[4] >= conf] for ds in dets]
    a = detection_scores(kept, gts, True, IOU)
    return {"images": len(gts), "defects": sum(map(len, gts)), **a,
            "f1_macro": round(float(np.mean([v["f1"] for v in _per_class(dets, gts, conf, IOU).values() if v["defects"]])), 4),
            "mAP50": detection_scores(kept, gts, True, 0.5)["mAP"],
            "f1_any_class": detection_scores(kept, gts, False, IOU)["f1"]}


def _oof(job: tuple) -> list:
    """Train without one board group, score that group."""
    cv2.setNumThreads(1)
    tr_c, tr_g, te_c = job
    m = RefModel()
    m.fit(tr_c, tr_g)
    res = []
    for cs in te_c:
        m.predict(cs)
        res.append([(*c.out_box, c.conf, CLASSES.index(c.label)) for c in cs if c.label != "background"])
    return res


def run(root: str | Path, model: str | Path, cfg, limit: int | None = None) -> dict:
    jobs = max(1, min(4, os.cpu_count() or 1))
    tv, te = load_deeppcb(root, "trainval")[:limit], load_deeppcb(root, "test")[:limit]
    p = cfg.product
    with ProcessPoolExecutor(jobs, initializer=_init, initargs=(str(model), cfg)) as ex:
        cands = list(ex.map(_cands, tv, chunksize=8))
        groups = sorted({_group(x) for x in tv})
        sweep = []
        if len(groups) > 1:
            idx = {g: [i for i, x in enumerate(tv) if _group(x) == g] for g in groups}
            work = [([cands[i] for i in range(len(tv)) if i not in set(idx[g])],
                     [tv[i][2] for i in range(len(tv)) if i not in set(idx[g])], [cands[i] for i in idx[g]]) for g in groups]
            dets: list = [None] * len(tv)
            for g, res in zip(groups, ex.map(_oof, work), strict=True):
                for i, d in zip(idx[g], res, strict=True):
                    dets[i] = d
            for c in CONFS:
                s = detection_scores([[d for d in ds if d[4] >= c] for ds in dets], [x[2] for x in tv], False, IOU)
                sweep.append({"conf": c, "precision": s["precision"], "recall": s["recall"], "f1": s["f1"]})
        others = [next((o[1] for o in te[i + 1:] + te[:i] if _group(o) != _group(x)), te[i - 1][1]) for i, x in enumerate(te)]
        rs = list(ex.map(_test_job, zip(range(len(te)), te, others, strict=True), chunksize=4))
    gts, dets = [x[2] for x in te], [r["dets"] for r in rs]
    seen = [_group(x) in groups for x in te]
    M, fa = _confusion(dets, gts, p.reject_conf)

    def tally(key: str) -> dict:
        return {k: {d: sum(r[key][k] == d for r in rs) for d in (PASS, REJECT, ESCALATE, "INVALID")} for k in rs[0][key]}

    inval = tally("unusable")
    n_bad = len(rs) * len(inval)
    return {
        "dataset": "DeepPCB", "reject_conf": p.reject_conf, "escalate_conf": p.escalate_conf,
        "threshold_sweep_trainval_leave_one_group_out": sweep,
        "test": _summary(dets, gts, p.reject_conf),
        "test_groups_in_training": _summary([d for d, s in zip(dets, seen, strict=True) if s],
                                            [g for g, s in zip(gts, seen, strict=True) if s], p.reject_conf),
        "test_groups_never_in_training": _summary([d for d, s in zip(dets, seen, strict=True) if not s],
                                                  [g for g, s in zip(gts, seen, strict=True) if not s], p.reject_conf),
        "per_class": _per_class(dets, gts, p.reject_conf, IOU), "per_class_iou50": _per_class(dets, gts, p.reject_conf, 0.5),
        "confusion": {"columns": ["missed", *CLASSES[1:]], "rows": list(CLASSES[1:]), "matrix": M, "false_alarms": fa},
        "defective_boards": tally("mild"), "good_boards": tally("good"), "unusable_inputs": inval,
        # Counts only: the conditions reuse the same boards, so a pooled confidence bound would be too tight.
        "unusable_passed": {"k": sum(v[PASS] for v in inval.values()), "n": n_bad},
        "unusable_rejected_as_defective": {"k": sum(v[REJECT] for v in inval.values()), "n": n_bad},
    }


def to_markdown(r: dict) -> str:
    def pc(x: float) -> str:
        return f"{100 * x:.1f}%"

    L = ["# Validation report: golden-image mode", "",
         "Generated by `nirikshak validate --root PCBData --markdown docs/VALIDATION.md`. Do not edit by hand.",
         f"Thresholds: reject at confidence {r['reject_conf']}, ask a human from {r['escalate_conf']}. Match rule: IoU > {IOU}.", "",
         "## 1. Test split, overall and by board group", "",
         "| Test images | Images | Defects | Precision | Recall | F1 | Macro F1 | mAP@0.33 | mAP@0.5 |",
         "|---" * 9 + "|"]
    for name, k in (("All", "test"), ("Board groups also in training", "test_groups_in_training"),
                    ("**Board groups never in training**", "test_groups_never_in_training")):
        s = r[k]
        L.append(f"| {name} | {s['images']} | {s['defects']} | {s['precision']} | {s['recall']} | {s['f1']} | {s['f1_macro']} | "
                 f"{s['mAP']} | {s['mAP50']} |")
    L += ["", "## 2. Per defect type", "", "| Type | Defects | Precision | Recall (95% interval) | F1 | AP@0.33 | AP@0.5 |",
          "|---|---|---|---|---|---|---|"]
    for k, v in r["per_class"].items():
        q = v["recall"]
        L.append(f"| {k} | {v['defects']} | {v['precision']} | {q['rate']:.3f} ({q['lo']:.3f}–{q['hi']:.3f}) | {v['f1']} | {v['ap']} | "
                 f"{r['per_class_iou50'][k]['ap']} |")
    c = r["confusion"]
    L += ["", f"Confusion matrix (rows: true type). False alarms with no matching defect: {c['false_alarms']}.", "",
          "| | " + " | ".join(c["columns"]) + " |", "|---" * (len(c["columns"]) + 1) + "|"]
    L += [f"| **{n}** | " + " | ".join(map(str, row)) + " |" for n, row in zip(c["rows"], c["matrix"], strict=True)]
    cols = (PASS, REJECT, ESCALATE, "INVALID")
    for title, key, note in (
            ("3. Defective boards", "defective_boards", "PASS here is an escaped board. INVALID goes to a human as an unusable image."),
            ("4. Good boards (simulated)", "good_boards", "Golden images re-captured in software with up to 1 degree, 6 px and noise. "
             "They are not photos of real good boards. REJECT here is a false reject."),
            ("5. Unusable inputs", "unusable_inputs", "PASS must be 0. REJECT means a bad photo was blamed on the board.")):
        L += ["", f"## {title}", "", note, "", "| Input | " + " | ".join(cols) + " |", "|---|---|---|---|---|"]
        L += [f"| {k} | " + " | ".join(str(v[d]) for d in cols) + " |" for k, v in r[key].items()]
    u, w = r["unusable_passed"], r["unusable_rejected_as_defective"]
    worst = max(r["unusable_inputs"].values(), key=lambda v: v[PASS])[PASS]
    n = r["test"]["images"]
    L += ["", f"Passed: {u['k']} of {u['n']}. Rejected as defective: {w['k']} of {w['n']}. The inputs reuse the same {n} boards, so the "
          f"95% upper bound is per condition: {pc(wilson_upper(worst, n))}."]
    if r["threshold_sweep_trainval_leave_one_group_out"]:
        L += ["", "## 6. Confidence threshold (trainval only, leave one board group out)", "",
              "| Confidence | Precision | Recall | F1 |", "|---|---|---|---|"]
        L += [f"| {s['conf']} | {s['precision']} | {s['recall']} | {s['f1']} |" for s in r["threshold_sweep_trainval_leave_one_group_out"]]
    return "\n".join(L)
