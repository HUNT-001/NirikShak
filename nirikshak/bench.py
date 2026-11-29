"""Benchmarks against baselines, run on the same data and hardware.

DeepPCB (official split, official metric: IoU > 0.33 with same class; F-score
and mAP). Methods:
  xor_naive        : raw XOR of binarised test/template, no alignment, polarity-only class
  ref_aligned      : + phase/ECC alignment + tolerance, class-agnostic
  nirikshak_ref    : + topology features + RTrees classifier (ours)
  lattice / texture: template-free (no golden image), class-agnostic, for reference

MVTec-AD layout (any category folder: train/good, test/<type>, ground_truth/<type>):
image AUROC and pixel AUROC for template-free scorers.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .localize import LocalizeConfig, localize
from .reference import CLASSES, RefConfig, RefModel, align, candidates, inspect_pair, iou


# ---------------------------------------------------------------- metrics
def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.all() or (~y).all():
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)  # average ties
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    npos = y.sum()
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * (len(s) - npos)))


def detection_scores(dets: list[list[tuple]], gts: list[list[tuple]], class_aware: bool,
                     thr: float = 0.33) -> dict:
    """dets: per image [(x1,y1,x2,y2,conf,cls)], gts: per image [(x1,y1,x2,y2,cls)]."""
    tp = fp = 0
    n_gt = sum(len(g) for g in gts)
    per_cls: dict[int, list[tuple[float, int]]] = {}
    gt_cls = np.bincount([g[4] for gs in gts for g in gs], minlength=7)
    for ds, gs in zip(dets, gts, strict=False):
        used: set[int] = set()
        for d in sorted(ds, key=lambda d: -d[4]):
            cand = [(iou(d[:4], g[:4]), j) for j, g in enumerate(gs)
                    if j not in used and (not class_aware or g[4] == d[5])]
            best = max(cand, default=(0.0, -1))
            hit = best[0] > thr
            if hit:
                used.add(best[1])
            tp, fp = tp + hit, fp + (not hit)
            per_cls.setdefault(d[5] if class_aware else 0, []).append((d[4], int(hit)))
    P = tp / max(1, tp + fp)
    R = tp / max(1, n_gt)
    aps = []
    for c, lst in per_cls.items():
        n = gt_cls[c] if class_aware else n_gt
        if n == 0:
            continue
        lst.sort(key=lambda t: -t[0])
        hits = np.array([h for _, h in lst])
        prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        rec = np.cumsum(hits) / n
        prec = np.maximum.accumulate(prec[::-1])[::-1]  # all-point interpolation
        aps.append(float(np.sum(np.diff(np.r_[0.0, rec]) * prec)))
    return {"precision": round(P, 4), "recall": round(R, 4), "f1": round(2 * P * R / max(1e-9, P + R), 4),
            "mAP": round(float(np.mean(aps)), 4) if aps else None}


# ---------------------------------------------------------------- DeepPCB
def load_deeppcb(root: str | Path, split: str) -> list[tuple[Path, Path, list[tuple]]]:
    root = Path(root)
    items = []
    for line in (root / f"{split}.txt").read_text().splitlines():
        if not line.strip():
            continue
        im, an = line.split()
        gts = [tuple(int(v) for v in r.replace(",", " ").split()) for r in (root / an).read_text().splitlines()
               if r.strip()]
        items.append((root / im.replace(".jpg", "_test.jpg"), root / im.replace(".jpg", "_temp.jpg"), gts))
    return items


def train_deeppcb(root: str | Path, out: str | Path, cfg: RefConfig | None = None) -> dict:
    cfg = cfg or RefConfig()
    cands, gts = [], []
    for tp, rp, g in load_deeppcb(root, "trainval"):
        t, r = cv2.imread(str(tp), 0), cv2.imread(str(rp), 0)
        warped, _ = align(t, r, cfg)
        cands.append(candidates(t, warped, cfg))
        gts.append(g)
    m = RefModel()
    info = m.fit(cands, gts)
    m.save(out)
    return info


def bench_deeppcb(root: str | Path, model_path: str | Path, limit: int | None = None,
                  cfg: RefConfig | None = None, methods: tuple[str, ...] | None = None) -> dict:
    cfg = cfg or RefConfig()
    model = RefModel.load(model_path)
    items = load_deeppcb(root, "test")[:limit]
    res: dict[str, dict] = {}
    gts = [g for *_, g in items]

    def run(name: str, fn, class_aware: bool) -> None:
        dets, ms = [], []
        for tp, rp, _ in items:
            t, r = cv2.imread(str(tp), 0), cv2.imread(str(rp), 0)
            t0 = time.perf_counter()
            dets.append(fn(t, r))
            ms.append((time.perf_counter() - t0) * 1e3)
        out = {"class_aware": detection_scores(dets, gts, True) if class_aware else None,
               "class_agnostic": detection_scores(dets, gts, False),
               "latency_ms_p50": round(float(np.median(ms)), 1)}
        res[name] = out

    def xor_naive(t, r):
        x = ((t > 127) ^ (r > 127)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(x, np.ones((5, 5), np.uint8)))
        out = []
        for i in range(1, n):
            x0, y0, w, h, a = st[i]
            if a < 30:
                continue
            extra = ((t[y0:y0 + h, x0:x0 + w] < 128) & (r[y0:y0 + h, x0:x0 + w] >= 128)).mean() > \
                ((t[y0:y0 + h, x0:x0 + w] >= 128) & (r[y0:y0 + h, x0:x0 + w] < 128)).mean()
            b = model.expand((x0, y0, x0 + w, y0 + h))
            out.append((*b, float(a), 4 if extra else 1))  # polarity-only guess: spur vs open
        return out

    def ref_aligned(t, r):
        cs, _ = inspect_pair(t, r, None, cfg)
        return [(*c.out_box, float(c.feat[1]), 0) for c in cs]

    def ours(t, r):
        cs, _ = inspect_pair(t, r, model, cfg, min_conf=0.5)
        return [(*c.out_box, c.conf, CLASSES.index(c.label)) for c in cs]

    def template_free(mode_cfg: LocalizeConfig):
        def fn(t, r):
            loc = localize(cv2.cvtColor(t, cv2.COLOR_GRAY2BGR), mode_cfg)
            return [(*model.expand((x, y, x + w, y + h)), rg.peak_z, 0) for rg in loc.regions
                    for (x, y, w, h) in [rg.bbox]]
        return fn

    table = {"xor_naive": (xor_naive, True), "ref_aligned": (ref_aligned, False), "nirikshak_ref": (ours, True),
             "template_free_auto": (template_free(LocalizeConfig()), False)}
    for name, (fn, ca) in table.items():
        if methods is None or name in methods:
            run(name, fn, ca)
    return {"dataset": "DeepPCB test", "images": len(items), "defects": sum(len(g) for g in gts),
            "methods": res,
            "published_reference": {"method": "DeepPCB authors' supervised CNN (GPU)", "mAP": 0.986,
                                    "f1": 0.982, "source": "github.com/tangsanli5201/DeepPCB README"}}


# ---------------------------------------------------------------- MVTec-AD layout
def bench_mvtec(category_dir: str | Path, scorers: dict | None = None) -> dict:
    root = Path(category_dir)
    scorers = scorers or {"lattice_or_texture": LocalizeConfig()}
    imgs = sorted(p for p in (root / "test").rglob("*.png"))
    res = {}
    for name, lcfg in scorers.items():
        s_img, y_img, px_s, px_y, ms = [], [], [], [], []
        for p in imgs:
            img = cv2.imread(str(p))
            t0 = time.perf_counter()
            loc = localize(img, lcfg)
            ms.append((time.perf_counter() - t0) * 1e3)
            bad = p.parent.name != "good"
            s_img.append(loc.score)
            y_img.append(bad)
            gt_p = root / "ground_truth" / p.parent.name / (p.stem + "_mask.png")
            gt = cv2.imread(str(gt_p), 0) if bad and gt_p.exists() else np.zeros(img.shape[:2], np.uint8)
            z = cv2.resize(loc.zmap, (64, 64), interpolation=cv2.INTER_AREA)
            px_s.append(z.ravel())
            px_y.append(cv2.resize(gt, (64, 64), interpolation=cv2.INTER_NEAREST).ravel() > 0)
        res[name] = {"image_auroc": round(auroc(np.array(s_img), np.array(y_img)), 4),
                     "pixel_auroc": round(auroc(np.concatenate(px_s), np.concatenate(px_y)), 4),
                     "latency_ms_p50": round(float(np.median(ms)), 1), "images": len(imgs)}
    return {"category": root.name, "methods": res}


def to_markdown(r: dict) -> str:
    if "methods" in r and r.get("dataset", "").startswith("DeepPCB"):
        rows = ["| Method | F1 (class) | mAP (class) | F1 (any class) | P | R | p50 ms |", "|---|---|---|---|---|---|---|"]
        for k, v in r["methods"].items():
            ca, ag = v["class_aware"] or {}, v["class_agnostic"]
            rows.append(f"| {k} | {ca.get('f1', '–')} | {ca.get('mAP', '–')} | {ag['f1']} | {ag['precision']} | "
                        f"{ag['recall']} | {v['latency_ms_p50']} |")
        pr = r["published_reference"]
        rows.append(f"| *{pr['method']}* | *{pr['f1']}* | *{pr['mAP']}* | | | | |")
        return "\n".join(rows)
    return "```json\n" + json.dumps(r, indent=2) + "\n```"
