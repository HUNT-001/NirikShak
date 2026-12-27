#!/usr/bin/env python3
"""YOLOv8n baseline: "why not just use YOLO?" Written up in docs/YOLO_BASELINE.md.

Ultralytics is AGPL-3.0. This script imports it, the nirikshak package never does, and it is not a dependency of the
package. Weights, datasets and photos stay in --work, outside git.

  python scripts/yolo_baseline.py prepare --data PCBData --work W   YOLO dataset; whole board groups held out of trainval
  python scripts/yolo_baseline.py train   --work W                  YOLOv8n from COCO weights, early stopping on held out
  python scripts/yolo_baseline.py tune    --data PCBData --work W   confidence threshold on the held out groups only
  python scripts/yolo_baseline.py final   --data PCBData --work W --photos images/ALL --report docs/yolo_baseline.json
                                                                    test split (once), good boards, photos, ONNX + CPU time

YOLO sees the tested image only. Nirikshak also gets the golden image.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from sim_camera import score as score_photo  # noqa: E402

from nirikshak import rectify, validate  # noqa: E402
from nirikshak.bench import detection_scores, load_deeppcb  # noqa: E402
from nirikshak.pipeline import Config  # noqa: E402
from nirikshak.reference import CLASSES, inspect_pair  # noqa: E402

SEED = 0
HOLDOUT = ("group44000", "group50600", "group77000")   # 200 of 1000 trainval images, never trained on
CONFS = tuple(round(float(c), 2) for c in np.arange(0.05, 0.951, 0.05))
IMGSZ = 640
NIRIKSHAK_MODEL = REPO / "models" / "deeppcb_ref"


def _seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)


# ---------------------------------------------------------------- dataset
def _rot90(img: np.ndarray, boxes: list[tuple], k: int) -> tuple[np.ndarray, list[tuple]]:
    """k quarter turns counter-clockwise, boxes (x1, y1, x2, y2, cls) in pixels."""
    for _ in range(k):
        w = img.shape[1]
        img = np.rot90(img)
        boxes = [(y1, w - x2, y2, w - x1, c) for x1, y1, x2, y2, c in boxes]
    return np.ascontiguousarray(img), boxes


def _write(items: list, out: Path, turns: tuple[int, ...]) -> None:
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for tp, _, gts in items:
        g = cv2.imread(str(tp), 0)
        for k in turns:
            img, bs = _rot90(g, gts, k)
            h, w = img.shape
            name = f"{tp.stem}_r{k}"
            cv2.imwrite(str(out / "images" / f"{name}.png"), img)
            lines = [f"{c - 1} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                     for x1, y1, x2, y2, c in bs]
            (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n")


def cmd_prepare(a) -> None:
    tv = load_deeppcb(a.data, "trainval")
    tr = [x for x in tv if validate._group(x) not in HOLDOUT]
    ho = [x for x in tv if validate._group(x) in HOLDOUT]
    ds = a.work / "dataset"
    shutil.rmtree(ds, ignore_errors=True)
    # Ultralytics flips but does not turn by 90 degrees, so the turns are written out. Held-out images stay as they are.
    _write(tr, ds / "train", (0, 1, 2, 3))
    _write(ho, ds / "val", (0,))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES[1:]))
    (ds / "deeppcb.yaml").write_text(f"path: {ds.as_posix()}\ntrain: train/images\nval: val/images\nnames:\n{names}\n")
    print(f"train {len(tr)} images x 4 turns, held out {len(ho)} images from {', '.join(HOLDOUT)}")


# ---------------------------------------------------------------- training
def cmd_train(a) -> None:
    from ultralytics import YOLO
    _seed()
    model = YOLO(str(a.work / "yolov8n.pt"))  # COCO weights
    model.train(data=str(a.work / "dataset" / "deeppcb.yaml"), imgsz=IMGSZ, epochs=a.epochs, patience=a.patience, batch=16,
                seed=SEED, deterministic=True, workers=2, project=str(a.work / "runs"), name="yolov8n", exist_ok=True,
                # black-and-white images: no colour change; flips here, 90 degree turns in the dataset
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, fliplr=0.5, flipud=0.5, degrees=0.0, plots=False)


def _weights(work: Path) -> Path:
    return work / "runs" / "yolov8n" / "weights" / "best.pt"


def _predict(model, imgs: list, batch: int = 16) -> list[list[tuple]]:
    """[(x1, y1, x2, y2, conf, cls 1-6)] per image, everything above confidence 0.001."""
    out = []
    for i in range(0, len(imgs), batch):
        for r in model.predict(imgs[i:i + batch], imgsz=IMGSZ, conf=0.001, iou=0.7, max_det=300, verbose=False):
            b = r.boxes
            out.append([(*map(float, xy), float(c), int(k) + 1)
                        for xy, c, k in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy(), strict=True)])
    return out


def _bgr(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path), 0), cv2.COLOR_GRAY2BGR)


def _keep(dets: list, conf: float) -> list:
    return [[d for d in ds if d[4] >= conf] for ds in dets]


def cmd_tune(a) -> None:
    from ultralytics import YOLO
    ho = [x for x in load_deeppcb(a.data, "trainval") if validate._group(x) in HOLDOUT]
    dets, gts = _predict(YOLO(str(_weights(a.work))), [_bgr(x[0]) for x in ho]), [x[2] for x in ho]
    sweep = [{"conf": c, **detection_scores(_keep(dets, c), gts, True, validate.IOU)} for c in CONFS]
    best = max(sweep, key=lambda s: s["f1"])
    for s in sweep:
        print(s)
    (a.work / "threshold.json").write_text(json.dumps({"holdout": HOLDOUT, "conf": best["conf"], "sweep": sweep}, indent=1))
    print("chosen", best)


# ---------------------------------------------------------------- final: test split, good boards, photos, speed
def _rows(dets: list, gts: list, conf: float) -> dict:
    k = _keep(dets, conf)
    return {"images": len(gts), "defects": sum(map(len, gts)),
            "iou33": detection_scores(k, gts, True, 0.33), "iou50": detection_scores(k, gts, True, 0.5)}


def _per_class_recall(dets: list, gts: list, conf: float) -> dict:
    out = {}
    for c in range(1, 7):
        d1 = [[d for d in ds if d[5] == c] for ds in _keep(dets, conf)]
        g1 = [[g for g in gs if g[4] == c] for gs in gts]
        out[CLASSES[c]] = detection_scores(d1, g1, True, validate.IOU)["recall"]
    return out


def _good_board(r: np.ndarray, i: int) -> np.ndarray:
    """The golden image re-captured with a small pose change and sensor noise, exactly as validate.py makes it."""
    rng = np.random.default_rng(i)
    return validate._noise(validate._rot(r, rng.uniform(-1, 1), *rng.uniform(-6, 6, 2)), 5, i)


def _onnx_decode(out: np.ndarray, conf: float, sx: float, sy: float) -> list[tuple]:
    p = out[0].T                              # 8400 x (4 + 6)
    sc = p[:, 4:].max(1)
    p, sc = p[sc >= conf], sc[sc >= conf]
    cls = p[:, 4:].argmax(1)
    xywh = np.c_[(p[:, 0] - p[:, 2] / 2) * sx, (p[:, 1] - p[:, 3] / 2) * sy, p[:, 2] * sx, p[:, 3] * sy]
    keep = cv2.dnn.NMSBoxesBatched(xywh.tolist(), sc.tolist(), cls.tolist(), conf, 0.7) if len(p) else []
    return [(*xywh[j, :2], *(xywh[j, :2] + xywh[j, 2:]), float(sc[j]), int(cls[j]) + 1) for j in np.ravel(keep)]


def _time_ms(fn, inputs: list, warm: int = 10) -> float:
    for x in inputs[:warm]:
        fn(x)
    ts = []
    for x in inputs:
        t0 = time.perf_counter()
        fn(x)
        ts.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ts), 1)


def cmd_final(a) -> None:
    from ultralytics import YOLO
    _seed()
    conf = json.loads((a.work / "threshold.json").read_text())["conf"]
    yolo = YOLO(str(_weights(a.work)))
    cfg = Config()
    cfg.product.ref_model = str(NIRIKSHAK_MODEL)
    validate._init(str(NIRIKSHAK_MODEL), cfg)
    nm, rc, p = validate._M["m"], cfg.reference, cfg.product
    tv, te = load_deeppcb(a.data, "trainval"), load_deeppcb(a.data, "test")
    seen = {validate._group(x) for x in tv}
    new = [validate._group(x) not in seen for x in te]
    gts = [x[2] for x in te]
    R: dict = {"yolo_conf": conf, "nirikshak_reject_conf": p.reject_conf, "holdout_groups": HOLDOUT}

    # 1. DeepPCB test split, once.
    yd = _predict(yolo, [_bgr(x[0]) for x in te])
    nd = []
    for tp, rp, _ in te:
        cs, _ = inspect_pair(cv2.imread(str(tp), 0), cv2.imread(str(rp), 0), nm, rc, min_conf=0.0)
        nd.append([(*c.out_box, c.conf, CLASSES.index(c.label)) for c in cs])
    for name, d, c in (("yolo", yd, conf), ("nirikshak", nd, p.reject_conf)):
        R[name] = {"test": _rows(d, gts, c),
                   "test_groups_never_in_trainval": _rows([x for x, n in zip(d, new, strict=True) if n],
                                                          [g for g, n in zip(gts, new, strict=True) if n], c),
                   "per_class_recall": _per_class_recall(d, gts, c)}
        print(name, json.dumps(R[name]))

    # 2. Good boards. Golden images as they are, and re-captured as in validate.py.
    goldens = [cv2.imread(str(x[1]), 0) for x in te]
    sim = [_good_board(r, i) for i, r in enumerate(goldens)]
    R["yolo"]["good_golden_any_detection"] = sum(map(bool, _keep(_predict(yolo, [cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                                                                                   for g in goldens]), conf)))
    R["yolo"]["good_recaptured_any_detection"] = sum(map(bool, _keep(_predict(yolo, [cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                                                                                     for g in sim]), conf)))
    nj = [validate._judge(g, r) for g, r in zip(sim, goldens, strict=True)]
    R["nirikshak"]["good_recaptured"] = {k: sum(d == k for d, _ in nj) for k in ("PASS", "REJECT", "ESCALATE", "INVALID")}
    R["good_boards"] = len(goldens)
    print("good", R["yolo"]["good_golden_any_detection"], R["yolo"]["good_recaptured_any_detection"], R["nirikshak"]["good_recaptured"])

    # 3. Real photos: the photos Nirikshak judged in docs/photos_24dec.json, straightened the same way.
    ref = json.loads((REPO / "docs" / "photos_24dec.json").read_text())
    truth = json.loads((REPO / "data" / "sheets.json").read_text())
    judged = [r for r in ref["rows"] if r["decision"] in ("PASS", "REJECT", "ESCALATE") and not r.get("reason")]
    rect, P = rectify.Rectifier(), rectify.PAD
    rows = []
    for r in judged:
        v = rect(cv2.imread(str(a.photos / r["photo"])))
        if v.img is None:
            continue
        crop = v.img[P:P + rectify.SIZE, P:P + rectify.SIZE]          # board only, at the scale YOLO was trained on
        ds = _keep(_predict(yolo, [cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)]), conf)[0]
        # sim_camera.score wants Nirikshak regions (x, y, w, h) on the padded image.
        res = SimpleNamespace(regions=[SimpleNamespace(bbox=(d[0] + P, d[1] + P, d[2] - d[0], d[3] - d[1])) for d in ds])
        row = {"photo": r["photo"], "sheet": v.name, "yolo_detections": len(ds), "nirikshak": r["decision"]}
        if v.sheet % 2:
            row["yolo_true_found"], row["true_total"] = score_photo(res, truth[v.board]["defects"]), len(truth[v.board]["defects"])
            row["nirikshak_true_found"] = r["true_found"]
        rows.append(row)
    good, bad = [r for r in rows if r["sheet"].endswith("A")], [r for r in rows if r["sheet"].endswith("B")]
    R["photos"] = {"judged_by_nirikshak": len(judged), "straightened": len(rows),
                   "good_sheets": len(good), "good_any_yolo_detection": sum(r["yolo_detections"] > 0 for r in good),
                   "good_not_pass_nirikshak": sum(r["nirikshak"] != "PASS" for r in good),
                   "good_reject_nirikshak": sum(r["nirikshak"] == "REJECT" for r in good),
                   "defective_sheets": len(bad), "true_defects": sum(r["true_total"] for r in bad),
                   "yolo_true_found": sum(r["yolo_true_found"] for r in bad),
                   "nirikshak_true_found": sum(r["nirikshak_true_found"] for r in bad), "rows": rows}
    print("photos", {k: v for k, v in R["photos"].items() if k != "rows"})

    # 4. ONNX, timed with cv2.dnn on the laptop CPU, 2 threads, next to inspect_pair on the same images.
    onnx = Path(yolo.export(format="onnx", opset=12, imgsz=IMGSZ, dynamic=False, simplify=True, batch=1))
    dst = a.work / "yolov8n_deeppcb.onnx"
    shutil.copy(onnx, dst)
    cv2.setNumThreads(2)
    net = cv2.dnn.readNetFromONNX(str(dst))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def yolo_cpu(t: np.ndarray) -> list:
        net.setInput(cv2.dnn.blobFromImage(cv2.cvtColor(t, cv2.COLOR_GRAY2BGR), 1 / 255, (IMGSZ, IMGSZ), swapRB=True))
        return _onnx_decode(net.forward(), conf, t.shape[1] / IMGSZ, t.shape[0] / IMGSZ)

    pairs = [(cv2.imread(str(x[0]), 0), cv2.imread(str(x[1]), 0)) for x in te[:100]]
    # The ONNX graph must give the same answer as the PyTorch weights it came from.
    agree = [detection_scores([yolo_cpu(t)], [[(*d[:4], d[5]) for d in yd[i] if d[4] >= conf]], True, 0.5)["f1"]
             for i, (t, _) in enumerate(pairs[:20])]
    R["speed_laptop_cpu"] = {
        "cpu": a.cpu, "threads": cv2.getNumThreads(), "images": len(pairs), "onnx": str(dst),
        "onnx_matches_pytorch_f1": round(float(np.mean(agree)), 4),
        "yolo_onnx_cv2dnn_ms": _time_ms(lambda tr: yolo_cpu(tr[0]), pairs),
        "nirikshak_inspect_pair_ms": _time_ms(lambda tr: inspect_pair(tr[0], tr[1], nm, rc, min_conf=p.escalate_conf,
                                                                        validity=cfg.validity), pairs)}
    print("speed", R["speed_laptop_cpu"])
    if a.report:
        Path(a.report).write_text(json.dumps(R, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prepare", "train", "tune", "final"))
    ap.add_argument("--data", type=Path, help="DeepPCB/PCBData")
    ap.add_argument("--work", type=Path, required=True, help="outside git: dataset, weights, runs, ONNX")
    ap.add_argument("--photos", type=Path, default=REPO / "images" / "ALL")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--cpu", default="laptop CPU")
    ap.add_argument("--report")
    a = ap.parse_args()
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    a.data = a.data.resolve() if a.data else None
    a.photos = a.photos.resolve()
    a.report = str(Path(a.report).resolve()) if a.report else None
    os.chdir(a.work)  # Ultralytics downloads weights and writes runs/ into the working directory
    {"prepare": cmd_prepare, "train": cmd_train, "tune": cmd_tune, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
