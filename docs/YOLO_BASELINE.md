# Why not just use YOLO?

A YOLOv8n detector, trained the usual way, next to Nirikshak on the same data, scored with the same code
(`nirikshak.bench.detection_scores`, class aware, as in `nirikshak/validate.py`). Made by `scripts/yolo_baseline.py`;
all numbers are in `docs/yolo_baseline.json`.

The YOLO column is from one run on 27 Dec 2026. The Nirikshak column was computed again the same day with the same scoring
code, after a fix to its bend correction that was developed on the paper photos, not on DeepPCB (before the fix: F1 0.952,
229 of 230 defects, 5 good sheets to a person). The speed row is from before that fix.

**The two methods do not get the same input.** YOLO sees the tested image only. Nirikshak also gets the golden image of
the same board and looks at the differences. That is the point of the comparison, not an accident of it.

| | YOLOv8n (tested image only) | Nirikshak (tested + golden image) |
|---|---|---|
| **DeepPCB test, 500 images, 3140 defects** | | |
| Precision / recall / F1, IoU 0.33 | 0.942 / 0.906 / 0.924 | **0.954** / **0.964** / **0.959** |
| mAP, IoU 0.33 | 0.892 | **0.962** |
| Precision / recall / F1, IoU 0.5 | 0.941 / 0.905 / 0.922 | 0.942 / **0.952** / **0.947** |
| mAP, IoU 0.5 | 0.891 | **0.949** |
| **Board groups never in trainval, 332 images, 2095 defects** | | |
| Precision / recall / F1, IoU 0.33 | 0.957 / 0.925 / 0.940 | 0.957 / **0.964** / **0.960** |
| Precision / recall / F1, IoU 0.5 | **0.955** / 0.923 / 0.939 | 0.942 / **0.948** / **0.945** |
| **Recall per type, IoU 0.33** | | |
| open | 0.903 | **0.950** |
| short | 0.791 | **0.929** |
| mousebite | 0.927 | **0.957** |
| spur | 0.897 | **0.979** |
| copper | 0.940 | **0.996** |
| pin-hole | 0.977 | **0.981** |
| **Good boards, 500 (golden images of the test split)** | | |
| Golden image as it is: boards with any detection | 47 | not measured, see limits |
| Golden image re-captured (validate.py: up to 1°, 6 px, noise): flagged | 93 | **0 rejected**, 1 to a person, 3 unusable |
| **Real phone photos of the printed sheets (24 Dec), 45 photos** | | |
| True defects found, 22 defective sheets | 151 / 230 (66%) | **230 / 230** |
| Good sheets with any detection, of 23 | 7 (all would be rejected) | 2 sent to a person, **0 rejected** |
| **Speed, laptop CPU (Intel i9-13900HX), 2 threads, median of 100 test images** | | |
| ms per board | 132.6 (ONNX in `cv2.dnn`) | **72.3** (`inspect_pair`, with the image checks) |

Bold marks the better value in each row. Precision ties within 0.003 are left plain.

## What the table says

- **YOLO wins on precision** at IoU 0.5 on the board groups never in trainval (0.955 vs 0.942): its boxes fit a little
  tighter there. Elsewhere precision is level or slightly in favour of Nirikshak.
- **Nirikshak finds more defects.** Its recall is 3–6 points higher overall. The biggest gap is shorts (0.929 vs 0.791),
  the type a board most needs caught. Its mAP is 6–7 points higher.
- **Good boards are where the golden image matters.** YOLO flags 47 of 500 untouched golden images and 93 of 500 after
  a light re-capture. Every one of those would be a false reject. Nirikshak rejects none of the re-captured boards.
- **Real photos are the widest gap.** YOLO trained on DeepPCB scans finds two thirds of the true defects on phone photos
  of printed sheets and fires on 7 of 23 good sheets. Nirikshak finds all of them and rejects no good sheet. That row
  favours Nirikshak (see limits).
- **Speed.** On 2 laptop CPU threads, Nirikshak takes about half the time of YOLOv8n under `cv2.dnn`. The phone has not
  been measured yet.

## How it was made

- **Data.** DeepPCB official split. Trainval minus three whole board groups (44000, 50600, 77000: 200 images) was used
  for training: 800 images, each written in all four 90° turns. The held-out groups were used for early stopping and
  for the confidence threshold. The test split was not opened until one final run, after everything else was fixed.
  Before that, the final code was smoke-tested with held-out trainval images standing in for the test split.
- **Model.** YOLOv8n from COCO weights, 640 px, batch 16, seed 0, deterministic, Ultralytics 8.4.260, torch 2.6
  (CUDA, RTX 4060 Laptop). Colour augmentation off (`hsv_h/s/v = 0`). Flips on (`fliplr`, `flipud` 0.5). No free
  rotation. Other augmentations at their Ultralytics defaults (mosaic, scale, translate). Patience 20: the best
  epoch was 46, and training stopped at 66.
- **Threshold.** Confidence 0.75, the best class-aware F1 at IoU 0.33 on the held-out groups. NMS IoU 0.7. Nirikshak
  uses its shipped `reject_conf` 0.5.
- **Nirikshak side.** `models/deeppcb_ref` and the default config, run in the same script. On DeepPCB, the numbers
  match `docs/validation.json` exactly. Good boards use `validate._judge` with the same re-captured images as YOLO.
- **Photos.** These are the 45 photos Nirikshak judged in `docs/photos_24dec.json`. Each was straightened with
  `rectify.Rectifier`. YOLO got the 640 px board without the 10 px margin (`rectify.PAD`), which matches its training
  scale. True defects were counted with the same rule as Nirikshak (`sim_camera.score`: the box grown by 8 px, IoU
  > 0.1, any class). For YOLO, a good sheet counts if it has any detection at or above 0.75.
- **Speed.** YOLO was exported to ONNX (opset 12, static 1×3×640×640) and run with `cv2.dnn` on the CPU backend. The
  timed step covers the blob, the forward pass, decoding and NMS. On 20 images, its output matches the PyTorch model
  (F1 1.0). Nirikshak's timed step is `inspect_pair` with the image checks on. Both used `cv2.setNumThreads(2)` and
  the same 100 test images, with 10 warm-up runs. The ONNX file is kept outside git.

Reproduce (weights, datasets and photos stay in `--work` and outside git):

```
python scripts/yolo_baseline.py prepare --data DeepPCB/PCBData --work W
python scripts/yolo_baseline.py train   --work W
python scripts/yolo_baseline.py tune    --data DeepPCB/PCBData --work W
python scripts/yolo_baseline.py final   --data DeepPCB/PCBData --work W --photos images/ALL --report docs/yolo_baseline.json
```

## Limits

- **Different inputs.** YOLO sees one image. Nirikshak also gets the golden image. A YOLO that also took the golden
  image, for example as two stacked channels, was not tried.
- **The photos were used to develop Nirikshak.** Its rectification, light flattening, paper following and novelty
  rule were tuned on these and similar photos. YOLO never saw a photo. The photo row favours Nirikshak, and the gap
  there overstates what a YOLO fine-tuned on a few photos would show.
- **Less training data for YOLO.** YOLO trained on 800 of the 1000 trainval images, because 200 were held out for
  early stopping and the threshold. Nirikshak's classifier used all 1000.
- **One model, one seed, one size.** There was no hyperparameter search beyond early stopping and the threshold. A
  larger YOLO (s or m), a higher input size, or tiled inference may close part of the recall gap, at more compute.
- **Good boards.** A golden image compared with itself gives Nirikshak nothing to find. So its good-board figure is
  for the re-captured boards only, and those are simulated in software, not photos of real good boards.
- **Speed** is for the laptop CPU only, and it varied between runs: an earlier smoke run on a busier machine measured
  416 ms for YOLO and 161 ms for Nirikshak. YOLO was 1.8 to 2.6 times slower in both runs. The phone number is still to come.
- **Licence.** Ultralytics is AGPL-3.0. It is used only by this script and is not a dependency of the MIT-licensed
  `nirikshak` package.
