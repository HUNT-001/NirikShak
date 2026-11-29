# Benchmarks

Every number here comes from a script in this repo, run on the same data and machine as its baselines.
Machine for these runs: 2-core Intel Xeon VM @ 2.3 GHz, CPU only. Phone (Snapdragon 695) and Pi 5 numbers: see ROADMAP, not measured yet.

## 1. DeepPCB: golden-template PCB inspection

Official split (1,000 train / 500 test images, 3140 test defects), official rule: a detection counts if IoU > 0.33 with a ground-truth box of the same class.
Reproduce: `make bench-deeppcb PCB=path/to/DeepPCB/PCBData`.

| Method | F1 (class) | mAP (class) | F1 (any class) | P | R | p50 ms |
|---|---|---|---|---|---|---|
| xor_naive | 0.0131 | 0.0066 | 0.0537 | 0.0282 | 0.5745 | 3.6 |
| ref_aligned | – | – | 0.4327 | 0.28 | 0.9522 | 30.0 |
| nirikshak_ref | 0.9428 | 0.9498 | 0.9557 | 0.9466 | 0.965 | 33.8 |
| template_free_auto | – | – | 0.1029 | 0.0682 | 0.2096 | 60.7 |
| *DeepPCB authors' supervised CNN (GPU)* | *0.982* | *0.986* | | | | |

- **xor_naive**: binarise, XOR, threshold. **ref_aligned**: + phase-correlation/ECC affine alignment and edge tolerance, no classifier.
- **nirikshak_ref**: + topology features (copper pieces, holes, touching conductors, remaining width) + 8x8 appearance maps + random forest (300 trees, 4.3 MB, OpenCV only).
- **template_free_auto**: lattice/texture mode with no golden image; DeepPCB boards are not periodic, so this is the expected weak case.
- The italic row is the dataset authors' own supervised CNN on a GPU, quoted from their README; it is not re-run here.

## 2. QC assistant on 35 golden line situations

`data/golden_advice.jsonl` (built by `scripts/make_golden.py`): each case has line history (trend, earlier defects and their locations) and the action required by the plant policy in `nirikshak/agent/kb/`.

| Variant | Action accuracy | Unsafe (weaker than policy) | Over-reaction | Grounded check |
|---|---|---|---|---|
| rules | 0.857 | 0.143 | 0.000 | 0.000 |
| policy | 1.000 | 0.000 | 0.000 | 1.000 |
| llm_bare / llm_context / llm_agent | *run on device* | | | |

- **rules** is the old severity x trend table. It misses same-location repeats and non-reworkable copper loss, so 14% of its actions are unsafe.
- **policy** is the deterministic engine built from the same written policy, so 100% here is by construction. In production it is the guard floor under the LLM and the fallback when the LLM fails.
- LLM rows need Llama 3.2 1B on ExecuTorch: `nirikshak --config configs/default.toml eval-advisor`. Report `model_action_accuracy` (before the guard) separately from final accuracy (after the guard).

## 3. Training-free periodic mode (synthetic parts)

`nirikshak demo --n 150`: 150 PCB-like pad arrays, 43 defective, angles -6..6 degrees, uneven light. 0 false rejects, 3 escapes (small low-contrast blobs), ~200 ms per frame at 512 px (~180 ms with lattice reuse).
Real-data numbers come from `nirikshak bench mvtec --root <MVTec category>` (image and pixel AUROC).
