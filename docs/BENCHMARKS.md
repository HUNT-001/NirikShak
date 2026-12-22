# Benchmarks

Every number here comes from a script in this repo, run on the same data and machine as its baselines.
Machine for these runs: 2-core Intel Xeon VM @ 2.3 GHz, CPU only. On-device numbers (OnePlus N6, Dimensity 6360) are in section 4.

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

Per-type results, board groups never seen in training, and bad-photo tests are in [VALIDATION.md](VALIDATION.md). F1 there is 0.9422, not the 0.9428 above. About half of that gap comes from now counting regions at exactly the 0.5 threshold; the rest is not traced (the two runs used different machines).

## 2. QC assistant on 35 golden line situations

`data/golden_advice.jsonl` (built by `scripts/make_golden.py`): each case has line history (trend, earlier defects and their locations) and the action required by the plant policy in `nirikshak/agent/kb/`.

| Variant | Action accuracy | Unsafe (weaker than policy) | Over-reaction | Grounded check |
|---|---|---|---|---|
| rules | 0.857 | 0.143 | 0.000 | 0.000 |
| policy | 1.000 | 0.000 | 0.000 | 1.000 |
| llm_bare | 1.000 | 0.000 | 0.000 | 1.000 |
| llm_context | 0.914 | 0.000 | 0.086 | 0.733 |
| llm_agent | 0.943 | 0.000 | 0.057 | 0.500 |

- **rules** is the old severity x trend table. It misses same-location repeats and non-reworkable copper loss, so 14% of its actions are unsafe.
- **policy** is the deterministic engine built from the same written policy, so 100% here is by construction. In production it is the guard floor under the LLM and the fallback when the LLM fails.
- **LLM rows were measured on the OnePlus N6** (Llama 3.2 1B, ExecuTorch, 2 threads). Accuracy shown is after the safety guard. Before the guard the model is weak: it produced a valid answer in only 2.9% (llm_bare), 31% (llm_context) and 51% (llm_agent) of cases, and when it did, its action matched policy in 0 of 1, 2 of 11 and 3 of 18 cases (very small samples). The guard overrode or replaced the model in 3%, 17% and 37% of cases. `llm_bare` reaches 1.000 only because the guard falls back to the policy engine almost every time. No unsafe action reached the operator in any variant. The LLM does not improve action accuracy over the policy engine; its role is operator-facing wording, which this test does not score.
- Phone latency per recommendation (median): 18 s (bare), 30 s (context), 39 s (agent); mean prompt 271 / 633 / 740 tokens of a 1024 window; mean time to first token 4.8 / 10.9 / 12.7 s; decode 11.4 / 8.6 / 9.0 tokens/s. The model is reloaded on every call.
- LLM rows need Llama 3.2 1B on ExecuTorch: `nirikshak --config configs/default.toml eval-advisor`. Report `model_action_accuracy` (before the guard) separately from final accuracy (after the guard).

## 3. Training-free periodic mode (synthetic parts)

`nirikshak demo --n 150`: 150 PCB-like pad arrays, 43 defective, angles -6..6 degrees, uneven light. 0 false rejects, 3 escapes (small low-contrast blobs), ~200 ms per frame at 512 px (~180 ms with lattice reuse).
Real-data numbers come from `nirikshak bench mvtec --root <MVTec category>` (image and pixel AUROC).

## 4. On device: OnePlus N6 (MediaTek Dimensity 6360, 2 big + 6 little Arm cores, Android, Termux)

Measured on the phone itself, CPU only, no cloud.

**Llama 3.2 1B Instruct, ExecuTorch v1.6.0, XNNPACK, 8-bit dynamic activations / 4-bit weights (group 128), 4-bit embeddings, 1024-token context.** Model file 766 MB.

| Measure | Result |
|---|---|
| Generation speed, 2 threads / 4 / 6 | 17.7 / 15.9 / 16.3 tokens/s (single runs, ~100 tokens) |
| Time to first token (7-token prompt) | 0.28 s |
| Model load | 3.5 s |
| Resident memory (RSS) | 927 MiB |

Prefill speed on realistic (~600-token) prompts, thermal behaviour and the advisor accuracy on the phone are measured separately (sections 2 and 5, filled in as they complete).

**Vision pipeline (golden-image mode, 9 DeepPCB pairs):** p50 132 ms per board, 6.6 boards/s. These measure different things. 132 ms is the median of the inspection step alone (align, compare, classify, log one row). 6.6 boards/s is boards divided by wall-clock time (152 ms per board), which also includes reading both images. `nirikshak run` now prints both, as `latency_ms_*` and `loop_ms_*`. Nine boards is a smoke test, and the photo check (about 3 ms on the laptop) was added later, so this row is due for a longer re-run on the phone.

**Vision pipeline (training-free periodic mode, `nirikshak demo --n 60`, 512 px working size):** p50 653 ms / p95 749 ms per frame (1.5 fps), 0 false rejects on 42 good frames, 2 of 18 defective frames missed. About 3x slower than the 2-core x86 VM (214 ms).

Reproduce: `bash scripts/setup_device.sh`, then `nirikshak demo --n 60`; Llama: `llama_main --model_path=... --cpu_threads=2`.

