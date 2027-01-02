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

**25 Dec 2026: a flattening step was added** after the affine alignment (`flatten_warp`: one smooth surface per axis, 42 numbers for the whole board). It was built because real paper prints are not flat. On DeepPCB the test F1 goes from 0.942 to 0.952 (precision 0.933 to 0.945, recall 0.952 to 0.959). **27 Dec:** kept calm where a board has no copper, plus one finer last pass: 0.959 (precision 0.954, recall 0.964). Both settings were chosen on the paper photos, not on DeepPCB. It was switched on because of the photos and because it does no harm in the leave-one-group-out check on trainval (0.9812 with and without it), not because of the test result. The test result of a first version was seen before that decision, so read the gain with care. The tables here and in the Phase 1 report were made without the step. On the same day a rule was added that sends big unexplained differences to a person: of 500 simulated good boards turned by 1 degree, 49 now go to a person instead of 25, and none is rejected.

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

- **The LLM rows are not a fair test of the model and are due for a re-run.** They were measured without the start-of-text (BOS) token that Llama 3.2 expects: ExecuTorch 1.6 runners add it only with `--num_bos=1`, and the runner did not pass it. Fixed on 22 Dec 2026; the effect is not measured yet. The safety result (0 unsafe) does not depend on the model.
- **First run of the explain-only role** (`llm_explain`, OnePlus N6, 23 Dec 2026, 35 cases, resident runner, BOS fixed): median 6.6 s and p95 11.1 s per recommendation, against 18-39 s before; time to first token 0.95 s; decode 15.9 tokens/s. Actions come from the policy engine, so 0 unsafe is by construction. 15 of 35 explanations passed the first filter, but reading them showed that several contained invented reasons ("prevent further damage to the photoresist", "the new design"). The prompt and the filter were changed after this run: the policy now supplies the reason and Llama only rewords it. See the next section.
- **rules** is the old severity x trend table. It misses same-location repeats and non-reworkable copper loss, so 14% of its actions are unsafe.
- **policy** is the deterministic engine built from the same written policy, so 100% here is by construction. In production it is the guard floor under the LLM and the fallback when the LLM fails.
- **LLM rows were measured on the OnePlus N6** (Llama 3.2 1B, ExecuTorch, 2 threads). Accuracy shown is after the safety guard. Before the guard the model is weak: it produced a valid answer in only 2.9% (llm_bare), 31% (llm_context) and 51% (llm_agent) of cases, and when it did, its action matched policy in 0 of 1, 2 of 11 and 3 of 18 cases (very small samples). The guard overrode or replaced the model in 3%, 17% and 37% of cases. `llm_bare` reaches 1.000 only because the guard falls back to the policy engine almost every time. No unsafe action reached the operator in any variant. The LLM does not improve action accuracy over the policy engine; its role is operator-facing wording, which this test does not score.
- Phone latency per recommendation (median): 18 s (bare), 30 s (context), 39 s (agent); mean prompt 271 / 633 / 740 tokens of a 1024 window; mean time to first token 4.8 / 10.9 / 12.7 s; decode 11.4 / 8.6 / 9.0 tokens/s. The model is reloaded on every call.
- LLM rows need Llama 3.2 1B on ExecuTorch: `nirikshak --config configs/default.toml eval-advisor`. Report `model_action_accuracy` (before the guard) separately from final accuracy (after the guard).

### Explain-only role on 200 scenarios

`data/advisor_scenarios.jsonl` (built by `scripts/make_scenarios.py`): 200 cases in 15 families, including unknown defect types and hostile labels. Expected actions are written per family from the policy text, not computed with the policy code. The prompt was tuned on the older 35 cases only.

| | Result |
|---|---|
| Policy engine, action correct | 200 of 200 (rule-table baseline: 84% correct, 16% unsafe) |
| Llama explanation accepted by the filter, first run | 191 of 200 |
| After fixing how odd labels are handled, which that run exposed | 196 of 200 |
| **On the phone** (OnePlus N6, 23 Dec 2026): actions correct / explanations accepted | **200 of 200 / 198 of 200** |
| On the phone: time per recommendation, median / p95 | **2.3 s / 3.3 s** (Phase 1: 18-39 s median) |
| On the phone: time to first token / decode | 0.53 s / 13.9 tokens/s |
| Swap test: explanation written for a different action accepted | 0 of 30,038 pairs |
| Swap test: right action but another case's text accepted | 22 of 8,106 pairs |

When a text is refused the operator sees the policy's own note, so every case still gets a correct instruction. What this does not show: the accepted texts are close rewordings (54 distinct sentences over 200 cases), and the pairs in the swap test are not independent. Two refusals are Llama's own safety training misreading a word ("I cannot provide guidance on manufacturing a defect").

All rows except the phone ones used the phone's own model file on an x86 machine (ExecuTorch 1.6, 2 threads), so they measure wording, not speed. Texts: [advisor_explain_x86.json](advisor_explain_x86.json).

### A bug the scenarios could not catch

Both scenario sets start from one given defect. Real boards have several, and until 23 Dec 2026 the inspector passed on the defect it was most *confident* about, not the *worst* one. On the 497 rejected DeepPCB test boards, 277 got advice for a milder defect than their worst, and on 121 a critical defect was hidden behind a minor one (advice: accept and continue). PASS / REJECT decisions were not affected. This also applies to the Phase 1 demo. Fixed: the worst defect now decides the advice and the log label; `test_worst_defect_decides_the_advice` covers it. It was found by a full rehearsal, not by a test.

### Questions about the log

`nirikshak ask "..."` and the dashboard. 120 questions written by the author: 40 for tuning, 80 held back, with typos and Hindi-English mix. A reading counts as correct only if intent, defect type, result and period are all right.

| Approach | Tuning set (40) | Held-back set (80), first run |
|---|---|---|
| Llama 3.2 1B fills in the query itself, best of 5 prompt formats | 16 | not run |
| Keyword matcher | 35 | 49 correct, 5 wrong, 26 no answer |
| Keyword matcher, then Llama rewrites what it cannot read | 39 | 56 correct, 10 wrong, 14 no answer |

Llama rescued some questions but doubled the wrong readings ("kal" became "this week"). So its reading is only offered as "Did you mean ...?" and nothing is answered until the operator confirms. The keyword list was then extended using the held-back misses; it now gives 74 of 80 with none wrong, which is no longer an independent score. All numbers in answers come from SQL, never from the model. A trend is reported only when a two-proportion test passes at 5%.

### Vision and Llama on the same cores

`nirikshak tune-station` measures inspection time while Llama writes explanations without a break, one board every 0.5 s. It searches 162 settings (threads, core type, pausing Llama during an inspection) on a small budget. A setting is refused if any decision changes or if advice takes longer than 4 s.

**OnePlus N6, 27 Dec 2026, current result.** 20 settings, then the winner against the unpinned default, 5 alternating pairs of 24 inspections:

| Llama generating all the time | Mean inspection | p95 | Mean time per explanation |
|---|---|---|---|
| Default (4 vision threads, 2 Llama threads, both running freely) | 420 ms | 534 ms | 2.37 s |
| Found (Llama on the big cores and paused during an inspection) | **229 ms** | **244 ms** | 3.17 s |

Pair by pair **0.55x** the time (range 0.54-0.57), same decisions; explanations take about 0.8 s longer. [Summary](tune_station_phone_3.txt). The day before: 462 to 244 ms, 0.53x ([log](tune_station_phone_2.txt)).

- Both rows are about twice as slow as on 24 Dec, because the inspector now also follows bent paper. With Llama paused, 1 and 4 vision threads take the same time (230 and 227 ms), so this is plain computation on one core. Limiting numpy to one thread helped only a little here (244 to 229 ms), far less than on a fully loaded 4-core PC (173 to 59 ms).
- Since that run the bending and alignment steps were rewritten to do the same calculation with less work: 50 to 34 ms per real photo on one PC core, same decisions on 45 photos (a few ms more with the finer pass added later that day). Not yet measured on the phone.
- Live station on the phone, before that rewrite: 657 ms p50, 949 ms p95 per judgement, of which finding the board 142 ms and aligning plus bending 468 ms (69 judgements).
- The earlier run below had a bug: "any core" did not undo an earlier pin, so **both** of its settings ran on the two fast cores only. It is kept for the record and should not be quoted.

**OnePlus N6, 24 Dec 2026, superseded.** 20 settings measured, then the winner against the default, 5 alternating pairs of 24 inspections (9 different boards, repeated). Medians over the 5 runs:

| Llama generating all the time | Mean inspection | p95 | Mean time per explanation |
|---|---|---|---|
| Default (4 vision threads, 2 Llama threads, both running freely) | 226 ms | 285 ms | 2.55 s |
| Found (2 vision threads, Llama paused during an inspection) | **119 ms** | **136 ms** | **2.19 s** |

Pair by pair the new setting takes **0.57x** the time (range 0.49-0.62), so inspection under load is about 1.75x faster. All decisions were unchanged. Full log: [tune_station_phone.txt](tune_station_phone.txt).

- **Pausing Llama is what helps.** The best setting without it reached 170 ms. Whether pinning to the big cores helps on top is not settled: on 26 Dec 2 threads on any core and on the big cores were again within 1%.
- **All 162 settings, 26 Dec.** The same bug spoiled the ratios of that run. Its nine pairs with vision and Llama both explicitly on the big cores are unaffected: in seven of them pausing cut inspection time by 23-56%. The other two each contain an outlier and are not counted: 449 ms with the pause, and 2.5 s without it.
- **The slow cores are no use here.** Vision on the six A55s took 490-560 ms, and Llama on them 7.6 s per explanation.
- **This is a worst case.** Llama talks without a break in this test. On a real line it is idle most of the time and the gain is smaller.
- **The ratios printed for tries 13-18 (0.25x) are wrong.** The default was re-measured during a disturbance (about 450 ms instead of 240). The milliseconds and the final comparison do not use it. The tool now measures a suspicious default three times and re-measures the best three settings. That version has not run on the phone yet.
- Not measured: energy, temperature, runs longer than about 12 minutes, or all 162 settings.

## 3. Training-free periodic mode (synthetic parts)

`nirikshak demo --n 150`: 150 PCB-like pad arrays, 43 defective, angles -6..6 degrees, uneven light. 0 false rejects, 3 escapes (small low-contrast blobs), ~200 ms per frame at 512 px (~180 ms with lattice reuse).
Real-data numbers come from `nirikshak bench mvtec --root <MVTec category>` (image and pixel AUROC).

## A second dataset: HRIPCB (2 Jan 2027)

10 real, green boards without components from Peking University, 693 photos. The model is the one trained on DeepPCB; nothing was trained on HRIPCB. The image preparation (green channel, scale 0.6) was chosen on boards 01 and 08, so the results are for the other 8 boards. `scripts/test_hripcb.py`.

| 8 boards, 513 photos with defects | Result |
|---|---|
| Boards rejected | **513 of 513** |
| Defects found | **2,284 of 2,297** (99.4%), 87 false detections (61 of them on board 11) |
| Right type, of the found defects of types the model knows | 1,841 of 1,897 (97%) |
| Same photos turned, shifted and with noise (up to 1 degree, 6 px, sd 5) | **513 of 513** rejected |
| Clean boards, turned, shifted and with noise (120) | 82 pass, 32 to a person, **6 rejected** |

**Read with care.** The defects were drawn into the photos in an image editor, and the tested photo and the golden photo are the same picture apart from that, which is easier than two real photos. The turn, shift and noise are simulated as well. "Missing hole" is found (387 of 387) but never named, because DeepPCB has no such type.

## Cause map (simulated only)

500 made-up lines per case, one design, 30 or 50 boards, 0.6 or 2 random defects per board on average. `nirikshak/causes.py`, not yet tried on a real line.

| Line | Right pattern shown | Any false pattern |
|---|---|---|
| Random defects only | – | 0.4-1.2% |
| The same short on about 30% of boards | 98-100% | at most 1% |
| Opens in one strip on about 40% of boards | 91-99% | the strip is also marked as a "same spot" in 6-16% |
| 95% missing copper | 95-100% | up to 1.2% |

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

**Vision pipeline (golden-image mode, first 200 pairs of DeepPCB group20085, 22 Dec 2026).** Screen on, wake lock held, 60 s between runs. Every run gave 190 REJECT and 10 ESCALATE, the same counts as the laptop.

| Run | Inspection p50 | p95 | Whole loop p50 | p95 | max | Boards/s |
|---|---|---|---|---|---|---|
| 1 | 129 ms | 267 ms | 144 ms | 290 ms | 587 ms | 6.4 |
| 2 | 123 ms | 184 ms | 137 ms | 198 ms | 368 ms | 7.1 |
| 3 | 123 ms | 177 ms | 135 ms | 190 ms | 368 ms | 7.2 |

Median time per stage (run 3): align 85 ms, compare 31 ms, classify 4 ms. "Inspection" excludes writing the log row; "whole loop" adds reading both images and logging. These are files, not live camera frames. Reproduce: `termux-wake-lock`, then `nirikshak --config configs/phone.toml run --source ~/DeepPCB/PCBData/group20085 --pairs --max 200 --quiet --no-advise`.

Phase 1 quoted 132 ms and 6.6 boards/s from 9 boards. The same code on these 200 boards measured 202 ms p50, 507 ms p95 and 3.6 boards/s (one run, phone state not controlled). The alignment step has since been changed to stop once the first fit is good, with identical accuracy on the test split.

**Vision pipeline (training-free periodic mode, `nirikshak demo --n 60`, 512 px working size):** p50 653 ms / p95 749 ms per frame (1.5 fps), 0 false rejects on 42 good frames, 2 of 18 defective frames missed. About 3x slower than the 2-core x86 VM (214 ms).

### KleidiAI on or off

Same ExecuTorch, model, 511-token prompt and 2 threads. The two builds differ only in `EXECUTORCH_XNNPACK_ENABLE_KLEIDI`. Five pairs in alternating order, 23 Dec 2026 (`scripts/bench_kleidi.py`).

| | KleidiAI on | KleidiAI off | On/off per pair, median (range) |
|---|---|---|---|
| Prompt reading (prefill) | 70.8 tok/s | **79.1 tok/s** | 0.87 (0.64-0.93) |
| Generation (decode) | 13.3 tok/s | 13.0 tok/s | 1.03 (0.96-1.07) |

KleidiAI was slower at prefill in all five pairs; the lowest ratio (0.64) is the very first run and may be a warm-up effect. Decode is a tie. The likely reason is in the kernel tables of ExecuTorch 1.6's XNNPACK: KleidiAI's fast path for block-wise 4-bit weights needs `i8mm`, which Cortex-A76 and A55 do not have. Without it, KleidiAI uses a 4x4 dot-product kernel, while the plain build uses XNNPACK's 4x16 one. This was read from the source, not profiled. The result holds for this chip and this version; chips with `i8mm` may well show the opposite. The build without KleidiAI is the default here.

**Test of that explanation, prepared 24 Dec 2026, not run yet.** `.github/workflows/arm-bench.yml` runs the same model on GitHub's Arm server, which has `i8mm`, in four variants: KleidiAI on or off, and `i8mm` visible or hidden from XNNPACK. If the explanation is right, KleidiAI loses at prefill with `i8mm` hidden (the phone's kernels) and does better with it visible. A profiler run lists the kernels that were really used. This is a server, so its speeds are not Nirikshak results.

Reproduce: `bash scripts/setup_device.sh`, then `nirikshak demo --n 60`; Llama: `llama_main --model_path=... --cpu_threads=2`.

## 5. Second device: Raspberry Pi 4 (4 GB, Cortex-A72, 3 Jan 2027)

Raspberry Pi OS 64-bit (Debian 13), OpenCV 4.10, the same nine boards on both devices, without advice. Decisions are the same: 1 pass, 8 reject.

| Vision, median per board | Total | Align | Bend |
|---|---|---|---|
| OnePlus N6 (one run) | 248 ms | 78 ms | 141 ms |
| Pi 4, numpy with Debian's reference BLAS (3 runs) | 411 ms | 92 ms | 284 ms |
| Pi 4, numpy with OpenBLAS (1 run) | **284 ms** | 92 ms | **150 ms** |
| Same, with Llama explaining the boards (1 run; Llama pauses during each inspection) | **289 ms** | 93 ms | 152 ms |

Installing `libopenblas0-pthread` halves the bend step. `scripts/setup_device.sh` does it. Llama was not running in the first three rows. After the reference BLAS runs: 49.6 C, no throttling. Later the same night the Pi reported that low supply voltage and throttling had happened at some point since it started (`0x50000`), so the first OpenBLAS run may be slower than it should be. The run with Llama followed a check that showed `0x0`.

Llama 3.2 1B on the same Pi (`llama_main`, the phone's `.pte`, prompt of 1,200 characters, 48 tokens written, one run each; 4 threads was run first and last with the same result):

| Threads | Reading | Writing |
|---|---|---|
| **4** | **15.6 tok/s** | **4.7 tok/s** |
| 3 | 11.9 tok/s | 4.8 tok/s |
| 2 | 8.1 tok/s | 4.7 tok/s |
| 1 | 4.1 tok/s | 2.5 tok/s |

63.3 C afterwards, no throttling. Reading grows with every core. Writing stops growing at 2 threads, which fits a limit in memory speed rather than in computing.
