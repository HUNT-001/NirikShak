# Nirikshak: Real-Time Industrial Defect Detection and Quality-Control Assistant
Bharat AI-SoC Challenge 2026-27, Problem Statement 5. Team: <names, roles>. Repo: github.com/HUNT-001/NirikShak

> Draft skeleton. Items marked TODO need a measurement or a photo. Target 6-10 pages.

## 1. Problem and approach
An inspection station that finds defects, grades them, tells the operator what to do and logs everything, with no cloud. Two separate pipelines, as PS5 requires:
- **Vision pipeline** (OpenCV, CPU): detect, localise, classify type and grade severity, in the capture loop.
- **Language pipeline** (Llama 3.2 1B Instruct on ExecuTorch): turns a defect plus line history and written plant policy into an operator recommendation. Runs in a worker thread and never blocks capture.

## 2. System architecture
TODO diagram: camera -> vision pipeline -> calibrated gate (PASS / REJECT / ESCALATE) -> event log (SQLite) -> advisor (Llama, tools, guard) -> operator dashboard + alerts.
Hardware: OnePlus N6 (Dimensity 6360, 2 big + 6 little Arm cores, 6 GB), Android + Termux, phone camera. No cloud, no GPU.

## 3. Vision pipeline
- **Periodic parts, no golden image:** lattice FFT (from the team's DriftSense) finds the repeat; each cell is compared with its 24 lattice neighbours (median, robust z-score). Falls back to a median-background residual for textures.
- **Golden-template mode (PCB):** phase-correlation + ECC affine alignment, tolerant extra/missing-copper difference, topology features (copper pieces, holes, touching conductors, remaining width), 8x8 appearance patches, OpenCV random forest (300 trees, 4.3 MB), six DeepPCB classes.
- **Calibrated decision gate:** PASS / REJECT / ESCALATE thresholds from Wilson 95% bounds on good and defective samples, so the escape and false-reject rates are stated with confidence limits, not point estimates.
- **Severity:** defect class, area fraction, peak score and remaining conductor width map to minor / major / critical.

## 4. Language pipeline (Llama on ExecuTorch)
- **Model and export:** Llama 3.2 1B Instruct, ExecuTorch v1.6.0, XNNPACK, 8da4w group 128, 4-bit embeddings, 1024 context, 766 MB. Exported in CI (`.github/workflows/android-runner.yml`) and run with the `llama_main` runner built for Android arm64.
- **Context window:** sections packed by priority into a token budget (window minus generation minus tool-round reserve): policy first, then defect facts, line trend, similar events, retrieved SOP text. Compact tool signatures instead of JSON schemas, because schemas consumed most of a 1024-token window in testing.
- **Tools:** get_line_trend, get_similar_events, lookup_sop, get_product_info, in Llama 3.x pythonic call format, parsed with `ast.literal_eval` only.
- **Knowledge base:** BM25 retrieval over the plant policy and defect SOPs (`nirikshak/agent/kb/`).
- **Safety guard:** the recommended action can never be weaker than the policy floor or stronger than the ceiling; a deterministic policy engine is the fallback if the model times out or answers badly.
- **Event coalescing:** identical defects arriving in a burst cost one Llama call.

## 5. Results
### 5.1 DeepPCB (500 official test boards, 3140 defects)
Table from docs/BENCHMARKS.md section 1: 0.943 F1 / 0.950 mAP, 34 ms per image on CPU. Naive diff 0.013; aligned diff without classifier 0.43; authors' GPU CNN 0.982 (quoted, not re-run). State plainly that the supervised GPU network is still ahead.
### 5.2 Assistant accuracy (35 golden situations, run on the OnePlus N6)
| Variant | Final accuracy (after guard) | Unsafe | Valid model answers | Model action correct (when valid) | Guard overrode model | Median latency |
|---|---|---|---|---|---|---|
| rules (old table) | 0.857 | 0.143 | - | - | - | 1 ms |
| policy engine | 1.000 | 0.000 | - | - | - | 1 ms |
| llm_bare | 1.000 | 0.000 | 2.9% | 0 of 1 | 2.9% | 18 s |
| llm_context | 0.914 | 0.000 | 31% | 2 of 11 | 17% | 30 s |
| llm_agent | 0.943 | 0.000 | 51% | 3 of 18 | 37% | 39 s |

State plainly: a 1B model without fine-tuning is not reliable at choosing the action. The deterministic guard and fallback make the system safe (0% unsafe); the LLM contributes operator-facing wording, not accuracy. The 100% policy score is by construction. Tool use raised the share of valid answers (31% to 51%) but not the model's correctness. Limitations: 35 hand-written cases, tiny per-variant samples. Planned fix: fine-tune on the policy and constrain the output format.
### 5.3 On-device measurements (OnePlus N6)
Table from docs/BENCHMARKS.md section 4. TODO: prefill speed on a ~600-token prompt, end-to-end latency defect -> recommendation, 10-minute thermal run (frame rate and generation speed over time), battery drain.
### 5.4 Second dataset
TODO MVTec texture categories (image / pixel AUROC) with `nirikshak bench mvtec`.

## 6. Demo
TODO photo of the rig; screenshot of the dashboard with an alert and recommendation; link to the 3-4 minute video.

## 7. Limitations and next steps
- No golden image on non-periodic parts gives weak results (0.10 F1 on DeepPCB); reference mode needs a good board.
- Throughput 1.5 fps at 512 px in periodic mode; reduce working size or crop to regions of interest.
- Phase 2: small crop CNN to close the gap to 0.98 F1, few-shot detector for non-periodic objects, keep Llama resident between calls, fine-tune Llama on the plant policy, ARM KleidiAI kernels.

## 8. Reproducibility
Every number comes from a script in the repo (`make bench-deeppcb`, `nirikshak eval-advisor`, `nirikshak demo`). CI on x86 and arm64. Licence MIT.
