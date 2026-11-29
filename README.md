# Nirikshak: on-device defect inspection with a Llama QC assistant

**Bharat AI-SoC Challenge 2026–27 · Problem Statement 5: Real-Time Industrial Defect Detection & Quality-Control Assistant**

Nirikshak inspects parts on an Arm device, says when it is not sure, and gives the operator a disposition and a concrete check from Llama 3.2 1B running on-device through ExecuTorch. Nothing goes to the cloud.

<p align="center"><img src="docs/media/deeppcb_example.jpg" width="420" alt="DeepPCB test board: all nine defects found and typed in 35 ms on CPU"></p>

## Results

| | Nirikshak | Baselines on the same data and machine |
|---|---|---|
| **DeepPCB** (official split and metric) | **0.943 F1, 0.950 mAP** (class-aware), 34 ms/image, CPU only, 4.3 MB model | naive XOR: 0.013 F1 · aligned diff without classifier: 0.43 F1 (any class) · authors' supervised CNN on GPU: 0.982 F1 (quoted) |
| **QC assistant** (35 golden line situations) | policy guard: 100% actions, 0% unsafe, 100% grounded checks | rule table: 85.7% actions, **14.3% unsafe**, 0% grounded |
| **Training-free periodic mode** (synthetic) | 0 false rejects, 3 escapes out of 43 defects, ~210 ms/frame at 512 px | – |

Full tables, settings and caveats: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Next steps: [docs/ROADMAP.md](docs/ROADMAP.md).

## How it works

```
camera ─► detect ──┬─ reference mode (golden image): ECC affine align → tolerant diff → topology + appearance features
                   │                                  → random forest: open / short / mousebite / spur / copper / pin-hole / false alarm
                   └─ auto mode (no golden image):   lattice FFT → compare each repeat with its 24 neighbours (periodic parts)
                                                      or median-background residual (textures) → robust z-scores
       ─► severity (IPC width-loss rule for bites and pin-holes) ─► gate: PASS · REJECT · ESCALATE (not sure → human)
       ─► SQLite log + dashboard (http://<device>:8000)
       ─► QC assistant, async, only for REJECT/ESCALATE, bursts coalesced into one call
            facts computed in code: line trend, same-type and same-location repeats, matching procedure and policy
            → packed into the exported context window by priority (token budget, truncation report)
            → Llama 3.2 1B (ExecuTorch, XNNPACK 8da4w) answers JSON or calls tools: get_line_trend · get_similar_events · lookup_sop · get_product_info
            → validate → guard (policy floor: critical never CONTINUE; ceiling: no STOP_LINE without repeat evidence)
            → fallback: deterministic policy engine, labelled as such
```

Vision and LLM are separate pipelines, as PS5 asks: vision runs in OpenCV on the CPU in the capture loop; Llama runs in ExecuTorch on the CPU in a worker thread.

## PS5 requirements → code

| Requirement | Where |
|---|---|
| Detect surface defects, cracks, anomalies | `reference.py` (golden image), `localize.py` (lattice / texture) |
| Classify type and severity | `reference.RefModel`, `classify.py` (ONNX), `gate.grade` |
| Alert operators with actionable recommendations | `agent/assistant.py`, `server.py` dashboard |
| Log inspection results | `store.py` (decision, regions, latency, advice) |
| Real time at the edge, no cloud | all on device; LLM off the capture path |
| **Llama + ExecuTorch on device** | `scripts/export_llama.sh`, `scripts/build_runner_android.sh`, `agent/runner.py` |

## Quick start (no device, no dataset)

```bash
pip install -e .[dev]
make test                          # 39 tests: detection, gate, agent loop with a stand-in runner, context budget, dashboard, benchmarks
nirikshak demo --n 150 --serve 8000
nirikshak eval-advisor --variants rules,policy
```

## Reproduce the DeepPCB result

```bash
git clone https://github.com/tangsanli5201/DeepPCB data/DeepPCB
make bench-deeppcb                 # trains on trainval (~30 s), evaluates on test, writes docs/bench_deeppcb.json
```

A trained model is included (`models/deeppcb_ref.*`), so reference mode works without retraining.

## On the device (Android Termux or Raspberry Pi 5)

```bash
bash scripts/setup_device.sh
nirikshak --config configs/default.toml run --source http://127.0.0.1:8080/shot.jpg --serve 8000   # phone + IP Webcam app
nirikshak --config configs/default.toml run --source 0 --serve 8000                                   # Pi + USB camera
```

Golden-image mode: set `[product] template = "golden.png"` and `ref_model = "models/deeppcb_ref"` in the config.

## Llama 3.2 on ExecuTorch

```bash
export ET_ROOT=~/executorch LLAMA_DIR=~/Llama-3.2-1B-Instruct/original ANDROID_NDK=~/android-ndk
bash scripts/export_llama.sh 64 4,32 1024 models/llm/llama3_2_1b.pte     # group size, embedding quant, context window
bash scripts/build_runner_android.sh                                     # cross-compile and push llama_main
# configs/default.toml: [runner] mode = "adb" (laptop drives the phone) or "local" (on the device)
nirikshak --config configs/default.toml advise --event '{"decision":"REJECT","label":"open","severity":"critical"}'
nirikshak --config configs/default.toml eval-advisor                     # all variants, on the device
nirikshak --config configs/default.toml tune-llm --budget 12             # Anvil: pick the export config for this device
```

The context window is managed explicitly: the prompt is packed against `seq_len − max_new_tokens − tool-round reserve`, with exact Llama 3 token counts when `tiktoken` is installed (conservative estimate otherwise). Every answer reports what was kept, cut and dropped.

## Layout

```
nirikshak/
  reference.py  localize.py  lattice.py  gate.py  classify.py      vision + decision
  pipeline.py  store.py  server.py  source.py  cli.py              runtime
  agent/  assistant.py  context.py  tools.py  knowledge.py  runner.py  evaluate.py  kb/*.md
  bench.py  llm_tune.py  synth.py                                  benchmarks, Anvil, synthetic data
anvil/          quantization-search agent (from adaptive-llm-quantization)
scripts/        export_llama.sh  build_runner_android.sh  setup_device.sh  train_classifier.py  make_golden.py
data/           golden_advice.jsonl          configs/  default.toml          docs/  BENCHMARKS.md  ROADMAP.md
```

Builds on my earlier work: [DriftSense](https://github.com/HUNT-001/DriftSense) (lattice localisation, calibrated confidence) and [adaptive-llm-quantization](https://github.com/HUNT-001/adaptive-llm-quantization) (Anvil). DeepPCB dataset: Tang et al., [github.com/tangsanli5201/DeepPCB](https://github.com/tangsanli5201/DeepPCB).

MIT licence.
