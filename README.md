<div align="center">

# Nirikshak

### Real-time industrial defect detection and a quality-control assistant, entirely on an Arm smartphone

**Bharat AI-SoC Challenge 2026–27 · PS 5 - Real-time industrial defect detection & quality-control assistant**

[![CI](https://github.com/HUNT-001/NirikShak/actions/workflows/ci.yml/badge.svg)](https://github.com/HUNT-001/NirikShak/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![ExecuTorch](https://img.shields.io/badge/ExecuTorch-1.6-ee4c2c)
![Llama](https://img.shields.io/badge/Llama%203.2-1B%20on--device-6366f1)
![Licence](https://img.shields.io/badge/licence-MIT-green)

<img src="docs/media/app_tabs.jpg" width="960" alt="The five screens: Inspect, Boards, one board, Patterns and Report (example data)">

**Vision in OpenCV + Llama 3.2 1B on ExecuTorch, on a OnePlus N6 (MediaTek Dimensity 6360). No cloud, no GPU.**

[Report (PDF)](docs/Nirikshak_Report.pdf) · [Validation](docs/VALIDATION.md) · [Benchmarks](docs/BENCHMARKS.md) · [Roadmap](docs/ROADMAP.md)

</div>

---

## At a glance

| | Result |
|---|---|
| **DeepPCB** (official split, 500 images, 3,140 defects) | **0.959 F1 · 0.962 mAP** (class-aware), 4.3 MB model, CPU only. Authors' GPU CNN: 0.982 F1 (quoted, not re-run) |
| **Board groups never seen in training** (332 of those images) | **0.960 F1 · 0.962 mAP** |
| **Second dataset, HRIPCB** (8 real boards, 513 photos, defects added by editing; no training on it) | **513 of 513** defective rejected, 99.4% of defects found; clean boards re-captured in software: 6 of 120 rejected ([details](docs/BENCHMARKS.md)) |
| **Why not just YOLO?** YOLOv8n on the same test images, one image only | 0.924 F1 against **0.959**; finds 79% of shorts against **93%**; flags 93 of 500 simulated good boards against **0** rejected ([details and limits](docs/YOLO_BASELINE.md)) |
| **Real phone photos of printed boards** (70 hand-held, 12 sheets; development set) | 22 of 22 readable defective sheets rejected, **0 passed**; good sheets 21 pass, 2 to a person, 0 rejected ([details](docs/CAMERA.md)) |
| **Unusable photos** (wrong board, blur, dark, noise, out of frame: 11 conditions × 500 boards) | **0 passed**, 1 of 5,500 rejected as a defect; the rest go to a human |
| **Vision on the phone** | **123 ms** median inspection, 177–184 ms p95; **7.1 boards/s** for the whole loop including reading and logging (200 boards per run, runs 2 and 3 of 3; run 1: 129 / 267 ms, 6.4 boards/s). Same decision counts as the laptop |
| **Llama 3.2 1B on the phone** | **17.7 tok/s** decode (2 threads), 0.28 s to first token, 3.5 s load, 927 MiB RSS |
| **Vision while Llama is busy** (phone) | **229 ms** mean, against 420 ms by default (0.55x): `tune-station` found that pausing Llama for each inspection is what helps. Explanations take 3.2 s instead of 2.4 s |
| **QC assistant on the phone** (200 line situations) | **200 of 200 actions correct** (rule table: 16% unsafe). Llama's explanation accepted in 198; **2.3 s** median, 3.3 s p95 |

## Live on the phone

<table>
<tr>
<td align="center"><img src="docs/media/phone_inspection.gif" width="420"><br><sub>Inspection run in Termux: 1 PASS, 8 REJECT, each defect typed</sub></td>
<td align="center"><img src="docs/media/phone_dashboard.gif" width="230"><br><sub>Served by the phone (first version of the page)</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/media/llama_on_phone.png" width="420"><br><sub>ExecuTorch runner stats, live: 241 tokens at 13.0 tok/s while screen-recording</sub></td>
<td align="center"><img src="docs/media/phone_landscape.jpg" width="300"><br><sub>Landscape display (first version)</sub></td>
</tr>
</table>

## How it works

<p align="center"><img src="docs/media/flow.svg" width="900" alt="System flow: vision pipeline in the capture loop, language pipeline in a background thread"></p>

Two independent pipelines, as PS 5 asks:

- **Vision (capture loop, OpenCV on the Arm CPU).** The board under test is aligned to a golden board (phase correlation, then ECC affine). Missing and extra copper are found with an edge tolerance band. Each region is described by its topology change (copper pieces, holes, touching conductors, remaining width) and an 8×8 appearance patch. A 300-tree random forest (4.3 MB) labels it as one of the six DeepPCB classes, and severity is graded from area and width loss. The most confident region decides **PASS / REJECT / ESCALATE**. Before any of this, a validity check sends unusable photos and wrong boards to a human instead of judging them.
- **Language (background thread, ExecuTorch).** Defect events are queued and bursts are coalesced. The context builder retrieves the plant policy with BM25 and packs it with line history into a 1024-token budget. The policy engine decides the action, urgency and check. **Llama 3.2 1B** explains that decision to the operator in two sentences. An explanation that names another action, invents a number or copies the prompt is discarded and the procedure text is shown instead. (The Phase 1 mode, where Llama proposes the action and a guard clamps it, is still available as `llm_agent`.) For multilayer boards, `station --layers 0,1,2,3` checks every layer before pressing and says "ready to press" only when all have passed. Operators can also ask about the log in plain words (`nirikshak ask "how many shorts today"` or on the dashboard); the numbers come from SQL, and Llama is only used to suggest what an unclear question means. If the model fails, a deterministic policy engine answers, so inspection never waits and the operator always gets a safe action.
- **The page.** Five tabs made for a phone: Inspect (camera, verdict, what to do), Boards (every board with its defects marked, and the good board to compare), Patterns, Report (shift numbers, CSV, PDF) and Ask. A person can record their own decision; it is kept next to the system's and never replaces it. Alerts can be spoken in English, Hindi or Telugu. The page updates only when something changed.
- **Cause map.** The dashboard maps where defects fell on the last 50 boards. The same spot on several boards points to the phototool, a narrow strip to a conveyor wheel or spray nozzle. A pattern is shown only if it is very unlikely by chance (`nirikshak/causes.py`).

<p align="center"><img src="docs/media/pipeline.jpg" width="820" alt="Golden board, board under test, annotated result"></p>

### PS 5 requirements → code

| Requirement | Where |
|---|---|
| Detect surface defects, cracks, anomalies | `reference.py` (golden image), `localize.py` (lattice / texture) |
| Classify type and severity | `reference.RefModel`, `classify.py`, `gate.grade` |
| Alert operators with actionable recommendations | `agent/assistant.py`, `server.py` dashboard |
| Log inspection results | `store.py` (decision, regions, latency, advice) |
| Real time at the edge, no cloud | everything on device; LLM off the capture path |
| **Llama + ExecuTorch on device** | `scripts/export_llama.sh`, `.github/workflows/android-runner.yml`, `agent/runner.py` |

## Stack, and why

| Layer | Choice | Why |
|---|---|---|
| Vision | **OpenCV** (alignment, features, RTrees) | Fast on a phone CPU, no DL runtime, 4.3 MB model |
| LLM runtime | **ExecuTorch 1.6**, XNNPACK Arm dot-product kernels | PyTorch's on-device runtime. The kernel set was chosen by measurement: KleidiAI read prompts 13% slower on this chip ([why](docs/BENCHMARKS.md#kleidiai-on-or-off)) |
| Model | **Llama 3.2 1B Instruct**, 8-bit dynamic activations / 4-bit weights (group 128), 4-bit embeddings | 766 MB, fits next to the vision pipeline in phone memory |
| Build | **GitHub Actions** (Android NDK) | Runner and `.pte` built reproducibly, no local toolchain needed |
| Device | **OnePlus N6**, Dimensity 6360 (2× A76 + 6× A55), Termux | A budget phone stands in for a low-cost line-side Arm box |
| Operator UI | stdlib HTTP server + SQLite | Zero extra dependencies; any browser on the LAN |

### Optimizations that mattered

| Technique | Effect |
|---|---|
| 8da4w quantization + 4-bit embeddings | Model about 3× smaller than bf16 (766 MB) |
| **2 threads, pinned to the big cores** | 17.7 tok/s vs 15.9 at 4 threads and 16.3 at 6; the little A55 cores slow every decode step |
| Priority context packing, compact tool signatures | Policy and defect facts always fit the 1024-token window |
| Async advisor + event coalescing | Vision never blocks; a burst of identical defects costs one Llama call |
| Classical features + small forest instead of a CNN | 34 ms per DeepPCB image on a 2-core x86 CPU, 123 ms on the phone |

## Insights carried over from Anvil (adaptive-llm-quantization)

[Anvil](https://github.com/HUNT-001/adaptive-llm-quantization) is my earlier study of LLM quantization on a mid-range Arm phone (iQOO Z7s, Snapdragon 695, Qwen2.5-1.5B on llama.cpp). It is vendored here as `anvil/` (`nirikshak tune-llm`). Three of its findings shaped Nirikshak:

<p align="center"><img src="docs/media/anvil_kleidiai.png" width="640" alt="Anvil: KleidiAI accelerates Q4_0 and Q8_0 but not Q4_K_M"></p>

1. **Pick the format that has an Arm kernel, not the popular one.** In llama.cpp, KleidiAI accelerates `Q4_0`/`Q8_0` but not the widely shipped `Q4_K_M`, so the 8-bit model prefilled **2.3× faster** than the 4.5-bit one (67.4 vs 29.3 tok/s). For Nirikshak I applied the same rule and measured both kernel sets on the phone. This time XNNPACK's own dot-product kernels won, because the Dimensity 6360 has no `i8mm`. The lesson is to measure on the device, not to assume.
2. **Mobile speed numbers drift, so label them.** Anvil measured a **−44% drift** in the *same* configuration within one 25-minute session. Here, headline claims rest on deterministic quantities (F1, mAP, model size, safety), and speed is reported as within-session comparisons. For example, the same Llama run decodes at 17.7 tok/s normally and 13.0 tok/s while the screen is being recorded.
3. **Search the export config per device.** Anvil's budgeted search found a mixed-precision config that beat greedy and random search in 12/12 trials. Here the method is applied to the whole station: `nirikshak tune-station` searches how vision and Llama should share the phone's cores, under hard limits (same decisions, advice in time), and confirms the winner against the default in alternating runs. On the phone it cut inspection time under load to 0.55x of the default ([details](docs/BENCHMARKS.md)). `nirikshak tune-llm`, a simpler search over ExecuTorch export options, has only been run on a mock so far.

## Reproducibility: how every result here was produced

Every number in this README comes from a command below. Full tables: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Result | Command | Where it ran |
|---|---|---|
| Per-class, unseen-board and bad-photo results | `make validate PCB=data/DeepPCB/PCBData` | 2-core x86 VM, ~10 min |
| DeepPCB F1 / mAP against baselines | `make bench-deeppcb PCB=data/DeepPCB/PCBData` | 2-core x86 VM |
| Phone vision latency, decisions | `nirikshak --config configs/phone.toml run --source ~/pairs --pairs` | OnePlus N6 |
| Llama speed, memory | `llama_main ... --cpu_threads 2` | OnePlus N6 |
| Assistant accuracy / safety | `nirikshak --config configs/phone.toml eval-advisor` | OnePlus N6 |
| Periodic mode, synthetic | `nirikshak demo --n 60` | OnePlus N6 and x86 |

### 1. Laptop: no device, no dataset

```bash
git clone https://github.com/HUNT-001/NirikShak && cd NirikShak
pip install -e .[dev]
make test                                     # unit tests: detection, gate, agent loop, context budget, dashboard
nirikshak demo --n 150 --serve 8000           # synthetic parts, dashboard at http://localhost:8000
nirikshak eval-advisor --variants rules,policy
```

### 2. DeepPCB benchmark

```bash
git clone https://github.com/tangsanli5201/DeepPCB data/DeepPCB
make bench-deeppcb PCB=data/DeepPCB/PCBData   # trains on trainval (~30 s), evaluates on the official test split
```

A trained model ships in `models/deeppcb_ref.*`, so reference mode works without retraining.

### 3. Build the Llama model and Android runner (GitHub Actions)

The model is gated, and cross-compiling ExecuTorch locally is slow, so both are built in CI:

1. Accept the Llama 3.2 licence on Hugging Face (`meta-llama/Llama-3.2-1B-Instruct`) and create a read token.
2. Add it to the repo as the Actions secret `HF_TOKEN`.
3. **Actions → android-runner → Run workflow** (defaults: `group_size=128`, `max_seq=1024`).
4. Download the artifacts: `llm-runners-arm64-kleidi-OFF` (`llm_server` and `llama_main`) and, when you tick **model**, `llama-model` (`.pte` + `tokenizer.model`). `llm-runners-arm64-kleidi-ON` is the same build with Arm's KleidiAI kernels. Try it first if your chip has `i8mm` (`grep i8mm /proc/cpuinfo`), and compare with `scripts/bench_kleidi.py`.

The workflow pins ExecuTorch `v1.6.0`, builds the runners with the NDK and XNNPACK, with and without KleidiAI, and exports with `scripts/export_llama.sh` (8da4w, group 128, 4-bit embeddings, 1024 context).

### 4. Phone setup (Android + Termux)

```bash
pkg update && pkg install -y git
git clone https://github.com/HUNT-001/NirikShak ~/NirikShak && cd ~/NirikShak
bash scripts/setup_device.sh                  # x11-repo, opencv-python, numpy, dbus, editable install
termux-setup-storage                          # access to Downloads for the CI artifacts
mkdir -p ~/llama && cd ~/llama
unzip ~/storage/downloads/llm-runners-arm64-kleidi-OFF.zip && unzip ~/storage/downloads/llama-model.zip
chmod +x llama_main llm_server
```

`configs/phone.toml` points the runner at `~/llama` (`mode = "server"`: a resident process that loads the model once, 2 threads) and enables golden-image mode.

### 5. Run the demo on the phone

```bash
# nine DeepPCB pairs: one clean board + eight defective
git clone --depth 1 https://github.com/tangsanli5201/DeepPCB ~/DeepPCB
mkdir -p ~/pairs && cd ~/DeepPCB/PCBData/group20085/20085
for i in $(seq 20085291 20085298); do cp ${i}_test.jpg ${i}_temp.jpg ~/pairs/; done
cp 20085291_temp.jpg ~/pairs/0clean_test.jpg && cp 20085291_temp.jpg ~/pairs/0clean_temp.jpg

# Llama on the phone CPU
~/llama/llama_main --model_path ~/llama/llama3_2_1b.pte --tokenizer_path ~/llama/tokenizer.model \
  --cpu_threads 2 --seq_len 256 --prompt "A PCB has a short circuit defect. What should the operator check?"

# inspection + Llama advisor + dashboard (open http://127.0.0.1:8000 in the phone browser)
cd ~/NirikShak && export PYTHONUNBUFFERED=1
nirikshak --config configs/phone.toml run --source ~/pairs --pairs --serve 8000 --hold
```

For a live camera, use the IP Webcam app: `--source http://127.0.0.1:8080/shot.jpg`, and set `[product] template` to a golden photo of the board. Without one, every frame is escalated.

On a Raspberry Pi 4/5 with the 64-bit OS, `bash scripts/setup_device.sh` and the same pairs give `nirikshak --config configs/pi.toml run --source ~/pairs --pairs --no-advise`. For Llama there, build the runner with **Actions → pi-runner** and put it in `~/llama` with the phone's `.pte` and `tokenizer.model`.

### 6. Assistant evaluation on the phone

```bash
nirikshak --config configs/phone.toml eval-advisor --report ~/advisor_eval_phone.json   # ~35 cases × 5 variants; runs for hours
```

Final accuracy is reported after the guard, separately from the model's own accuracy before the guard (see [BENCHMARKS §2](docs/BENCHMARKS.md)).

## Repository layout

```
nirikshak/
  reference.py localize.py lattice.py gate.py classify.py     vision + decision
  pipeline.py store.py server.py source.py cli.py             runtime + dashboard
  web/index.html report.py shots.py causes.py                 the page, shift report, board pictures, patterns
  agent/  assistant.py context.py tools.py knowledge.py runner.py evaluate.py kb/*.md
  validity.py validate.py                                     photo check, validation report
  bench.py llm_tune.py synth.py                               benchmarks, Anvil hook, synthetic data
anvil/                quantization-search agent (from adaptive-llm-quantization)
scripts/              export_llama.sh build_runner_android.sh setup_device.sh train_classifier.py make_golden.py
configs/              default.toml (laptop) · phone.toml (Termux) · pi.toml (Raspberry Pi)
.github/workflows/    ci.yml · android-runner.yml (runner + model export)
docs/                 Nirikshak_Report.pdf VALIDATION.md BENCHMARKS.md ROADMAP.md PHASE2_PLAN.md media/
```

## Credits

**Team Nirikshak:** Tanush Pavan Vakkalagadda, Amrita Vishwa Vidyapeetham, Coimbatore Campus · Mentor: Sivraj.P, Department of EEE.

Builds on my earlier projects [DriftSense](https://github.com/HUNT-001/DriftSense) (lattice localisation, calibrated confidence) and [adaptive-llm-quantization](https://github.com/HUNT-001/adaptive-llm-quantization) (Anvil). DeepPCB dataset: Tang et al., [tangsanli5201/DeepPCB](https://github.com/tangsanli5201/DeepPCB). Llama 3.2 is used under the Llama 3.2 Community License.

MIT licence.
