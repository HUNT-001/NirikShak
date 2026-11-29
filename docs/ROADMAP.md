# Roadmap: Bharat AI-SoC 2026–27, PS5

Deadlines: **Phase 1 (report + code + demo): 23 Nov 2026** · shortlist mid-Dec · **Phase 2 PoC: 5 Feb 2027** · finals 15–16 Feb 2027.
Every claim in the report must come from a command below. "Done" means the command ran and the number is in `docs/`.

## Where we are (8 Nov)

| Area | Status | Evidence |
|---|---|---|
| Golden-template PCB mode | done: 0.943 class F1, 0.950 mAP, ~34 ms on 2-core CPU | `docs/bench_deeppcb.json` |
| Training-free periodic mode | done on synthetic parts; real data pending | `nirikshak demo` |
| Calibrated PASS/REJECT/ESCALATE gate | done | `nirikshak calibrate` |
| QC assistant: context packing, 4 tools, KB, guard, coalescing | done; tested with a stand-in runner | `pytest`, `docs/advisor_eval.json` |
| Llama 3.2 1B on ExecuTorch on the phone | **not done**: required by PS5 | step B below |
| Device latency, memory, thermals | **not measured** | step C below |
| MVTec / NEU numbers | **not measured** | step A below |

## Phase 1: 9–22 Nov (submit on the 22nd, one day spare)

Suggested split for three people: **V** = vision, **L** = Llama/ExecuTorch, **D** = device, demo and report. If you are two, merge D into V.

### A. Vision numbers on real data (V, 9–14 Nov)
1. Download MVTec AD (mvtec.com, free for research) and NEU-CLS. Put them under `data/` (gitignored).
2. Template-free mode, per texture category (`grid`, `carpet`, `tile`, `leather`, `wood`):
   `nirikshak bench mvtec --root data/mvtec/grid --report docs/bench_mvtec_grid.json`.
   Expect it to be strong on `grid`/`carpet` (periodic) and weak on objects; report that honestly.
3. For each category: `nirikshak calibrate --good data/mvtec/grid/test/good --defect data/mvtec/grid/test` and put the escape and false-reject Wilson bounds in the report.
4. Train the defect-type classifier (RTX 4060): build `data/cls/{train,val}/<label>/` from NEU-CLS plus MVTec defect crops, then `python scripts/train_classifier.py --data data/cls`. Report val accuracy and per-class confusion.
5. Optional, high value: a 64x64 crop CNN for DeepPCB types, exported to ONNX and used in place of the forest. Class-agnostic F1 is already 0.956, so better classification is how to close the gap towards 0.98.

### B. Llama 3.2 1B on ExecuTorch (L, 9–15 Nov). This is the PS5 requirement.
1. Accept the Llama 3.2 licence on Hugging Face and download `meta-llama/Llama-3.2-1B-Instruct` (`original/` folder: `consolidated.00.pth`, `params.json`, `tokenizer.model`).
2. Install ExecuTorch from a **pinned release tag** on Linux or WSL2 (`./install_executorch.sh`). Write the tag in the README.
3. Export: `ET_ROOT=… LLAMA_DIR=… bash scripts/export_llama.sh 64 4,32 1024 models/llm/llama3_2_1b.pte`. If your tag moved the entry point, use `extension/llm/export` with the same options.
4. Build and push the runner: `ANDROID_NDK=… bash scripts/build_runner_android.sh`, then `adb push` the `.pte` and `tokenizer.model` to `/data/local/tmp/nirikshak`.
5. Smoke test from the laptop with `[runner] mode = "adb"`:
   `nirikshak --config configs/default.toml advise --event '{"decision":"REJECT","label":"open","severity":"critical"}'`.
   The output must say `"source": "llama-executorch/llm_agent"` and show `stats.ttft_ms`.
6. Measure all variants on the phone: `make eval-advisor`. In the report, show `model_action_accuracy` (Llama alone) **and** final accuracy (after the guard), plus context tokens and TTFT. Do not hide a weak Llama number: the guard is the design answer to it.
7. Tune: `nirikshak --config configs/default.toml tune-llm --budget 12`. Report the Anvil search vs the 72-point grid (evaluations used and the best config).

### C. On the device (D, 12–18 Nov)
1. Termux on the OnePlus N6: `pkg install git python`, clone, `bash scripts/setup_device.sh`, then `nirikshak demo --n 60` (self-test).
2. Camera: install the "IP Webcam" app, then `nirikshak run --source http://127.0.0.1:8080/shot.jpg --serve 8000` and open the dashboard on the laptop over Wi-Fi.
3. Measure per stage on the phone (`latency_ms_p50/p95` from `run`, `ttft_ms` and `decode_tok_s` from the advisor): idle, then a 10-minute soak to check thermal throttling. Record RAM with `top`. These go in the report table.
4. Run the LLM in `local` mode inside Termux too, so the whole system runs on the phone with no laptop.

### D. Demo, report, video (D with everyone, 17–22 Nov)
1. **Demo rig**: phone on a stand, even lighting, printed DeepPCB test boards (with and without defects) and a real PCB if you have one. Show PASS, REJECT, ESCALATE, a repeat that triggers STOP_LINE (show the same defect twice), and the advisor's answer with its tool calls.
2. **Report** (6–10 pages): problem and users; architecture diagram (vision and LLM as separate pipelines, as PS5 asks); methods (lattice, golden template plus topology, calibrated gate, agent with context budget, tools and guard, Anvil); results tables (DeepPCB, MVTec, advisor variants, device latency, memory); limitations (template-free mode is weak on non-periodic objects; the deep CNN is still better on DeepPCB; policy accuracy is 100% by construction); responsible use (human in the loop through ESCALATE; the guard never lets the LLM weaken a decision).
3. **Video** (3–4 min): 20 s problem, 60 s live demo, 60 s how it works, 40 s numbers, 20 s what's next.
4. Final checks: `make lint test`, README commands copy-paste clean on a fresh clone, repo public, then fill in the submission form.

## Phase 2: Dec – 5 Feb (if shortlisted)

| # | Work | Why | Measure |
|---|---|---|---|
| 1 | Crop CNN for PCB defect types (ONNX, ~1 MB) | close 0.943 → ≥0.97 F1 | DeepPCB F1/mAP |
| 2 | PatchCore-lite: few-shot memory bank on a small ONNX backbone, fused with the lattice score | objects where the template-free mode is weak | MVTec image/pixel AUROC across all 15 categories |
| 3 | Persistent LLM process (ExecuTorch runner as a service) and KV-cache reuse of the fixed system prompt | `llama_main` reloads the model on every call | TTFT, load_ms → 0 |
| 4 | LoRA fine-tune of Llama 3.2 1B on policy-consistent advisories (from `policy_advice` plus paraphrases), then export via QAT or SpinQuant | raise Llama's own accuracy before the guard | `model_action_accuracy`, guard override rate |
| 5 | Operator Q&A ("why was this scrapped?") and an end-of-shift summary from the log | richer assistant | qualitative + latency |
| 6 | Speed: 384 px working size, KleidiCV-backed OpenCV ops, float16 | real-time on the A55 cores | FPS on the N6 |
| 7 | Pi 5 + AI HAT+ variant: vision on Hailo, Llama on the CPU | second hardware story | FPS, power |

## Risks

| Risk | Mitigation |
|---|---|
| ExecuTorch export or Android build breaks on your tag | pin the tag; fall back to running `llama_main` on Linux arm64 (Pi 5 or a WSL ARM build) for the numbers; keep the stand-in runner for CI only |
| Llama 1B gives wrong actions | the guard enforces the policy floor and ceiling; report `model_action_accuracy` honestly and use Phase 2 #4 to improve it |
| Phone too slow for the 512 px lattice | `work_px = 384`; lattice reuse; the golden-template mode is ~6x cheaper |
| Not enough time | order of priority: B (required) > C > A > demo polish |
