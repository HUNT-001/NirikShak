# Nirikshak: Phase 2 (PoC) plan

Submission **5 Feb 2027** · finals with live virtual demo and jury Q&A **15–16 Feb 2027** · one winner per problem statement.
Written 18 Dec 2026, schedule compressed 22 Dec, scope revised 24 Dec after reviewing past winners and other public entries. Solo team: about 30 hands-on hours in total, software first, lab second.

## 1. Where we stand

**What already works:** vision + Llama + ExecuTorch running on an Arm phone, offline, with a deterministic safety guard. DeepPCB 0.943 F1. Reproducible scripts and CI.

**What the Phase 1 review got right:**
- There is no independent validation beyond DeepPCB.
- The 132 ms and 6.6 boards/s figures are reported without saying what each one measures.
- The template-free mode is weak.
- Llama's own action quality is weak, and each recommendation takes 18–39 s.
- The confidence numbers come from 35–42 cases, which is too few.
- Severity thresholds are presented as if they were IPC values.

**Where this plan departs from the review:**

| Review says | Decision | Why |
|---|---|---|
| Re-run the authors' GPU CNN as a baseline | **Partly.** Don't reproduce their CNN; train **YOLOv8n on the same DeepPCB split** and run it on the same phone with ExecuTorch/XNNPACK. Timebox: 1 day. | This answers "why not YOLO?" with accuracy, latency and size measured side by side on our own Arm device, which is worth more than a GPU number. |
| Independent real PCB images | **Yes:** HRIPCB (PKU-Market-PCB) plus our own boards | HRIPCB ships its 10 **template boards** (`PCB_USED`) and a `rotation` folder, so golden-reference mode can be tested on it as is. It has 693 real colour photos and 5 of DeepPCB's 6 classes. Its defects were added digitally, so we must say so. Our own boards fill that gap. |
| MVTec / NEU / Kolektor | **Skip** | They test capabilities we are not claiming. |
| 200–500 advisory scenarios | **Yes, 200**, generated from templates, with 40 reviewed by the mentor | Achievable, and 0 failures in 200 gives an upper bound of about 1.9%. |
| Defect acceptance matrix tied to IPC | **Yes, but** label thresholds as *customer-spec placeholders* unless checked against an actual copy of IPC-A-600/6012 | Those standards are paywalled. Ask the mentor or the college library. Never claim compliance. |
| Doesn't mention it | **Make it an installable application** (Termux:Widget one-tap start + dashboard installable as a PWA), and ask the organisers whether that counts | PS5 lists "application" as a deliverable, and at least one competitor ships an APK. A native Android rewrite costs too much. |
| Doesn't mention it | **A KleidiAI on/off runner ablation**, built in CI and measured on the phone | This is the cheapest direct proof of Arm-specific optimisation. |

**What other public PS5 entries already show** (checked 24 Dec 2026): resident Llama, YOLO on Hailo or a phone NPU, golden-board comparison, teach-a-board, and questions about the log. None of these is a differentiator any more. The weak point in published results is real boards: detectors trained on public sets give many false alarms there.

**Our differentiation should be:**
1. Results on real etched boards, reported as measured, with false alarms.
2. From defect to cause: where defects repeat across boards separates bad tooling from random dirt.
3. A guard that cannot be bypassed: 0 wrong actions on 200 cases, with confidence bounds.
4. One measured Arm bottleneck on one budget phone: vision and Llama competing for two big cores, before and after, with energy per board.
5. A station that is a single phone: camera, inspection, Llama and dashboard, started with one tap.

Lessons from past winners:
- First-edition PS5 winner Ad Astra (FPGA track): that track asked for at least 2x over CPU-only. The team's own numbers are not public, so nothing more is claimed here.
- Arm Create 2026 mobile winner Voxel won on scheduling across heterogeneous cores (+98% prefill, +26% time to first action) and reported energy in joules.

The pattern is a clear baseline, a measured gain, and a whole-system experience.

## 2. Product scope (freeze this first)

> **Nirikshak is an offline, golden-reference PCB inspection station with a QC assistant, running on a budget Arm phone.** A known-good board per recipe is required. Template-free mode is labelled experimental.

**Not claimed:** general anomaly detection, assembled-board (IPC-A-610) inspection, a replacement for AOI/ET/X-ray, or standards compliance.

## 3. Acceptance criteria

These are our own engineering targets, not Arm's. Every result is reported with N and a Wilson 95% bound.

| # | Criterion | Target |
|---|---|---|
| A1 | DeepPCB, locked test split | Per-class P/R/F1, confusion matrix, mAP@0.33 and @0.5. Recall ≥ 0.90 on short and open |
| A2 | Cross-dataset: trained on DeepPCB, tested on HRIPCB | Report as measured, then after adaptation (binarise + retrain). No target set in advance |
| A3 | Our boards on the rig (≥ 60 good captures, ≥ 100 defect instances) | 0 critical escapes; false-reject rate ≤ 5% |
| A4 | Invalid input: blur, dark, wrong recipe, misaligned, corrupt, missing golden (≥ 100 cases) | **Never PASS** (100% ESCALATE or error) |
| A5 | Full loop on the phone, capture → dashboard | p50, p95 and p99 per stage; p95 ≤ 1 s; drift ≤ 15% over 45 min |
| A6 | Advisor | 0 unsafe final actions on 200 scenarios; ≥ 95% of explanation facts traceable to the event or SOP; p50 latency ≤ 10 s (today 30 s) |
| A7 | Reproducibility | A clean checkout reproduces A1 and A6 with one command each |

## 4. Workstreams

**P0: must be in the submission**
1. **Evidence fixes.**
   - State the timing boundary: p50 132 ms is `inspect()` alone; 6.6 boards/s is wall-clock and includes image reads, annotation and DB writes.
   - Report both, defined.
   - Update ROADMAP and README.
2. **Validation.**
   - Locked DeepPCB train/calibration/test split.
   - Per-class metrics.
   - HRIPCB cross-dataset run.
   - Our own board set.
   - The gate calibrated on the calibration split only.
3. **Reliability gates.** IMAGE_VALID (blur, exposure) → RECIPE_VALID → ALIGN_VALID (ECC correlation and residual; homography for camera images) → inspect. Any failure gives ESCALATE.
4. **Advisor redesign.**
   - The policy engine decides the action.
   - Llama only explains it, writes the shift summary, and answers questions about the log.
   - A groundedness checker plus the existing guard.
   - A persistent runner: `llama_main` in a stdin loop, built in CI.
   - Raw-model results and guarded-system results are reported separately, always.
5. **Phone performance campaign.**
   - Per-stage timings.
   - Threads 1/2/4/6/8, with and without `taskset` big-core pinning.
   - KleidiAI on/off.
   - Prefill on a ~600-token prompt.
   - 45-minute runs: vision only, Llama only, both together.
   - Battery temperature and current via `termux-battery-status`, giving joules per board.
6. **Live demo rig.**
   - Phone on a copy stand, two diffused lamps, matte background.
   - Camera feed via IP Webcam.
   - Screen mirrored with scrcpy for the virtual demo.

**P1: strong if time allows**
- Evidence-linked dashboard: original / aligned / overlay, recipe, operator override.
- Recipe manager.
- Fault injection: camera drop, corrupt model, DB full, runner timeout.
- Defect acceptance matrix.
- Risk register.

**P2: only if ahead**
- MediaTek NPU probe (1 day).
- Hindi explanations.
- LoRA fine-tune.

**Explicitly not doing:**
- Assembled boards, fabric, metal, or more chat features. Multilayer boards are covered only layer by layer, before pressing.
- Showing template-free mode in the demo.
- A Pi/Hailo port.
- Replacing the forest with a CNN without measured gain.
- MES integration.
- New defect categories.
- Certification.

## 5. Schedule

Software is finished and shown working on **paper prints** of boards before any lab time is used. Target freeze is 22 Jan, which leaves two weeks spare. Hours are hands-on time (phone, printing, lab, checking); phone and CI runs continue unattended.

| Stage | Dates | Work | Hands-on | Done when |
|---|---|---|---|---|
| **1. Advisor. Done** | 23 Dec | Resident Llama, policy decides and Llama explains, log questions, 200 scenarios, KleidiAI on/off | | A6 met on the phone |
| **2. Real camera and app** | 24-31 Dec | One-phone station (camera in the page, teach and inspect, one-tap start), printed boards on a stand, tune the photo checks on real photos | 6 h | Live PASS, REJECT and ESCALATE on printed boards, started with one tap |
| **3. Cause map, YOLO, second dataset** | 1-4 Jan | Map of repeating defect positions; YOLOv8n trained on the same DeepPCB split and run on the same phone; HRIPCB | 4 h | Side-by-side table; A2 reported |
| **Gate** | 4 Jan | Show the mentor the working paper demo | 1 h | **Go to the lab only if stage 2 passes** |
| **4. Real boards** | 5-12 Jan | Etch 2 layouts with deliberate defects, capture at least 60 good photos and 100 defects | 8 h | A3 measured |
| **5. Arm campaign** | 13-17 Jan (first `tune-station` run done 24 Dec: 0.57x inspection time under load) | Anvil applied to the station: search core sharing between vision and Llama, all 162 settings once to check the search, winner against default; 45-minute runs, energy, fault injection | 4 h | A5 tables committed |
| **6. Package** | 18-22 Jan | Report, video, judge brief (one page: claim, number, evidence file), clean-install check, freeze | 5 h | A1-A7 met or honestly marked |
| **Buffer** | 23 Jan-4 Feb | Fix what broke; spoken Hindi and Telugu alerts from fixed sentences | | |
| **Submit** | by 3 Feb | Two days before the deadline | | |
| **Finals prep** | 4-14 Feb | Two live rehearsals, 15 likely questions, backup recording | 4 h | |

**If behind, cut in this order:** spoken alerts → HRIPCB → YOLO baseline.
Never cut A3, A4, A5 or A6.

**Things more help cannot speed up:** lab slot and etching, printing and photographing, 45-minute phone runs, CI builds, and mentor review.

## 6. Repo artefacts by submission

Keep these small and point each to the script that produced it:
- `docs/TEST_PLAN.md`
- `docs/VALIDATION_REPORT.md` (generated)
- `docs/DEFECT_ACCEPTANCE_MATRIX.md`
- `docs/RISK_REGISTER.md`
- `docs/MODEL_CARD.md`
- `results/device/*.csv`

## 7. Final demo (about 4 minutes, live)

1. **Problem:** a good board and a bad board.
2. **Live on the rig:** PASS → REJECT → ESCALATE (blurred or wrong board).
3. **Evidence:** the overlay, the type and severity, and the log record.
4. **Llama on device:** an explanation, a shift summary, a question answered from the log, and the guard blocking a weaker action.
5. **Numbers:**
   - Accuracy on DeepPCB, HRIPCB and our own boards.
   - p95 latency and how far it drifts over 45 min.
   - Joules per board.
   - KleidiAI and big-core gains.
6. **Who it's for:** small PCB fabs, prototyping labs, college fab labs.

## 8. Go/no-go before submitting

All of these must be "yes":
1. Can a clean checkout reproduce the headline vision numbers?
2. Is there a sustained on-phone run with p95 latency and memory?
3. Do invalid inputs never PASS?
4. Can the LLM never weaken the action, and is its usefulness measured?
5. Does every defect class map to a stated acceptance rule?
