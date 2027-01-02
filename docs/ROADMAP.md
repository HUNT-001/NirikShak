# Roadmap

Phase 1 is submitted and shortlisted. Phase 2 (PoC) is due **5 Feb 2027**, finals **15-16 Feb 2027**. The full plan with targets and schedule is [PHASE2_PLAN.md](PHASE2_PLAN.md). This page tracks status only.

| Target | Status (24 Dec 2026) | Evidence |
|---|---|---|
| A1 DeepPCB per type, recall >= 0.90 on open and short | **met**: open 0.950, short 0.929; the lower 95% bound is 0.930 and 0.902 | [VALIDATION.md](VALIDATION.md) section 2 |
| A2 Other boards | unseen DeepPCB groups done (0.960 F1); HRIPCB done on 8 boards: 513 of 513 rejected, 99.4% of defects found | VALIDATION.md section 1, BENCHMARKS.md |
| A3 Own boards on the rig | camera path, teaching and the one-phone station work on real photos of printed boards ([CAMERA.md](CAMERA.md), development set); fresh photos next, then etched boards | |
| A4 Unusable photos never PASS | **met in software** (0 of 500 in each of 11 conditions); to repeat with real photos | VALIDATION.md section 5 |
| A5 Sustained phone run, p50/p95/p99, heat, energy | not started | |
| A6 Advisor: 200 scenarios, 0 unsafe, p50 <= 10 s | **met on the phone**: 200 scenarios, 0 wrong actions, 198 explanations accepted, 2.3 s p50 and 3.3 s p95 | [BENCHMARKS.md](BENCHMARKS.md) section 2 |
| A7 One-command reproduction | vision done (`make validate`), advisor pending | |

## Known weak points

- Boards tilted about 3 degrees cause false rejects on good boards (65 of 500, simulated). The rig should hold tilt under 1 degree.
- Good-board numbers use golden images disturbed in software, not photos of real good boards.
- Severity limits are placeholders until checked against a customer specification or IPC-A-600.
- Template-free mode is experimental and weak on non-periodic boards.
