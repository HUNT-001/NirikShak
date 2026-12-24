#!/usr/bin/env python3
"""Why was KleidiAI slower on the phone? Four variants on one Arm machine that has i8mm.

  python scripts/bench_kernels.py --on DIR --off DIR --pte llama.pte --tokenizer tokenizer.model --out results

KleidiAI on/off (two builds) x i8mm visible/hidden (NIRIKSHAK_HIDE_I8MM=1, a one-line patch to XNNPACK's CPU check, see
.github/workflows/arm-bench.yml). With i8mm hidden the machine must choose the kernels the phone chose. The order rotates
every round so that a busy neighbour on the server hits all variants alike. Ratios are taken within a round.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics as st
import subprocess
from pathlib import Path

VARIANTS = {"kleidi, i8mm": ("on", False), "plain, i8mm": ("off", False),
            "kleidi, i8mm hidden": ("on", True), "plain, i8mm hidden": ("off", True)}


def run(binary: Path, a: argparse.Namespace, prompt: str, hide: bool, new: int) -> dict:
    env = {**os.environ, **({"NIRIKSHAK_HIDE_I8MM": "1"} if hide else {})}
    r = subprocess.run([str(binary), f"--model_path={a.pte}", f"--tokenizer_path={a.tokenizer}", "--temperature=0", "--num_bos=1",
                        "--ignore_eos=true", f"--max_new_tokens={new}", f"--cpu_threads={a.threads}", f"--prompt={prompt}"],
                       capture_output=True, text=True, errors="replace", env=env)
    m = re.search(r"PyTorchObserver\s*(\{.*?\})", r.stdout + r.stderr)
    if not m:
        raise SystemExit(f"{binary}: no timing (exit {r.returncode})\n{r.stderr[-800:]}")
    s = json.loads(m[1])
    return {"prompt_tokens": s["prompt_tokens"],
            "prefill_tok_s": round(1e3 * s["prompt_tokens"] / (s["prompt_eval_end_ms"] - s["inference_start_ms"]), 2),
            "decode_tok_s": round(1e3 * s["generated_tokens"] / (s["inference_end_ms"] - s["prompt_eval_end_ms"]), 2)}


def table(rows: list[dict]) -> str:
    by = {(r["round"], r["variant"]): r for r in rows}
    rounds = sorted({r["round"] for r in rows})
    out = ["| Variant | Prefill, median tok/s | Decode, median tok/s |", "|---|---|---|"]
    for v in VARIANTS:
        pre, dec = (st.median(by[i, v][k] for i in rounds) for k in ("prefill_tok_s", "decode_tok_s"))
        out.append(f"| {v} | {pre:.1f} | {dec:.1f} |")
    out += ["", f"KleidiAI / plain within a round, median (range), {len(rounds)} rounds:", "", "| | Prefill | Decode |", "|---|---|---|"]
    for tag in ("i8mm", "i8mm hidden"):
        cells = []
        for k in ("prefill_tok_s", "decode_tok_s"):
            q = [by[i, f"kleidi, {tag}"][k] / by[i, f"plain, {tag}"][k] for i in rounds]
            cells.append(f"{st.median(q):.2f} ({min(q):.2f}-{max(q):.2f})")
        out.append(f"| {tag} | {cells[0]} | {cells[1]} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--on", type=Path, required=True, help="folder with llama_main built with KleidiAI")
    ap.add_argument("--off", type=Path, required=True, help="folder with llama_main built without KleidiAI")
    ap.add_argument("--pte", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2, help="2, as on the phone")
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    kb = Path(__file__).resolve().parents[1] / "nirikshak/agent/kb/pcb_defects.md"
    prompt = kb.read_text(encoding="utf-8")[:2400] + "\n\nSummarise the text above for a new operator:\n"  # as in bench_kleidi.py
    names, rows = list(VARIANTS), []
    for v in names:                                  # one unmeasured run each: reads the model into the page cache
        run((a.on if VARIANTS[v][0] == "on" else a.off) / "llama_main", a, prompt, VARIANTS[v][1], 4)
    for i in range(a.rounds):
        k = i % len(names)
        for v in names[k:] + names[:k]:
            build, hide = VARIANTS[v]
            rows.append({"round": i, "variant": v, **run((a.on if build == "on" else a.off) / "llama_main", a, prompt, hide, 64)})
            print(rows[-1], flush=True)
    with (a.out / "kernels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    md = table(rows)
    (a.out / "kernels.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
