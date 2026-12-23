#!/usr/bin/env python3
"""KleidiAI on/off on the phone: same ExecuTorch, model, prompt and threads; only the Arm kernels differ.

  python scripts/bench_kleidi.py ~/llama/on ~/llama/off --model-dir ~/llama --runs 5

Runs alternate (on, off, off, on, ...) so heat and background load hit both builds alike. Prints medians and the
per-pair ratio; raw rows go to --csv.
"""
import argparse
import json
import re
import statistics as st
import subprocess
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("on", type=Path, help="folder with llama_main built with KleidiAI")
ap.add_argument("off", type=Path, help="folder with llama_main built without KleidiAI")
ap.add_argument("--model-dir", type=Path, default=Path.home() / "llama", help="folder with the .pte and tokenizer.model")
ap.add_argument("--runs", type=int, default=5)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--rest", type=float, default=15, help="seconds between runs")
ap.add_argument("--csv", type=Path, default=Path.home() / "kleidi.csv")
a = ap.parse_args()

kb = Path(__file__).resolve().parents[1] / "nirikshak/agent/kb/pcb_defects.md"
prompt = kb.read_text(encoding="utf-8")[:2400] + "\n\nSummarise the text above for a new operator:\n"
rows = []
for i in range(a.runs):
    for name in (("on", "off") if i % 2 == 0 else ("off", "on")):
        cmd = [str((a.on if name == "on" else a.off) / "llama_main"), f"--model_path={a.model_dir / 'llama3_2_1b.pte'}",
               f"--tokenizer_path={a.model_dir / 'tokenizer.model'}", "--temperature=0", "--num_bos=1", "--ignore_eos=true",
               "--max_new_tokens=64", f"--cpu_threads={a.threads}", f"--prompt={prompt}"]
        out = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        m = re.search(r"PyTorchObserver\s*(\{.*?\})", out.stdout + out.stderr)
        if not m:
            raise SystemExit(f"{name}: no timing from llama_main (exit {out.returncode})\n{out.stderr[-500:]}")
        s = json.loads(m.group(1))
        pre = 1e3 * s["prompt_tokens"] / (s["prompt_eval_end_ms"] - s["inference_start_ms"])
        dec = 1e3 * s["generated_tokens"] / (s["inference_end_ms"] - s["prompt_eval_end_ms"])
        rows.append((i, name, s["prompt_tokens"], round(pre, 2), round(dec, 2)))
        print(f"run {i + 1} KleidiAI {name:3s}: prompt {s['prompt_tokens']} tokens, prefill {pre:6.1f} tok/s, decode {dec:5.1f} tok/s",
              flush=True)
        time.sleep(a.rest)
a.csv.write_text("run,kleidi,prompt_tokens,prefill_tok_s,decode_tok_s\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
for k, what in ((3, "prefill"), (4, "decode")):
    on, off = ([r[k] for r in rows if r[1] == n] for n in ("on", "off"))
    ratio = [x / y for x, y in zip(on, off, strict=True)]
    print(f"{what}: on {st.median(on):.1f}, off {st.median(off):.1f} tok/s, on/off median {st.median(ratio):.2f} "
          f"(range {min(ratio):.2f}-{max(ratio):.2f})")
