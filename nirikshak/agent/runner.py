"""ExecuTorch Llama runner (llama_main) + Llama 3.x chat template."""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RunnerConfig:
    mode: str = "off"                 # off | local | adb
    binary: str = "./llama_main"
    model: str = "llama3_2_1b.pte"
    tokenizer: str = "tokenizer.model"
    workdir: str = "/data/local/tmp/nirikshak"   # adb mode: device dir holding binary, .pte, tokenizer
    seq_len: int = 1024               # must be <= the .pte's exported max_seq_length
    max_new_tokens: int = 160
    threads: int = 2
    timeout_s: float = 90.0


def render_chat(messages: list[dict]) -> str:
    """Llama 3.x instruct template. Roles: system, user, assistant, ipython (tool results).
    BOS comes from the .pte metadata, so it is not written here. Ends with an open assistant header."""
    out = [f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>" for m in messages]
    return "".join(out) + "<|start_header_id|>assistant<|end_header_id|>\n\n"


def parse_observer(text: str) -> dict:
    """llama_main prints `PyTorchObserver {json}` with timing; derive TTFT and token rates."""
    m = re.search(r"PyTorchObserver\s*(\{.*?\})", text)
    if not m:
        return {}
    s = json.loads(m.group(1))
    out = {"prompt_tokens": s.get("prompt_tokens"), "generated_tokens": s.get("generated_tokens")}
    try:
        out["ttft_ms"] = s["first_token_ms"] - s["inference_start_ms"]
        dec = s["inference_end_ms"] - s["prompt_eval_end_ms"]
        out["decode_tok_s"] = 1000.0 * max(0, s["generated_tokens"] - 1) / dec if dec > 0 else None
        out["prefill_tok_s"] = 1000.0 * s["prompt_tokens"] / max(1e-6, s["prompt_eval_end_ms"] - s["inference_start_ms"])
        if "model_load_end_ms" in s and "model_load_start_ms" in s:
            out["load_ms"] = s["model_load_end_ms"] - s["model_load_start_ms"]
    except (KeyError, TypeError):
        pass
    return out


def generated_text(raw: str) -> str:
    """The runner echoes the prompt; keep what follows the final assistant header, minus stats lines."""
    tail = raw.split("assistant<|end_header_id|>")[-1]
    tail = tail.split("PyTorchObserver")[0]
    return tail.split("<|eot_id|>")[0].strip()


class LlamaRunner:
    def __init__(self, cfg: RunnerConfig):
        self.cfg = cfg

    @property
    def enabled(self) -> bool:
        return self.cfg.mode in ("local", "adb")

    def generate(self, prompt: str) -> tuple[str, dict]:
        """Returns (generated text, stats)."""
        c = self.cfg
        args = (f"--model_path={c.model} --tokenizer_path={c.tokenizer} --seq_len={c.seq_len} "
                f"--temperature=0 --cpu_threads={c.threads}")
        if c.mode == "local":
            res = subprocess.run([c.binary, *shlex.split(args), f"--prompt={prompt}"],
                                 capture_output=True, text=True, timeout=c.timeout_s)
        elif c.mode == "adb":  # the prompt travels as a file so shell quoting cannot corrupt it
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
                f.write(prompt)
            try:
                subprocess.run(["adb", "push", f.name, f"{c.workdir}/prompt.txt"], check=True,
                               capture_output=True, timeout=c.timeout_s)
            finally:
                Path(f.name).unlink(missing_ok=True)
            sh = f'cd {c.workdir} && {c.binary} {args} --prompt="$(cat prompt.txt)"'
            res = subprocess.run(["adb", "shell", sh], capture_output=True, text=True, timeout=c.timeout_s)
        else:
            raise RuntimeError("runner disabled")
        raw = res.stdout + "\n" + res.stderr
        if res.returncode != 0 and "PyTorchObserver" not in raw:
            raise subprocess.SubprocessError(f"llama_main exited {res.returncode}: {raw[-300:]}")
        return generated_text(raw), parse_observer(raw)
