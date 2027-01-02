"""ExecuTorch Llama runners + Llama 3.x chat template.

server : native/llm_server.cpp, a resident process. The model is loaded once and the fixed system prompt stays in the
         KV cache, so each call only computes its own part.
local / adb : ExecuTorch's llama_main, one process (and one model load) per call.
"""
from __future__ import annotations

import json
import re
import select
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from ..cores import pin


@dataclass
class RunnerConfig:
    mode: str = "off"                 # off | server | local | adb
    binary: str = "./llama_main"
    model: str = "llama3_2_1b.pte"
    tokenizer: str = "tokenizer.model"
    workdir: str = "/data/local/tmp/nirikshak"   # adb mode: device dir holding binary, .pte, tokenizer
    seq_len: int = 1024               # must be <= the .pte's exported max_seq_length
    max_new_tokens: int = 160
    threads: int = 2
    cores: str = "any"                # any | big | little, server mode only
    timeout_s: float = 90.0


def render_chat(messages: list[dict]) -> str:
    """Llama 3.x instruct template. Roles: system, user, assistant, ipython (tool results).
    The runners add BOS (num_bos=1), so it is not written here. Ends with an open assistant header."""
    return "".join(_turn(m) for m in messages) + "<|start_header_id|>assistant<|end_header_id|>\n\n"


def _turn(m: dict) -> str:
    return f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>"


def split_prefix(prompt: str) -> tuple[str, str]:
    """(fixed part, the last user turn onwards). The cut is at a special token, so tokenising the parts separately changes
    nothing. The fixed part is the system message and any worked examples."""
    cut = prompt.rfind("<|start_header_id|>user<|end_header_id|>")
    return (prompt[:cut], prompt[cut:]) if cut > 0 else ("", prompt)


def parse_observer(text: str) -> dict:
    """llama_main prints `PyTorchObserver {json}` with timing; derive TTFT and token rates."""
    m = re.search(r"PyTorchObserver\s*(\{.*?\})", text)
    if not m:
        return {}
    return observer_stats(json.loads(m.group(1)))


def observer_stats(s: dict) -> dict:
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
    return {**out, **{k: s[k] for k in ("prefix_cached", "prefix_tokens") if k in s}}


def generated_text(raw: str) -> str:
    """The runner echoes the prompt; keep what follows the final assistant header, minus stats lines."""
    tail = raw.split("assistant<|end_header_id|>")[-1]
    tail = tail.split("PyTorchObserver")[0]
    return tail.split("<|eot_id|>")[0].strip()


class LlamaServer:
    """Client for native/llm_server.cpp. Starts on first use, restarts after a crash or a timeout."""

    def __init__(self, cfg: RunnerConfig):
        self.cfg, self.p, self._buf, self._lock = cfg, None, b"", threading.Lock()
        self._log, self._told = None, False

    def _read(self, n: int | None, deadline: float) -> bytes:
        """`n` bytes, or one line without its newline when n is None."""
        while (b"\n" not in self._buf) if n is None else (len(self._buf) < n):
            if not select.select([self.p.stdout], [], [], max(0.0, deadline - time.monotonic()))[0]:
                raise subprocess.TimeoutExpired("llm_server", self.cfg.timeout_s)
            chunk = self.p.stdout.read1(65536)
            if not chunk:
                raise subprocess.SubprocessError(f"llm_server stopped: {self._last_words()}")
            self._buf += chunk
        cut = self._buf.index(b"\n") if n is None else n
        out, self._buf = self._buf[:cut], self._buf[cut + (n is None):]
        return out

    def _last_words(self) -> str:
        """The last thing the process wrote to its error output, such as a missing library."""
        size = self._log.seek(0, 2)
        self._log.seek(max(0, size - 400))
        lines = self._log.read().decode(errors="replace").strip().splitlines()
        return lines[-1] if lines else "no message"

    def _start(self, deadline: float) -> None:
        c = self.cfg
        self._buf = b""
        if self._log:
            self._log.close()
        self._log = tempfile.TemporaryFile()
        self.p = subprocess.Popen([c.binary, f"--model_path={c.model}", f"--tokenizer_path={c.tokenizer}",
                                   f"--cpu_threads={c.threads}"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log)
        line = self._read(None, deadline)
        if line != b"READY":
            raise subprocess.SubprocessError(f"llm_server: {line.decode(errors='replace')[:200]}")
        pin(c.cores, self.p.pid)      # also for "any": the process starts on whatever cores this one is pinned to

    def pause(self, on: bool) -> None:
        """Freeze or continue the process, so a board being inspected gets the cores to itself."""
        p = self.p
        if p is not None and p.poll() is None:
            try:
                p.send_signal(signal.SIGSTOP if on else signal.SIGCONT)
            except OSError:
                pass

    def generate(self, prompt: str) -> tuple[str, dict]:
        prefix, suffix = (x.encode() for x in split_prefix(prompt))
        with self._lock:
            deadline = time.monotonic() + self.cfg.timeout_s
            try:
                if self.p is None or self.p.poll() is not None:
                    self._start(deadline)
                self.p.stdin.write(b"GEN %d %d %d\n" % (self.cfg.max_new_tokens, len(prefix), len(suffix)) + prefix + suffix)
                self.p.stdin.flush()
                head = self._read(None, deadline).decode(errors="replace")
                if not head.startswith("OK "):
                    raise subprocess.SubprocessError(f"llm_server: {head[:200]}")
                _, n, stats = head.split(" ", 2)
                text = self._read(int(n), deadline).decode(errors="replace")
            except (OSError, ValueError, subprocess.SubprocessError) as e:
                if not self._told:      # once: boards are still judged, but the operator should know who writes the text
                    self._told = True
                    print(f"Llama is not answering, built-in wording is used instead: {e}", file=sys.stderr)
                self.close()  # a late reply must never be read as the answer to the next prompt
                raise
        return text.split("<|eot_id|>")[0].strip(), observer_stats(json.loads(stats))

    def close(self) -> None:
        if self.p is not None:
            self.p.kill()
            self.p.wait()
            for f in (self.p.stdin, self.p.stdout):
                try:
                    f.close()
                except OSError:
                    pass
            self.p = None


class LlamaRunner:
    def __init__(self, cfg: RunnerConfig):
        self.cfg = cfg
        self.server = LlamaServer(cfg) if cfg.mode == "server" else None

    def close(self) -> None:
        if self.server:
            self.server.close()

    def pause(self, on: bool) -> None:
        if self.server:
            self.server.pause(on)

    @property
    def enabled(self) -> bool:
        return self.cfg.mode in ("server", "local", "adb")

    def generate(self, prompt: str) -> tuple[str, dict]:
        """Returns (generated text, stats)."""
        c = self.cfg
        if self.server:
            return self.server.generate(prompt)
        args = (f"--model_path={c.model} --tokenizer_path={c.tokenizer} --seq_len={c.seq_len} "
                f"--temperature=0 --cpu_threads={c.threads} --num_bos=1")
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
