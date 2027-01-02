"""Anvil for the whole station: how should vision and Llama share this phone's cores?

Anvil (anvil/, my earlier project) picks per-layer number formats for one model. Here Llama already runs on fast kernels,
and the open question is a different one: both programs want the same few fast cores. The method is Anvil's: measure on
the device, spend a small budget, let a cheap model of past measurements choose the next try, and never accept a
setting that breaks a hard limit.

  settings   vision threads and cores, Llama threads and cores, and whether Llama is paused while a board is inspected
  goal       lowest mean inspection time while Llama is busy
  limits     every board gets the same decision as before, and advice takes no longer than --advice-limit seconds
  drift      phones slow down as they warm up, so the default setting is measured again every few tries and results are
             compared as ratios to it. A default that suddenly looks different is measured three times. If it is really
             much slower (a hot phone), the tries since the last good default are dropped and repeated after a rest
  finals     the three best are measured twice more in turn; of those within 3% the one closest to the default wins,
             and it is then confirmed by alternating it with the default
"""
from __future__ import annotations

import itertools
import json
import re
import statistics as st
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass

import numpy as np

SPACE = {
    "vision_threads": (1, 2, 4),
    "vision_cores": ("any", "big", "little"),
    "llm_threads": (1, 2, 4),
    "llm_cores": ("any", "big", "little"),
    "pause_llm": (False, True),
}


@dataclass(frozen=True)
class Setting:
    vision_threads: int = 4
    vision_cores: str = "any"
    llm_threads: int = 2
    llm_cores: str = "any"
    pause_llm: bool = False


@dataclass
class Sample:
    vision_ms: float          # mean per board while Llama is generating
    vision_p95: float
    advice_s: float           # mean per explanation while boards arrive
    same: bool                # every decision equal to the reference
    boards: int = 0
    advices: int = 0


def all_settings(space: dict = SPACE) -> list[Setting]:
    return [Setting(**dict(zip(space, v, strict=True))) for v in itertools.product(*space.values())]


def _row(s: Setting, space: dict) -> np.ndarray:
    """One-hot settings plus the pairs that can plausibly interact."""
    one = {k: [float(getattr(s, k) == v) for v in vals] for k, vals in space.items()}
    pairs = (("vision_threads", "vision_cores"), ("llm_threads", "llm_cores"), ("vision_cores", "llm_cores"), ("pause_llm", "llm_cores"))
    return np.array([1.0, *itertools.chain(*one.values()), *(0.5 * a * b for p, q in pairs for a in one[p] for b in one[q])])


def _predict(X: np.ndarray, y: np.ndarray, Q: np.ndarray, ridge: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Bayesian linear regression: mean and uncertainty for every candidate."""
    A = np.linalg.inv(X.T @ X / ridge + np.eye(X.shape[1]))
    m = y.mean()
    return m + Q @ (A @ (X.T @ (y - m)) / ridge), np.sqrt(np.einsum("ij,jk,ik->i", Q, A, Q))


def search(measure: Callable[[Setting], Sample], budget: int = 20, advice_limit: float = 4.0, start: Setting = Setting(),
           space: dict = SPACE, recheck: int = 6, log: Callable[[str], None] = lambda s: None,
           rest: Callable[[float], None] = time.sleep) -> dict:
    """Budgeted search. With budget >= the number of settings every setting is measured.

    Tries count only if the default setting is still about as fast after them as it was at best. If not, the phone is
    slowed down (heat, another app): wait for it to recover, throw those tries away and repeat them.
    """
    grid = all_settings(space)
    X = np.stack([_row(s, space) for s in grid])
    base = measure(start)
    drift, rows, seen, spoiled = [base], [], set(), 0

    def slow(m: Sample) -> bool:
        return m.vision_ms > 1.6 * min(d.vision_ms for d in drift)

    def default_again() -> Sample:
        m = measure(start)
        if abs(np.log(m.vision_ms / st.median(d.vision_ms for d in drift))) > np.log(1.25):
            m = sorted([m, measure(start), measure(start)], key=lambda x: x.vision_ms)[1]
        return m

    def entry(s: Setting, m: Sample) -> dict:
        ratio, ok = m.vision_ms / drift[-1].vision_ms, m.same and m.advice_s <= advice_limit
        log(f"{len(rows) + len(new) + 1:3d}  {m.vision_ms:6.1f} ms ({ratio:4.2f}x)  advice {m.advice_s:4.1f} s  "
            f"{'ok ' if ok else 'NO '} {describe(s)}")
        return {"setting": asdict(s), **asdict(m), "ratio": ratio, "feasible": ok}

    new: list[dict] = []
    new.append(entry(start, base))
    seen.add(start)
    n = min(budget, len(grid))
    while True:
        if len(new) >= recheck or len(rows) + len(new) >= n:
            d = default_again()
            if slow(d):
                spoiled += 1
                log(f"the phone has slowed down (default {d.vision_ms:.0f} ms): last {len(new)} tries dropped, letting it rest")
                seen -= {Setting(**r["setting"]) for r in new}
                new = []
                for _ in range(10):
                    rest(60)
                    d = measure(start)
                    if not slow(d):
                        break
                if slow(d) or spoiled > 5:
                    log("it does not recover: stopping with what was measured before")
                    break
            drift.append(d)
            rows, new = rows + new, []
            if len(rows) >= n:
                break
        known = rows + new
        if known:
            P = np.stack([_row(Setting(**r["setting"]), space) for r in known])
            v, dv = _predict(P, np.log([r["ratio"] for r in known]), X)
            a, _ = _predict(P, np.log([max(1e-3, r["advice_s"]) for r in known]), X)
            # optimistic about unknown speed, and a growing penalty where advice is expected to be too slow
            cost = v - 0.5 * dv + 2.0 * np.maximum(0.0, a - np.log(advice_limit))
        else:
            cost = np.zeros(len(grid))
        k = min((i for i, s in enumerate(grid) if s not in seen), key=lambda i: cost[i])
        new.append(entry(grid[k], measure(grid[k])))
        seen.add(grid[k])
    top = sorted((r for r in rows if r["feasible"]), key=lambda r: r["ratio"])[:3]
    again: list[list[Sample]] = [[] for _ in top]
    if len(top) > 1 and not slow(d):
        log("measuring the best three twice more...")
        for order in (1, -1):
            for i in range(len(top))[::order]:
                m = measure(Setting(**top[i]["setting"]))
                again[i].append(m)
                log(f"     {m.vision_ms:6.1f} ms  advice {m.advice_s:4.1f} s  {'same' if m.same else 'OTHER'} decisions  "
                    f"{describe(Setting(**top[i]['setting']))}")
    for r, m in zip(top, again, strict=True):
        r["finals_ms"] = [x.vision_ms for x in m]
        r["feasible"] = all(x.same for x in m) and (not m or st.mean(x.advice_s for x in m) <= advice_limit)
    good = [r for r in top if r["feasible"]]
    # ms of the finals alone: they ran back to back, so no ratio to an older default is needed
    ms = [st.mean(r["finals_ms"]) if r["finals_ms"] else r["vision_ms"] for r in good]
    near = [r for r, v in zip(good, ms, strict=True) if v <= 1.03 * min(ms)]
    best = min(near, key=lambda r: sum(r["setting"][k] != v for k, v in asdict(start).items())) if near else None
    return {"best": best and best["setting"], "default": asdict(start), "evaluations": len(rows), "settings": len(grid), "spoiled": spoiled,
            "drift": [round(b.vision_ms / base.vision_ms, 3) for b in drift], "advice_limit_s": advice_limit, "rows": rows}


def confirm(measure: Callable[[Setting], Sample], best: Setting, start: Setting = Setting(), pairs: int = 5) -> dict:
    """Default and winner in turn, order swapped every time, so heat hits both alike."""
    got: dict[str, list[Sample]] = {"default": [], "best": []}
    for i in range(pairs):
        for name in (("default", "best") if i % 2 == 0 else ("best", "default")):
            got[name].append(measure(best if name == "best" else start))
    ratio = [b.vision_ms / d.vision_ms for b, d in zip(got["best"], got["default"], strict=True)]
    out = {n: {k: round(st.median(getattr(s, k) for s in v), 2) for k in ("vision_ms", "vision_p95", "advice_s")} for n, v in got.items()}
    return {**out, "ratio_median": round(st.median(ratio), 3), "ratio_range": [round(min(ratio), 3), round(max(ratio), 3)],
            "pairs": pairs, "same_decisions": all(s.same for v in got.values() for s in v)}


def describe(s: Setting) -> str:
    return (f"vision {s.vision_threads} thread(s) on {s.vision_cores}, Llama {s.llm_threads} on {s.llm_cores}"
            f"{', Llama paused during inspection' if s.pause_llm else ''}")


def to_toml(s: Setting) -> str:
    return (f"[runtime]\nvision_threads = {s.vision_threads}\nvision_cores = \"{s.vision_cores}\"\n"
            f"pause_llm = {str(s.pause_llm).lower()}\n\n[runner]\nthreads = {s.llm_threads}\ncores = \"{s.llm_cores}\"")


class StationProbe:
    """Measures one setting: a board every `period` seconds while Llama writes explanations without a break."""

    def __init__(self, cfg, pairs: list[tuple], boards: int = 24, period: float = 0.5):
        self.cfg, self.pairs, self.boards, self.period = cfg, pairs, boards, period
        self.ref: list[str] | None = None

    def __call__(self, s: Setting) -> Sample:
        g = self.windows(s)
        try:
            return next(g)
        finally:
            g.close()

    def windows(self, s: Setting) -> Iterator[Sample]:
        """One Sample per `boards` boards, without stopping in between, for as long as the caller asks."""
        from dataclasses import replace

        from .agent.assistant import explain_messages, operator_note
        from .agent.runner import LlamaRunner, render_chat
        from .pipeline import Inspector, RuntimeConfig
        cfg = replace(self.cfg, db=":memory:", runtime=RuntimeConfig(s.vision_threads, s.vision_cores, s.pause_llm),
                      runner=replace(self.cfg.runner, threads=s.llm_threads, cores=s.llm_cores))
        runner = LlamaRunner(cfg.runner)
        prompts = [render_chat(explain_messages(operator_note(a, {"decision": "REJECT", "label": lab, "severity": sev}, {}, {}, "etchant")))
                   for a, lab, sev in (("SCRAP", "open", "critical"), ("REWORK", "copper", "major"), ("SCRAP", "short", "critical"))]
        stop, spans, failed = threading.Event(), [], []
        runner.generate(prompts[0])                       # load the model and its fixed prompt first

        def talk() -> None:
            for p in itertools.cycle(prompts):
                if stop.is_set():
                    return
                t = time.perf_counter()
                try:
                    runner.generate(p)
                except Exception as e:  # reported below: a silent failure would look like a very fast phone
                    failed.append(e)
                    return
                spans.append(time.perf_counter() - t)

        insp = Inspector(cfg, advise=False)
        insp.llm = runner
        for test, gold in self.pairs[:2]:                 # warm up
            insp.template = gold
            insp.inspect(test)
        th = threading.Thread(target=talk, daemon=True)
        th.start()
        try:
            while True:
                ms, got = [], []
                for i in range(self.boards):
                    t = time.perf_counter()
                    test, insp.template = self.pairs[i % len(self.pairs)]
                    r = insp.inspect(test)
                    ms.append((time.perf_counter() - t) * 1e3)
                    got.append(r.decision)
                    time.sleep(max(0.0, self.period - (time.perf_counter() - t)))
                while not spans and not failed and th.is_alive():      # at least one whole explanation per window
                    time.sleep(0.05)
                if failed:
                    raise RuntimeError(f"Llama stopped during the measurement: {failed[0]!r}")
                done, self.ref = spans[:], self.ref or got
                del spans[:len(done)]
                yield Sample(st.mean(ms), sorted(ms)[int(0.95 * (len(ms) - 1))], st.mean(done), got == self.ref, len(ms), len(done))
        finally:
            stop.set()
            th.join(self.cfg.runner.timeout_s)
            runner.close()


def battery() -> dict:
    """Phone: battery temperature (C), level (%) and current (mA), from the Termux:API app. Raspberry Pi: chip temperature (C)
    and the firmware's throttling flags (0x0: power and heat have been fine since it started)."""
    try:
        out = subprocess.run(["termux-battery-status"], capture_output=True, text=True, timeout=8).stdout
        d = json.loads(out)
        ma = d.get("current")
        return {"temp_c": d.get("temperature"), "level": d.get("percentage"), "plugged": d.get("plugged"),
                "current_ma": round(ma / 1000) if isinstance(ma, int) and abs(ma) > 20_000 else ma}
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    try:
        out = [subprocess.run(["vcgencmd", c], capture_output=True, text=True, timeout=8).stdout.strip()
               for c in ("measure_temp", "get_throttled")]
        return {"temp_c": float(re.search(r"temp=([\d.]+)", out[0])[1]), "throttled": out[1].split("=")[-1]}
    except (OSError, TypeError, ValueError, subprocess.SubprocessError):
        return {}
