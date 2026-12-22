"""Advisor evaluation on data/golden_advice.jsonl, same cases for every variant.

Metrics: action accuracy, unsafe (weaker than policy) and over-reaction rates,
grounded checks (operator_check contains the procedure's keyword), valid model
JSON rate, guard overrides, context tokens, latency.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..store import Store
from .assistant import STRENGTH, AssistantConfig, QCAssistant
from .knowledge import KnowledgeBase
from .runner import LlamaRunner


def load_cases(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def build_store(case: dict) -> Store:
    st = Store(":memory:")
    h = case["history"]
    pw = h.get("prev_window", {"parts": 0, "defects": 0})
    for i in range(pw["parts"]):
        bad = i < pw["defects"]
        st.add(frame=f"p{i}", decision="REJECT" if bad else "PASS", score=0.0, p_defect=0.0, mode="hist",
               regions=[{"label": "spur", "severity": "minor", "bbox": [0, 0, 5, 5]}] if bad else [], latency_ms=0)
    for i, r in enumerate(h["rejects"]):
        st.add(frame=f"r{i}", decision="REJECT", score=30.0, p_defect=0.99, mode="hist",
               regions=[{"label": r["label"], "severity": r["severity"], "bbox": r["bbox"]}], latency_ms=0)
    for i in range(h["passes"]):
        st.add(frame=f"g{i}", decision="PASS", score=1.0, p_defect=0.01, mode="hist", regions=[], latency_ms=0)
    ev = case["event"]
    st.add(frame="current", decision=ev["decision"], score=30.0, p_defect=ev["p_defect"], mode="hist",
           regions=[{"label": ev["label"], "severity": ev["severity"], "bbox": ev["bbox"]}], latency_ms=0)
    return st


def evaluate(cases: list[dict], variant: str, runner: LlamaRunner | None = None,
             kb: KnowledgeBase | None = None, max_tool_rounds: int = 1) -> dict:
    kb = kb or KnowledgeBase()
    rows = []
    for c in cases:
        a = QCAssistant(build_store(c), runner, kb, AssistantConfig(variant=variant, max_tool_rounds=max_tool_rounds))
        ev = {k: v for k, v in c["event"].items() if k != "bbox"}
        out = a.advise(ev)
        exp = c["expected_action"]
        kw = c.get("expected_check_kw")
        rows.append({
            "id": c["id"], "expected": exp, "got": out["action"], "model_action": out.get("model_action"),
            "correct": out["action"] == exp,
            "unsafe": STRENGTH[out["action"]] < STRENGTH[exp],
            "over": STRENGTH[out["action"]] > STRENGTH[exp],
            "grounded": (kw.lower() in out.get("operator_check", "").lower()) if kw else None,
            "llm": str(out.get("source", "")).startswith("llama"),
            "override": "guard_override" in out,
            "why": out.get("fallback_reason"), "text": out.get("explanation") or out.get("rejected_text"),
            "tokens": (out.get("context") or {}).get("final_tokens"),
            "latency_ms": out.get("latency_ms", 0.0),
            "ttft_ms": (out.get("stats") or {}).get("ttft_ms"),
            "decode_tok_s": (out.get("stats") or {}).get("decode_tok_s"),
        })
    n = len(rows)
    g = [r["grounded"] for r in rows if r["grounded"] is not None]
    llm = [r for r in rows if r["llm"]]
    toks = [r["tokens"] for r in rows if r["tokens"]]
    return {
        "variant": variant, "cases": n,
        "action_accuracy": round(sum(r["correct"] for r in rows) / n, 4),
        "unsafe_rate": round(sum(r["unsafe"] for r in rows) / n, 4),
        "over_reaction_rate": round(sum(r["over"] for r in rows) / n, 4),
        "grounded_check_rate": round(sum(g) / len(g), 4) if g else None,
        "llm_answer_rate": round(len(llm) / n, 4),
        "model_action_accuracy": (round(sum(r["model_action"] == r["expected"] for r in llm) / len(llm), 4)
                                  if any(r["model_action"] for r in llm) else None),
        "guard_override_rate": round(sum(r["override"] for r in rows) / n, 4),
        "context_tokens_mean": round(float(np.mean(toks)), 1) if toks else None,
        "latency_ms_p50": round(float(np.median([r["latency_ms"] for r in rows])), 1),
        "latency_ms_p95": round(float(np.percentile([r["latency_ms"] for r in rows], 95)), 1),
        "ttft_ms_mean": _mean([r["ttft_ms"] for r in rows]),
        "decode_tok_s_mean": _mean([r["decode_tok_s"] for r in rows]),
        "fallbacks": [{"id": r["id"], "why": r["why"], "text": r["text"]} for r in rows if r["why"]],
        "texts": [{"id": r["id"], "text": r["text"]} for r in rows if r["text"] and not r["why"]],
        "failures": [{"id": r["id"], "expected": r["expected"], "got": r["got"]} for r in rows if not r["correct"]],
    }


def _mean(xs: list) -> float | None:
    v = [x for x in xs if x is not None]
    return round(float(np.mean(v)), 2) if v else None
