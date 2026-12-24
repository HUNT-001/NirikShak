"""QC assistant: Llama 3.2 (ExecuTorch) with packed context, tools and a safety guard.

Per REJECT / ESCALATE event:
  1. prefetch facts in code (line trend, similar recent defects, matching SOP and
     policy sections): a 1B model should not have to spend tool rounds on these
  2. pack them into the context window by priority (context.py)
  3. Llama answers in JSON, or asks for up to `max_tool_rounds` extra tool calls
  4. validate the JSON; repair from the SOP if fields are missing
  5. guard: enforce the plant policy floor (critical is never CONTINUE, repeats
     stop the line) and ceiling (no STOP_LINE without evidence). Overrides are
     recorded, never silent.
Any failure falls back to the deterministic policy engine, labelled as such.

`llm_explain` (the default) uses the model differently: the policy engine decides the action, urgency and checks, and
Llama only rewords the policy's reason for the operator (asked for its own reasons, a 1B model invents them). The text is
shown only if it passes `explanation_problem`: no other action, no number and no idea that is not in the note. Otherwise the
operator sees the note itself.

Variants (for evaluation against baselines): rules | policy | llm_bare | llm_context | llm_agent | llm_explain.
"""
from __future__ import annotations

import json
import queue
import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from ..store import Store
from .context import ContextBuilder, Section
from .knowledge import KnowledgeBase, TokenCounter
from .runner import LlamaRunner, render_chat
from .tools import Toolbox, parse_tool_calls

ACTIONS = ("STOP_LINE", "SCRAP", "REWORK", "RECHECK", "CONTINUE")
STRENGTH = {a: i for i, a in enumerate(reversed(ACTIONS))}  # CONTINUE=0 .. STOP_LINE=4
URGENCY = ("low", "medium", "high")

SYSTEM = (
    "You are the quality-control assistant on a factory inspection line. You receive one inspection event, "
    "line facts and plant procedures. Decide the disposition and tell the operator what to check.\n"
    "Reply with ONE JSON object and nothing else:\n"
    '{"action": "STOP_LINE|SCRAP|REWORK|RECHECK|CONTINUE", "root_cause": "<=20 words", '
    '"operator_check": "<=20 words, concrete", "urgency": "low|medium|high"}\n'
    "Follow the procedures. STOP_LINE only when a critical defect repeats (same type 3+ times recently, or the same "
    "location twice). Critical single parts: SCRAP. ESCALATE events: RECHECK. Use the procedures' check list for "
    "operator_check."
)
EXPLAIN = (
    "You tell a factory operator what to do, in two short plain sentences. First sentence: the action and its reason. "
    "Second sentence: what to check first. Use only what the note says."
)
# Worked examples, one per action, with defects that are not in the product (a 1B model copies what it sees).
EXPLAIN_SHOTS = (
    ("Action: rework this part. Reason: the dent defect is major and can be reworked. Check first: clamp pressure.",
     "Rework this part, because the dent is a major defect that can be reworked. Check the clamp pressure first."),
    ("Action: stop the line. Reason: the same critical defect (burn) was found 4 times in the last 50 parts. Check first: heater "
     "setting.",
     "Stop the line, because the same critical burn defect was found 4 times in the last 50 parts. Check the heater setting first."),
    ("Action: accept and continue. Reason: the stain defect is minor and isolated. Check first: rinse water.",
     "Accept this part and continue, because the stain is minor and isolated. Check the rinse water first."),
    ("Action: scrap this part. Reason: the burn defect is critical. Check first: heater setting.",
     "Scrap this part, because the burn defect is critical. Check the heater setting first."),
    ("Action: inspect this part again by hand. Reason: the camera system is not sure about this dent defect, so it needs a "
     "manual check. Check first: inspect the highlighted region under magnification.",
     "Inspect this part again by hand, because the camera system is not sure about the dent and it needs a manual check. "
     "Look at the highlighted region under magnification first."),
)
MEANING = {"STOP_LINE": "stop the line", "SCRAP": "scrap this part", "REWORK": "rework this part",
           "RECHECK": "inspect this part again by hand", "CONTINUE": "accept and continue"}
TOOL_NOTE = (
    "\n\nIf you need more information, reply ONLY with function calls in this format: "
    "[func_name(param=value)]. Functions:\n"
)

# ---------------------------------------------------------------- baselines
_OLD_RULES = {
    ("critical", True): ("STOP_LINE", "high"), ("critical", False): ("SCRAP", "high"),
    ("major", True): ("REWORK", "medium"), ("major", False): ("REWORK", "medium"),
    ("minor", True): ("RECHECK", "low"), ("minor", False): ("CONTINUE", "low"),
}


def rising(trend: dict) -> bool:
    prev = trend.get("prev_defect_rate")
    return bool(prev is not None and trend.get("defect_rate", 0) > max(0.05, 1.5 * prev))


def rule_advice(event: dict, trend: dict) -> dict:
    """Baseline 1: severity x overall-trend lookup table (no history, no procedures)."""
    if event.get("decision") == "ESCALATE":
        a, u = "RECHECK", "medium"
    else:
        a, u = _OLD_RULES[(event.get("severity", "minor"), rising(trend))]
    return {"action": a, "urgency": u, "root_cause": "Rule table: severity and line trend.",
            "operator_check": "Inspect the highlighted region under magnification."}


def stop_condition(event: dict, similar: dict) -> bool:
    return event.get("severity") == "critical" and (
        similar.get("same_type", 0) >= 3 or similar.get("same_location_max", 0) >= 2)


def floor_action(event: dict, similar: dict, trend: dict) -> str:
    sev, lab = event.get("severity", "minor"), str(event.get("label", ""))
    if stop_condition(event, similar):
        return "STOP_LINE"
    if event.get("decision") == "ESCALATE":
        return "RECHECK"
    if sev == "critical":
        return "SCRAP"
    if sev == "major":
        return "SCRAP" if lab in ("mousebite", "pin-hole") else "REWORK"  # missing copper cannot be reworked
    if similar.get("same_type", 0) >= 3 or rising(trend):
        return "RECHECK"
    return "CONTINUE"


def sop_check(kb: KnowledgeBase, label: str) -> str:
    sec = kb.section(label) or (kb.search(label, 1) or [None])[0]
    m = re.search(r"Check:\s*([^.]*\.)", sec.text) if sec else None  # a policy section has no check list
    return m.group(1) if m else "Inspect the highlighted region under magnification."


def sop_cause(kb: KnowledgeBase, label: str) -> str:
    sec = kb.section(label)
    m = re.search(r"Likely causes:\s*([^.]*\.)", sec.text) if sec else None
    return m.group(1) if m else "See procedure for this defect type."


def policy_advice(event: dict, trend: dict, similar: dict, kb: KnowledgeBase) -> dict:
    """Baseline 2 / fallback: deterministic plant policy from the knowledge base."""
    a = floor_action(event, similar, trend)
    urg = "high" if a in ("STOP_LINE", "SCRAP") else "medium" if a in ("REWORK", "RECHECK") else "low"
    if rising(trend) and urg != "high":
        urg = URGENCY[URGENCY.index(urg) + 1]
    lab = str(event.get("label", ""))
    return {"action": a, "urgency": urg, "root_cause": sop_cause(kb, lab), "operator_check": sop_check(kb, lab)}


def operator_name(label: str | None) -> str:
    """Defect type as words for a note. Labels are data: anything that is not a short plain name becomes "unknown"."""
    name = " ".join(str(label or "").replace("_", " ").split())
    if not re.fullmatch(r"[^\W\d_]+([ -][^\W\d_]+){0,2}", name) or len(name) > 30:
        return "unknown"
    # Llama's safety training refuses some of these words (a "mousebite" reads as an injury), so they are spelled out.
    return {"mousebite": "edge notch", "blob": "round mark", "unclassified": "unknown"}.get(name, name)


def explain_messages(note: str) -> list[dict]:
    msgs = [{"role": "system", "content": EXPLAIN}]
    for u, a in EXPLAIN_SHOTS:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return [*msgs, {"role": "user", "content": note}]


def operator_note(action: str, event: dict, trend: dict, similar: dict, check: str) -> str:
    """The decision, the policy's own reason for it and the first check. Complete on its own; Llama only rewords it."""
    lab, sev = operator_name(event.get("label")), event.get("severity", "minor")
    n, loc = similar.get("same_type", 0), similar.get("same_location_max", 0)
    if action == "STOP_LINE":
        why = (f"the same critical defect ({lab}) was found {loc} times at the same place, so the tooling is suspect" if loc >= 2
               else f"the same critical defect ({lab}) was found {n} times in the last {similar.get('scanned_parts', 50)} parts")
    elif event.get("decision") == "ESCALATE":
        why = f"the camera system is not sure about this {lab} defect, so it needs a manual check"
    elif action == "SCRAP":
        why = (f"the {lab} defect is critical" if sev == "critical"
               else f"the {lab} defect is major and missing copper cannot be reworked")
    elif action == "REWORK":
        why = f"the {lab} defect is major and can be reworked"
    elif action == "RECHECK":
        why = (f"the {lab} defect is minor but was found {n} times recently" if n >= 3
               else f"the {lab} defect is minor but the defect rate is rising")
    else:
        why = f"the {lab} defect is minor and isolated"
    first = re.split(r",\s*", check.strip().rstrip("."))[0]
    return f"Action: {MEANING[action]}. Reason: {why}. Check first: {first[:1].lower() + first[1:]}."


def guard(advice: dict, event: dict, trend: dict, similar: dict) -> dict:
    a = advice["action"]
    floor = floor_action(event, similar, trend)
    reason = None
    if STRENGTH[a] < STRENGTH[floor]:
        reason, a = f"raised {advice['action']} to policy floor {floor}", floor
    elif a == "STOP_LINE" and not stop_condition(event, similar):
        reason, a = "STOP_LINE without repeat evidence; using policy action", floor
    if reason:
        advice = {**advice, "action": a, "guard_override": reason}
    return advice


# ---------------------------------------------------------------- parsing
def extract_json(text: str) -> dict | None:
    for m in re.finditer(r"\{[^{}]*\}", text, re.S):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and str(d.get("action", "")).upper().replace(" ", "_") in ACTIONS:
            d["action"] = str(d["action"]).upper().replace(" ", "_")
            return d
    return None


_OTHER_ACTION = {  # wording that would tell the operator to do something else
    "STOP_LINE": r"\b(stop|halt|shut ?down)\w*\b[^.]{0,20}\b(line|production|machine)", "SCRAP": r"\b(scrap|discard|throw away)",
    "REWORK": r"\b(rework|repair)", "CONTINUE": r"\b(accept(ed|able)?|continue|safe to (use|ship)|can be (used|shipped)|no action)\b"}


_SAYS = {"STOP_LINE": r"(please )?stop the line\b", "SCRAP": r"(please )?scrap this part\b", "REWORK": r"(please )?rework this part\b",
         "RECHECK": r"(please )?(inspect|check) this part again\b", "CONTINUE": r"(please )?accept (this part )?and continue\b"}
# Words an explanation may use without them being in the note: grammar and neutral inspection vocabulary only.
_NEUTRAL = {w[:5] for w in (
    "about after again also because been before being both cause caused could decision defect defects does each ensure first found from "
    "have here inspect inspected inspection into issue likely look made make making must need needs next once only operator "
    "part parts please problem reason same should since some start such that their them then there these they this those "
    "time times type under until using verify very were what when where which while will with your check checking checked "
    "occurred occurs happened seen detected due board one two three four five").split()}


def _stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower())}


def clean_explanation(text: str) -> str:
    """Drop a preamble such as "Here are two short sentences:", repeats, and everything after the second sentence."""
    text = re.sub(r"^\s*(here (are|is)|sure)\b[^:]{0,80}:\s*", "", " ".join(text.split()), flags=re.I)
    out: list[str] = []
    for sent in re.findall(r"[^.!?]+[.!?](?=\s|$)", text):
        if sent.strip() not in out:
            out.append(sent.strip())
    return " ".join(out[:2])


def explanation_problem(text: str, action: str, note: str) -> str | None:
    """Why this explanation must not be shown, or None. Deliberately strict: rejecting a good one only costs wording."""
    if not 6 <= len(text.split()) <= 60:
        return "too short, too long or cut off"
    if re.search(r"[<>{}|]", text):
        return "format text copied from the prompt"
    allowed = set(re.findall(r"\d+(?:\.\d+)?", note))
    extra = [n for n in re.findall(r"\d+(?:\.\d+)?", text) if n not in allowed]
    if extra:
        return f"number not in the note: {extra[0]}"
    for other, pat in _OTHER_ACTION.items():
        if other != action and len(re.findall(pat, text, re.I)) > len(re.findall(pat, note, re.I)):
            return f"mentions another action: {other}"
    if not re.match(_SAYS[action], text, re.I):
        return "does not start with the decided action"
    if re.search(r"\b(not|never|no|don't|cannot|can't|without)\b", text, re.I) and not re.search(r"\b(not|cannot|no)\b", note):
        return "negation that is not in the note"
    check = _stems(note.rsplit("Check first:", 1)[-1]) - _NEUTRAL
    if 2 * len(check & _stems(text)) < len(check):
        return "leaves out the first check"
    new = sorted(_stems(text) - _stems(f"{note} {action}") - _NEUTRAL)
    if new:
        full = next(w for w in re.findall(r"[a-z]{4,}", text.lower()) if w[:5] in new)
        return f"idea not in the note: {full}"
    return None


def validate(d: dict, kb: KnowledgeBase, label: str) -> dict:
    out = {"action": d["action"]}
    u = str(d.get("urgency", "")).lower()
    severe = d["action"] in ("STOP_LINE", "SCRAP")
    out["urgency"] = "high" if severe else (u if u in URGENCY else "medium")
    for k, fill in (("root_cause", sop_cause), ("operator_check", sop_check)):
        v = " ".join(str(d.get(k, "")).split())
        echoed = "<=" in v or "|" in v or re.search(r"\bwords\b", v, re.I)  # model copied the format template
        out[k] = v[:200] if len(v) >= 4 and not echoed else fill(kb, label)
    return out


# ---------------------------------------------------------------- assistant
@dataclass
class AssistantConfig:
    variant: str = "llm_explain"    # rules | policy | llm_bare | llm_context | llm_agent | llm_explain
    max_tool_rounds: int = 1
    sop_chunks: int = 2


class QCAssistant:
    def __init__(self, store: Store, runner: LlamaRunner | None = None, kb: KnowledgeBase | None = None,
                 cfg: AssistantConfig | None = None, product: dict | None = None):
        self.store, self.runner, self.kb = store, runner, kb or KnowledgeBase()
        self.cfg = cfg or AssistantConfig()
        self.tools = Toolbox(store, self.kb, product)
        rc = runner.cfg if runner else None
        self.counter = TokenCounter(rc.tokenizer if rc else None)
        self.ctx = ContextBuilder(self.counter, rc.seq_len if rc else 1024, rc.max_new_tokens if rc else 160)

    # facts computed in code before the model runs
    def facts(self, event: dict) -> tuple[dict, dict]:
        lab = str(event.get("label", ""))
        return self.store.trend(50), self.tools._similar(lab, 50)

    def _sections(self, event: dict, trend: dict, similar: dict, with_context: bool) -> list[Section]:
        secs = [Section("event", "Inspection event:\n" + json.dumps(event, separators=(",", ":")), 0, True)]
        if not with_context:
            return secs
        lab = str(event.get("label", ""))
        facts = {"defect_rate_last50": trend.get("defect_rate"), "defect_rate_prev50": trend.get("prev_defect_rate"),
                 "rising": rising(trend), "same_type_last50": similar.get("same_type", 0),
                 "same_location_max": similar.get("same_location_max", 0),
                 "stop_condition_met": stop_condition(event, similar)}
        secs.append(Section("facts", "Line facts: " + json.dumps(facts, separators=(",", ":")), 10))
        primary = self.kb.section(lab) or (self.kb.search(lab, 1) or [None])[0]
        if primary:
            secs.append(Section(f"sop:{primary.title}", "Procedure: " + primary.render(), 20))
        # Policy sections chosen by the situation, not by text similarity.
        wanted = (["escalation"] if event.get("decision") == "ESCALATE" else []) + \
                 (["stop the line"] if event.get("severity") == "critical" else []) + \
                 (["rising trend"] if rising(trend) else []) + ["disposition order"]
        seen = {primary.title if primary else None}
        for i, t in enumerate(wanted):
            c = self.kb.section(t)
            if c and c.title not in seen:
                secs.append(Section(f"policy:{c.title}", "Policy: " + c.render(), 25 + i))
                seen.add(c.title)
        for i, c in enumerate(self.kb.search(f"{lab} {event.get('severity', '')}", self.cfg.sop_chunks + 2)):
            if c.title not in seen and i < self.cfg.sop_chunks:
                secs.append(Section(f"sop:{c.title}", "Procedure: " + c.render(), 40 + i))
                seen.add(c.title)
        return secs

    def advise(self, event: dict) -> dict:
        t0 = time.perf_counter()
        trend, similar = self.facts(event)
        v, lab = self.cfg.variant, str(event.get("label", ""))
        if v == "rules":
            return {**rule_advice(event, trend), "source": "rules", "latency_ms": _ms(t0)}
        if v == "policy" or not (self.runner and self.runner.enabled):
            out = policy_advice(event, trend, similar, self.kb)
            return {**out, "source": "policy", "latency_ms": _ms(t0),
                    **({} if v == "policy" else {"fallback_reason": "LLM disabled"})}

        if v == "llm_explain":
            return self._explain(event, trend, similar, t0)
        use_ctx, use_tools = v in ("llm_context", "llm_agent"), v == "llm_agent"
        rounds = self.cfg.max_tool_rounds if use_tools else 0
        system = SYSTEM + (TOOL_NOTE + self.tools.specs_compact() if use_tools else "")
        sys_tokens = self.counter(render_chat([{"role": "system", "content": system}]))
        packed = self.ctx.pack(self._sections(event, trend, similar, use_ctx),
                               self.ctx.budget(rounds, overhead=sys_tokens + 12))
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": packed.text}]
        calls_made, stats, ctx_tokens = [], {}, packed.tokens + sys_tokens
        try:
            for rnd in range(rounds + 1):
                gen, stats = self.runner.generate(render_chat(msgs))
                calls = parse_tool_calls(gen) if (use_tools and rnd < rounds) else None
                if not calls:
                    break
                results = {f"{n}": self.tools.call(n, kw) for n, kw in calls[:3]}
                calls_made += [n for n, _ in calls[:3]]
                res_txt = json.dumps(results, separators=(",", ":"))
                msgs += [{"role": "assistant", "content": gen}, {"role": "ipython", "content": ""}]
                room = self.ctx.seq_len - self.ctx.max_new - self.counter(render_chat(msgs)) - 4
                msgs[-1]["content"] = _fit(res_txt, max(0, room), self.counter)
                ctx_tokens = self.counter(render_chat(msgs))
            d = extract_json(gen)
            if d is None:
                raise ValueError("no valid JSON in model output")
            out = validate(d, self.kb, lab)
            raw_action = out["action"]
            out = guard(out, event, trend, similar)
            return {**out, "source": f"llama-executorch/{v}", "model_action": raw_action, "tool_calls": calls_made,
                    "context": {**packed.report(), "final_tokens": ctx_tokens, "exact_count": self.counter.exact},
                    "stats": stats, "latency_ms": _ms(t0)}
        except (subprocess.SubprocessError, OSError, ValueError) as e:
            out = policy_advice(event, trend, similar, self.kb)
            return {**out, "source": "policy", "fallback_reason": f"{type(e).__name__}: {str(e)[:120]}",
                    "latency_ms": _ms(t0)}


    def _explain(self, event: dict, trend: dict, similar: dict, t0: float) -> dict:
        out = policy_advice(event, trend, similar, self.kb)
        note = operator_note(out["action"], event, trend, similar, out["operator_check"])
        base = {**out, "source": "policy", "note": note}
        try:
            raw, stats = self.runner.generate(render_chat(explain_messages(note)))
        except (subprocess.SubprocessError, OSError, ValueError) as e:
            return {**base, "fallback_reason": f"{type(e).__name__}: {str(e)[:120]}", "latency_ms": _ms(t0)}
        text = clean_explanation(raw)
        bad = explanation_problem(text, out["action"], note)
        if bad:
            return {**base, "fallback_reason": bad, "rejected_text": " ".join(raw.split())[:300], "stats": stats,
                    "latency_ms": _ms(t0)}
        return {**base, "source": "llama-executorch/llm_explain", "explanation": text, "stats": stats, "latency_ms": _ms(t0)}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1e3, 1)


def _fit(text: str, budget: int, count: TokenCounter) -> str:
    if count(text) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if count(text[:mid]) <= budget else (lo, mid - 1)
    return text[:lo] + "…"


# ---------------------------------------------------------------- async worker
class Advisor:
    """Runs the assistant off the capture thread. Events of the same kind that queue up while the LLM is busy
    are coalesced into one call (with a count), so a burst of identical defects costs one generation."""

    def __init__(self, assistant: QCAssistant, max_batch: int = 16):
        self.a, self.max_batch = assistant, max_batch
        self._q: queue.Queue = queue.Queue(maxsize=256)
        self._t: threading.Thread | None = None

    def start(self, on_result: Callable[[int, dict], None]) -> None:
        def loop() -> None:
            while True:
                first = self._q.get()
                if first is None:
                    return
                batch = [first]
                while len(batch) < self.max_batch:
                    try:
                        batch.append(self._q.get_nowait())
                    except queue.Empty:
                        break
                groups: dict[tuple, list] = {}
                for row_id, ev in batch:
                    groups.setdefault((ev.get("label"), ev.get("severity"), ev.get("decision")), []).append((row_id, ev))
                for items in groups.values():
                    ev = {**items[-1][1], "count": len(items)}
                    try:
                        res = self.a.advise(ev)
                    except Exception as e:  # never kill the worker
                        res = {**rule_advice(ev, {}), "source": "rules", "fallback_reason": repr(e)[:120]}
                    if len(items) > 1:
                        res = {**res, "coalesced": len(items)}
                    for row_id, _ in items:
                        on_result(row_id, res)
                for _ in batch:
                    self._q.task_done()
        self._t = threading.Thread(target=loop, daemon=True, name="advisor")
        self._t.start()

    def submit(self, row_id: int, event: dict) -> bool:
        try:
            self._q.put_nowait((row_id, event))
            return True
        except queue.Full:  # never block the line
            return False

    def warm(self) -> None:
        """Load Llama and its fixed prompt before the first defect needs them. Row 0 does not exist, so nothing is logged."""
        self.submit(0, {"decision": "REJECT", "label": "open", "severity": "critical", "p_defect": 1.0})

    def drain(self) -> None:
        if self._t:
            self._q.join()
