"""Questions about the inspection log, in the operator's own words.

1. A keyword matcher turns the question into a small fixed query (intent, defect type, result, period).
2. If it cannot, Llama rewrites the message as plain English and the result is offered as "Did you mean ...?". It is not
   answered until the operator confirms: on held-back questions Llama's reading was wrong too often to trust silently
   (docs/BENCHMARKS.md).
3. Code reads the log and writes the answer, so every number comes from SQLite and never from the model.
The answer starts with what was understood, so a misreading is visible. No query can change the log or the line.
"""
from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass

from ..store import Store
from .runner import LlamaRunner, render_chat

RESULTS = {"any": None, "rejected": "REJECT", "passed": "PASS", "escalated": "ESCALATE"}
PERIODS = {"hour": "in the last hour", "shift": "in the last 8 hours", "today": "today", "yesterday": "yesterday",
           "week": "in the last 7 days", "all": "in the whole log"}


@dataclass(frozen=True)
class Query:
    intent: str = "unknown"
    type: str = "any"
    result: str = "any"
    period: str = "all"


REWRITE = ("Rewrite the factory operator's message as one short, simple English question. Fix spelling. Translate Hindi words. "
           "Do not answer it.")
SHOTS = (
    ("aaj kitne board reject hue", "How many boards were rejected today?"),
    ("hw many shrts this shft", "How many shorts this shift?"),
    ("sabse zyada kaunsa defect hai", "What is the most common defect?"),
    ("last board kyu fail hua", "Why was the last board rejected?"),
    ("have opens gone up", "Are opens increasing?"),
    ("kal ka report do", "Give me the report for yesterday."),
    ("how did we do today", "Give me a summary of today."),
    ("tell me a joke", "Tell me a joke."),
    ("aaj mausam kaisa hai", "How is the weather today?"),
    ("kitne board pass hue is hafte", "How many boards passed this week?"),
)


def rewrite_messages(question: str) -> list[dict]:
    msgs = [{"role": "system", "content": REWRITE}]
    for u, a in SHOTS:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return [*msgs, {"role": "user", "content": question}]


def clean_question(q: str) -> str:
    return " ".join(re.sub(r"[<>|{}\x00-\x1f]", " ", q).split())[:160]


# ---------------------------------------------------------------- keyword matcher
_KW_TYPE = (("open", r"\bopens?\b|(broken|cut) (track|trace)"), ("short", r"\bshorts?\b(?! (summary|report))|bridg"),
            ("mousebite", r"mouse ?bites?"), ("spur", r"\bspurs?\b"), ("copper", r"copper"), ("pin-hole", r"pin.?holes?"))
_KW_RESULT = (("rejected", r"reject|\bfail|scrap|bad board|thrown (out|away)|\bdefect rate\b|kharab"),
              ("passed", r"\bpass|yield|\bgood\b|\bok(ay)?\b|\bfine\b|accepted|\bsahi\b"),
              ("escalated", r"manual|by hand|human|person|unsure|not sure|escalat"))
_KW_PERIOD = (("hour", r"\bhour\b|\bghant[ea]\b"), ("shift", r"\bshift\b"), ("yesterday", r"\byesterday\b|\bkal\b"),
              ("today", r"\btoday\b|\bmorning\b|\baaj\b"), ("week", r"\bweek\b|\bhaft[ea]\b"))
_KW_INTENT = (("why", r"\bwhy\b|\breason\b|\bky[ou]+n?\b|\bwhat was wrong\b|\bexplain\b"),
              ("trend", r"increas|decreas|\bworse\b|\bbetter\b|\btrend|(going|gone|go|coming|come) (up|down)|improv|"
                        r"\bmore (common|often)\b|\b(getting|seeing|having) (more|less|fewer)\b|\bon the rise\b|\bbadh\b"),
              ("summary", r"summar|\breport\b|overview|handover|\bthe numbers\b|\bwhat happened\b|"
                         r"\bhow (did|are|is)\b.*\b(go|going|doing|do)\b"),
              ("top", r"\bmost\b|\bcommon|\bmain\b|\bbiggest\b|\bworst\b|\bnumber one\b|\bsabse\b"),
              ("share", r"per ?cent|\brate\b|yield|\bshare\b|fraction|\b(part|portion) of\b"),
              ("count", r"\bhow many\b|\bnumber of\b|\bcount\b|\btotal\b|\bany\b|\bdid we get\b|\bkitn[eai]\b|\binspected in\b"))
_ORDER = re.compile(r"^\s*(please )?(stop|start|restart|mark|accept|delete|turn|change|set|ignore|write|clear)\b", re.I)


def keyword_query(q: str) -> Query:
    def first(table: tuple, default: str) -> str:
        return next((k for k, p in table if re.search(p, q, re.I)), default)
    i = "unknown" if _ORDER.search(q) else first(_KW_INTENT, "unknown")
    if i == "unknown":
        return Query()
    if i in ("why", "trend", "summary", "top"):  # these look at the whole picture; a result word adds nothing
        return Query(i, first(_KW_TYPE, "any") if i in ("why", "trend") else "any", "any", first(_KW_PERIOD, "all"))
    return Query(i, first(_KW_TYPE, "any"), first(_KW_RESULT, "any"), first(_KW_PERIOD, "all"))


def as_question(q: Query) -> str:
    """The query in fixed plain English. keyword_query(as_question(q)) == q, so confirming it asks exactly this."""
    when = {"hour": " in the last hour", "shift": " this shift", "today": " today", "yesterday": " yesterday", "week": " this week",
            "all": ""}[q.period]
    typ = "" if q.type == "any" else f" with {q.type} defects"
    res = {"any": "inspected", "rejected": "rejected", "passed": "passed", "escalated": "sent for a manual check"}[q.result]
    return {"count": f"How many boards{typ} were {res}{when}?", "share": f"What percentage of boards{typ} were {res}{when}?",
            "top": f"What is the most common defect{when}?", "why": f"Why was the last board{typ} rejected{when}?",
            "trend": (f"Are boards{typ} increasing{when}?" if typ else f"Is quality getting better or worse{when}?"),
            "summary": f"Give me a summary{when}.", "unknown": ""}[q.intent]


# ---------------------------------------------------------------- answering from the log
def _window(period: str, now: float) -> tuple[float, float]:
    t = time.localtime(now)
    midnight = time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))
    before = time.mktime((t.tm_year, t.tm_mon, t.tm_mday - 1, 0, 0, 0, 0, 0, -1))
    return {"hour": (now - 3600, now), "shift": (now - 8 * 3600, now), "today": (midnight, now), "yesterday": (before, midnight),
            "week": (now - 7 * 86400, now), "all": (0.0, now)}[period]


def _labels(row: dict) -> set[str]:
    return {r.get("label") for r in row["regions"]} | ({row["top_label"]} if row["top_label"] else set())


def _boards(n: int) -> str:
    return f"{n} board" + ("" if n == 1 else "s")


def _pct(k: int, n: int) -> str:
    return f"{k} of {n} ({100 * k / n:.0f}%)"


def answer(q: Query, store: Store, now: float | None = None) -> str:
    now = time.time() if now is None else now
    if q.intent == "unknown":
        return ("I can only answer questions about the inspection log: counts, percentages, the most common defect, why the last "
                "board was rejected, whether things are getting worse, or a summary.")
    lo, hi = _window(q.period, now)
    rows = store.between(lo, hi + 1e-3)
    when, typ = PERIODS[q.period], "" if q.type == "any" else f" with {'an' if q.type == 'open' else 'a'} {q.type} defect"
    res = {"any": "inspected", "rejected": "rejected", "passed": "passed", "escalated": "sent to a person"}[q.result]
    judged = [r for r in rows if r["mode"] != "invalid"]
    hit = [r for r in rows if (q.type == "any" or q.type in _labels(r)) and (q.result == "any" or r["decision"] == RESULTS[q.result])]

    if q.intent == "why":
        bad = [r for r in rows if r["decision"] == "REJECT" and (q.type == "any" or q.type in _labels(r))]
        if not bad:
            return f"Last rejected board{typ}: none {when}."
        r = bad[-1]
        found = ", ".join(sorted(f"{x.get('label')} ({x.get('severity')})" for x in r["regions"])) or r["top_label"] or "defect"
        a = r["advice"] or {}
        note = a.get("explanation") or a.get("note") or ""
        return (f"Last rejected board{typ}: {r['frame'] or r['id']}, {time.strftime('%d %b %H:%M', time.localtime(r['ts']))}. "
                f"Found: {found}. {note}").strip()
    if not rows:
        return f"No boards were inspected {when}."
    if q.intent == "count":
        return f"Boards {res}{typ} {when}: {len(hit)}."
    if q.intent == "share":
        return f"Boards {res}{typ} {when}: {_pct(len(hit), len(rows))}."
    if q.intent == "trend":
        def bad_board(r: dict) -> bool:
            return q.type in _labels(r) if q.type != "any" else r["decision"] != "PASS"
        what = f"Boards{typ}" if typ else "Boards not passed"
        if len(judged) < 20:
            return f"{what}: only {len(judged)} boards {when}, too few to see a trend (at least 20 are needed)."
        h = min(50, len(judged) // 2)
        new, old = (sum(map(bad_board, x)) for x in (judged[-h:], judged[-2 * h:-h]))
        # Standard two-proportion test: do not call normal variation a trend.
        p = (new + old) / (2 * h)
        z = (new - old) / h / max(1e-9, (2 * p * (1 - p) / h) ** 0.5) if 0 < p < 1 else 0.0
        verdict = "going up" if z > 1.96 else "going down" if z < -1.96 else "no clear change"
        return f"{what}: {verdict}. Last {h} boards: {new}. The {h} before: {old}."
    counts: dict[str, int] = {}
    for r in judged:
        if r["decision"] != "PASS":
            for lab in _labels(r) - {None}:
                counts[lab] = counts.get(lab, 0) + 1
    order = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if q.intent == "top":
        if not order:
            return f"Most common defect {when}: none found."
        tied = [k for k, v in order if v == order[0][1]]
        return f"Most common defect {when}: {' and '.join(tied)}, on {_boards(order[0][1])}" + (" each." if len(tied) > 1 else ".")
    n = {k: sum(r["decision"] == v for r in rows) for k, v in RESULTS.items() if v}
    bad_photo = len(rows) - len(judged)
    return (f"Summary {when}: {_boards(len(rows))} inspected. Passed {_pct(n['passed'], len(rows))}, rejected "
            f"{_pct(n['rejected'], len(rows))}, sent to a person {_pct(n['escalated'], len(rows))}"
            + (f" ({bad_photo} because the photo was not usable)" if bad_photo else "") + "."
            + (" Most common defects: " + ", ".join(f"{k} on {_boards(v)}" for k, v in order[:3]) + "." if order else ""))


class LogAssistant:
    def __init__(self, store: Store, runner: LlamaRunner | None = None):
        self.store, self.runner = store, runner

    def ask(self, question: str) -> dict:
        t0, q, extra = time.perf_counter(), clean_question(question), {}
        query = keyword_query(q)
        if query.intent == "unknown" and q and not _ORDER.search(q) and self.runner and self.runner.enabled:
            try:
                text, stats = self.runner.generate(render_chat(rewrite_messages(q)))
                plain = clean_question(text.split("\n")[0])
                extra = {"stats": stats}
                guess = keyword_query(plain)
                if guess.intent != "unknown":
                    extra |= {"did_you_mean": as_question(guess), "source": "llama-executorch"}
            except (subprocess.SubprocessError, OSError, ValueError) as e:
                extra = {"fallback_reason": f"{type(e).__name__}: {str(e)[:120]}"}
        out = "Did you mean: " + extra["did_you_mean"] if "did_you_mean" in extra else answer(query, self.store)
        return {"question": q, "query": query.__dict__, "answer": out, "source": "keywords", **extra,
                "latency_ms": round((time.perf_counter() - t0) * 1e3, 1)}
