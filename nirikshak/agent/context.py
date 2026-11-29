"""Context-window packing for a small on-device model.

The .pte is exported with a fixed max_seq_length, and prefill time grows with
prompt length, so every prompt is packed against a token budget:

    budget = seq_len - max_new_tokens - tool_round_reserve * rounds_left

Sections carry a priority. Required sections (instructions, the event) always
go in; optional ones (facts, procedures, history) are added in priority order,
and the last one that does not fit is cut at a sentence boundary instead of
being dropped whole. The report says what was kept, cut and dropped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .knowledge import TokenCounter


@dataclass
class Section:
    name: str
    text: str
    priority: int = 50          # lower = more important
    required: bool = False


@dataclass
class Packed:
    text: str
    tokens: int
    budget: int
    kept: list[str] = field(default_factory=list)
    cut: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)

    def report(self) -> dict:
        return {"tokens": self.tokens, "budget": self.budget, "kept": self.kept, "cut": self.cut,
                "dropped": self.dropped}


class ContextBuilder:
    def __init__(self, counter: TokenCounter, seq_len: int = 1024, max_new_tokens: int = 160,
                 tool_round_reserve: int = 100):
        self.count, self.seq_len, self.max_new, self.reserve = counter, seq_len, max_new_tokens, tool_round_reserve

    def budget(self, rounds_left: int = 0, overhead: int = 0) -> int:
        return self.seq_len - self.max_new - self.reserve * rounds_left - overhead

    def pack(self, sections: list[Section], budget: int, sep: str = "\n\n") -> Packed:
        req = [s for s in sections if s.required]
        opt = sorted((s for s in sections if not s.required), key=lambda s: s.priority)
        parts = [s.text for s in req]
        p = Packed("", 0, budget, kept=[s.name for s in req])
        used = self.count(sep.join(parts))
        if used > budget:
            raise ValueError(f"required context ({used} tokens) exceeds budget ({budget})")
        for s in opt:
            t = self.count(sep + s.text)
            if used + t <= budget:
                parts.append(s.text)
                used += t
                p.kept.append(s.name)
                continue
            sentences = re.split(r"(?<=[.;])\s+", s.text)
            acc = ""
            for sent in sentences:
                trial = (acc + " " + sent).strip()
                if used + self.count(sep + trial) > budget:
                    break
                acc = trial
            if acc and len(acc) > 40:
                parts.append(acc)
                used += self.count(sep + acc)
                p.cut.append(s.name)
            else:
                p.dropped.append(s.name)
        p.text, p.tokens = sep.join(parts), used
        return p
