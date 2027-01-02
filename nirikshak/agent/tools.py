"""Tools the QC assistant can call, in Llama 3.2's pythonic tool-call format.

The model writes `[lookup_sop(query="open trace"), get_similar_events(label="open")]`; we parse it with
`ast` (literals only, nothing is evaluated), run the tools, and return results in an `ipython` turn.
"""
from __future__ import annotations

import ast
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..causes import design
from ..store import Store
from .knowledge import KnowledgeBase


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, dict]
    fn: Callable[..., Any]

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description,
                "parameters": {"type": "dict", "required": [k for k, v in self.params.items() if v.get("required")],
                               "properties": {k: {kk: vv for kk, vv in v.items() if kk != "required"}
                                              for k, v in self.params.items()}}}


def repeat_location(events: list[dict], radius: float = 30.0) -> int:
    """Largest number of these events whose defect centres fall within `radius` px of each other, on one board design."""
    pts = []
    for e in events:
        for r in (e.get("regions") or [])[:1]:
            x, y, w, h = r.get("bbox", (0, 0, 0, 0))
            pts.append((x + w / 2, y + h / 2, design(e.get("frame"))))
    best = 0
    for px, py, pd in pts:
        best = max(best, sum(1 for qx, qy, qd in pts if qd == pd and (px - qx) ** 2 + (py - qy) ** 2 <= radius * radius))
    return best


class Toolbox:
    def __init__(self, store: Store, kb: KnowledgeBase, product: dict | None = None):
        self.store, self.kb, self.product = store, kb, product or {}
        self.tools = {t.name: t for t in [
            Tool("get_line_trend", "Defect rate over the last N parts versus the N before, and counts by defect type.",
                 {"window": {"type": "int", "description": "number of parts", "default": 50}},
                 lambda window=50: store.trend(int(window))),
            Tool("get_similar_events", "Recent non-passing parts with the same defect type, with how many share a location.",
                 {"label": {"type": "string", "description": "defect type", "required": True},
                  "n": {"type": "int", "description": "how many recent parts to scan", "default": 20}},
                 self._similar),
            Tool("lookup_sop", "Search the plant's quality procedures (causes, checks, disposition).",
                 {"query": {"type": "string", "description": "defect type or question", "required": True}},
                 lambda query: [c.render() for c in kb.search(str(query), k=2)]),
            Tool("get_product_info", "Product, customer class and station of this inspection line.", {},
                 lambda: self.product),
        ]}

    def _similar(self, label: str, n: int = 20) -> dict:
        seen = self.store.recent(int(n), boards=True)
        rows = [r for r in seen if r["decision"] != "PASS"]
        same = [r for r in rows if r["top_label"] == label]
        return {"label": label, "scanned_parts": len(seen), "same_type": len(same),
                "same_location_max": repeat_location(same),
                "last": [{"severity": r["top_severity"], "bbox": (r["regions"] or [{}])[0].get("bbox")} for r in same[:3]]}

    def specs_compact(self) -> str:
        """One line per tool: Python-style signature + description (~4x fewer tokens than JSON schemas)."""
        lines = []
        for t in self.tools.values():
            args = ", ".join(f"{k}: {v['type'].replace('string', 'str')}" + ("" if v.get("required") else f" = {v.get('default')!r}")
                             for k, v in t.params.items())
            lines.append(f"{t.name}({args}) - {t.description}")
        return "\n".join(lines)

    def specs_json(self) -> str:
        return json.dumps([t.spec() for t in self.tools.values()], separators=(",", ":"))

    def call(self, name: str, kwargs: dict) -> Any:
        t = self.tools.get(name)
        if t is None:
            return {"error": f"unknown tool {name}"}
        try:
            return t.fn(**kwargs)
        except TypeError as e:
            return {"error": f"bad arguments: {e}"}


def parse_tool_calls(text: str) -> list[tuple[str, dict]] | None:
    """Parse `[f(a=1), g(b="x")]` (optionally the whole reply). Returns None if it is not a tool call."""
    s = text.strip()
    if "<|eot_id|>" in s:
        s = s.split("<|eot_id|>")[0].strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    try:
        node = ast.parse(s, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.List) or not node.elts:
        return None
    calls = []
    for el in node.elts:
        if not (isinstance(el, ast.Call) and isinstance(el.func, ast.Name)) or el.args:
            return None
        try:
            calls.append((el.func.id, {k.arg: ast.literal_eval(k.value) for k in el.keywords if k.arg}))
        except ValueError:
            return None
    return calls
