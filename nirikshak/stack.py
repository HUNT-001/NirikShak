"""Layer-by-layer check of a multilayer board, before the layers are pressed together.

After pressing, a camera cannot see the inner layers and a bad one scraps the whole board. So every etched layer is
inspected on its own, and the board is "ready to press" only when each layer has passed. One stack = the layers of one
board, in order; each layer is a board number with its own golden image.

Rules that keep a bad layer out:
  - a rejected layer stays rejected until the operator says it was replaced; photographing it again does not clear it
  - a layer the system is unsure about needs a person's yes, or a replacement
  - an unusable photo changes nothing
Every step is stored with its time, so a finished board has a record. This does not see inside a pressed board and does
not check drilling or how the layers line up with each other.
"""
from __future__ import annotations

import threading
import time

from .gate import ESCALATE, PASS, REJECT
from .store import Store

SCHEMA = """CREATE TABLE IF NOT EXISTS stack_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, stack TEXT NOT NULL, panel INTEGER NOT NULL,
  layer INTEGER, event TEXT NOT NULL, inspection INTEGER)"""
AFTER = {PASS: "ok", REJECT: "bad", ESCALATE: "ask", "CHECKED": "ok by person", "REPLACED": "open"}


class Stack:
    def __init__(self, store: Store, layers: list[int], name: str = "board") -> None:
        if len(layers) < 2 or len(set(layers)) != len(layers):
            raise ValueError("a stack needs at least two different layers")
        self.store, self.layers, self.name = store, list(layers), name
        self._l = threading.RLock()
        self.held = False
        with store._lock:
            store.db.execute(SCHEMA)
            row = store.db.execute("SELECT MAX(panel) m FROM stack_events WHERE stack=?", (name,)).fetchone()
        self.panel = row["m"] or 0
        if not self.panel:
            self.new()

    def _add(self, event: str, layer: int | None = None, inspection: int | None = None) -> None:
        with self.store._lock:
            self.store.db.execute("INSERT INTO stack_events(ts,stack,panel,layer,event,inspection) VALUES(?,?,?,?,?,?)",
                                  (time.time(), self.name, self.panel, layer, event, inspection))
            self.store.db.commit()

    def states(self) -> list[str]:
        """Replayed from the log, so a restart loses nothing."""
        s = ["open"] * len(self.layers)
        with self.store._lock:
            rows = self.store.db.execute("SELECT layer, event FROM stack_events WHERE stack=? AND panel=? AND layer IS NOT NULL "
                                         "ORDER BY id", (self.name, self.panel)).fetchall()
        for r in rows:
            i, e = r["layer"], r["event"]
            if i >= len(s) or (e == PASS and s[i] in ("bad", "ask")) or (e == ESCALATE and s[i] == "bad"):
                continue
            s[i] = AFTER[e]
        return s

    def record(self, board: int | None, decision: str, usable: bool, inspection: int | None = None) -> str:
        """Book one inspection. Returns a short line for the operator."""
        self.held = False
        if board not in self.layers:
            return "This is not a layer of this board" if board is not None else ""
        if not usable:
            return ""
        with self._l:
            i = self.layers.index(board)
            self._add(decision, i, inspection)
            now = self.states()[i]
            self.held = decision == PASS and now in ("bad", "ask")     # the photo is fine, the layer still may not be used
        n = f"Layer {i + 1}"
        if decision == PASS and now in ("bad", "ask"):
            was, do = ("rejected", "") if now == "bad" else ("unclear", " or have it checked")
            return f"{n} was {was} before: replace it{do}"
        return n

    def new(self) -> None:
        with self._l:
            self.panel += 1
            self._add("NEW")

    def act(self, do: str, layer: int | None = None) -> bool:
        """Operator buttons: "new" board, layer "replaced", unclear layer "checked" by a person."""
        with self._l:
            if do == "new":
                self.new()
                return True
            if layer is None or not 0 <= layer < len(self.layers):
                return False
            s = self.states()[layer]
            if do == "replaced" and s in ("bad", "ask"):
                self._add("REPLACED", layer)
            elif do == "checked" and s == "ask":       # a rejected layer cannot be waved through
                self._add("CHECKED", layer)
            else:
                return False
            return True

    def status(self) -> dict:
        with self._l:
            s = self.states()
            bad, ask = ([i + 1 for i, x in enumerate(s) if x == k] for k in ("bad", "ask"))
            left = [i + 1 for i, x in enumerate(s) if x == "open"]
            if bad:
                verdict, text = "stop", f"DO NOT PRESS: replace {_list(bad)}"
            elif ask:
                verdict, text = "wait", f"NOT YET: a person must check {_list(ask)}"
            elif left:
                verdict, text = "wait", f"NOT YET: {_list(left)} still to check"
            else:
                verdict, text = "ready", f"READY TO PRESS: all {len(s)} layers passed"
            return {"name": self.name, "panel": self.panel, "verdict": verdict, "text": text, "layers": s}


def _list(n: list[int]) -> str:
    return ("layers " if len(n) > 1 else "layer ") + " and ".join(filter(None, [", ".join(map(str, n[:-1])), str(n[-1])]))
