"""The phone as a complete station: the dashboard page is also the camera.

The page sends photos to this process on the same phone; the capture loop takes the newest one. A sender is held
until its photo is taken, so a slow phone gets fewer photos instead of a growing queue.
"""
from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .rectify import SIZE, View, golden_path

MAX_PHOTO = 12_000_000


class Station:
    def __init__(self, sheets: str | Path) -> None:
        self.sheets = Path(sheets)
        self.mode = "inspect"                 # or "teach"
        self.board: int | None = None         # board number of the last judged photo
        self.stack = None                     # stack.Stack when a multilayer board is checked layer by layer
        self._rows: dict[int, int] = {}       # board number -> log row of the piece last seen with that number
        self._sheet: int | None = None        # sheet judged last, None once it has left the camera view
        self._settled = False                 # the board in view has its verdict; a shaking hand does not ask for another
        self._empty = 0                       # frames in a row without any marker; one can be a blurred frame
        self._c = threading.Condition()
        self._photo: bytes | None = None
        self._status: dict = {"state": "off", "text": "Camera is off"}

    def put(self, jpeg: bytes, wait: float = 5.0) -> None:
        with self._c:
            self._photo = jpeg
            self._c.notify_all()
            self._c.wait_for(lambda: self._photo is not jpeg, wait)

    def photos(self) -> Iterator[tuple[str, np.ndarray | None]]:
        while True:
            with self._c:
                while self._photo is None:
                    if not self._c.wait(3.0):
                        self._status = {"state": "off", "text": "Camera is off"}
                data, self._photo = self._photo, None
                self._c.notify_all()
            a = np.frombuffer(data, np.uint8)
            yield "", cv2.imdecode(a, cv2.IMREAD_COLOR) if a.size else None

    def set_mode(self, mode: str) -> bool:
        if mode not in ("inspect", "teach"):
            return False
        with self._c:
            self.mode, self._settled = mode, False
            self._status = {"state": "wait", "text": "Place a good board" if mode == "teach" else "Place a board"}
        return True

    def say(self, state: str, text: str) -> None:
        with self._c:
            self._status = {"state": state, "text": text}

    def saw(self, v: View) -> None:
        """Guidance while nothing is being judged. The last verdict stays up until the board is taken away."""
        self._empty = self._empty + 1 if v.sheet is None else 0
        if self._empty >= 2:
            self._sheet, self._settled = None, False
        with self._c:
            shown = self._status["state"] in ("PASS", "REJECT", "ESCALATE", "taught", "refused", "held")
            if v.sheet is None and self._settled:
                pass
            elif v.sheet is None:
                self._status = {"state": "wait", "text": "Place a good board" if self.mode == "teach" else "Place a board"}
            elif not shown:
                self._status = {"state": "hold", "text": v.problem or "Hold still"}

    def same_piece(self, v: View) -> int:
        """Log row of an earlier photo of this same physical board, 0 if it is a new one. It is the same one if it never
        left the camera view, or if it is a layer already judged and not replaced since."""
        if v.sheet is None:
            return 0
        layer = self.stack.states()[self.stack.layers.index(v.board)] if self.stack and v.board in self.stack.layers else ""
        same = layer != "open" if layer else v.sheet == self._sheet
        return self._rows.get(v.board, 0) if same else 0

    def settled(self) -> bool:
        return self._settled

    def act(self, do: str, layer: int | None = None) -> bool:
        """A button on the layer card. The board in view may then be judged again."""
        ok = self.stack is not None and self.stack.act(do, layer)
        self._settled = self._settled and not ok
        return ok

    def judged(self, v: View, row: int) -> None:
        self._sheet, self._settled = v.sheet, not v.problem
        self._rows[v.board] = row

    def teach(self, v: View) -> bool:
        ok, text = teach(v, self.sheets)
        self._settled = ok                    # a refused one may be tried again closer or straighter
        self.say("taught" if ok else "refused", text)
        return ok

    def status(self) -> dict:
        with self._c:
            s = dict(self._status, mode=self.mode)
        if self.stack:
            s["stack"] = self.stack.status()
        s["taught"] = sorted(int(p.stem[5:]) for p in self.sheets.glob("board*.png") if p.stem[5:].isdigit())
        return s


def teach(v: View, folder: Path) -> tuple[bool, str]:
    """Keep a known-good board as the reference for its number."""
    if v.img is None:
        return False, f"Not saved: {v.problem}"
    if v.sheet % 2:
        return False, f"Not saved: {v.name} is the defective print"
    if v.side < SIZE:   # thin tracks fade in a small photo, and a faded track in the reference hides or invents defects
        return False, f"Not saved: move closer, a reference needs the board at least {SIZE} px wide (now {v.side:.0f})"
    p = golden_path(folder, v.board)
    again = p.exists()
    folder.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(p), v.img):
        return False, f"Not saved: cannot write {p}"
    return True, f"Board {v.board} {'learned again' if again else 'learned'}"
