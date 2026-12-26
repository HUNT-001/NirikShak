"""SQLite inspection log (one file, safe across the capture and advisor threads)."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL, frame TEXT, decision TEXT NOT NULL, score REAL, p_defect REAL,
  mode TEXT, top_label TEXT, top_severity TEXT, regions TEXT,
  latency_ms REAL, advice TEXT,
  dup_of INTEGER          -- another photo of the same physical board; that row is the one that counts
);
CREATE INDEX IF NOT EXISTS ix_ts ON inspections(ts);
"""


class Store:
    def __init__(self, path: str | Path = "inspections.db"):
        self._lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        if "dup_of" not in {r["name"] for r in self.db.execute("PRAGMA table_info(inspections)")}:   # log of an older version
            self.db.execute("ALTER TABLE inspections ADD COLUMN dup_of INTEGER")

    def add(self, *, frame: str, decision: str, score: float, p_defect: float, mode: str,
            regions: list[dict], latency_ms: float) -> int:
        top = regions[0] if regions else {}
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO inspections(ts,frame,decision,score,p_defect,mode,top_label,top_severity,"
                "regions,latency_ms) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (time.time(), frame, decision, score, p_defect, mode, top.get("label"),
                 top.get("severity"), json.dumps(regions), latency_ms))
            self.db.commit()
            return int(cur.lastrowid)

    def same_board(self, a: int, b: int) -> int:
        """Rows a (older) and b show one physical board: count it once, by the stricter verdict. Returns the row that counts."""
        rank = {"PASS": 1, "ESCALATE": 2, "REJECT": 3}
        with self._lock:
            r = {x["id"]: 0 if x["mode"] == "invalid" else rank.get(x["decision"], 0) for x in self.db.execute(
                "SELECT id, decision, mode FROM inspections WHERE id IN (?,?)", (a, b))}
            if len(r) < 2:
                return b
            keep, drop = (a, b) if r[a] > r[b] else (b, a)
            self.db.execute("UPDATE inspections SET dup_of=? WHERE id=? OR dup_of=?", (keep, drop, drop))
            self.db.commit()
        return keep

    def set_advice(self, row_id: int, advice: dict) -> None:
        with self._lock:
            self.db.execute("UPDATE inspections SET advice=? WHERE id=?", (json.dumps(advice), row_id))
            self.db.commit()

    def between(self, t0: float, t1: float) -> list[dict]:
        """Boards inspected with t0 <= ts < t1, oldest first."""
        with self._lock:
            rows = self.db.execute("SELECT * FROM inspections WHERE ts >= ? AND ts < ? AND dup_of IS NULL ORDER BY id", (t0, t1)).fetchall()
        return self._parse(rows)

    def recent(self, n: int = 50, boards: bool = False) -> list[dict]:
        """Newest first. `boards`: one row per board instead of one per photo."""
        with self._lock:
            rows = self.db.execute(f"SELECT * FROM inspections {'WHERE dup_of IS NULL' if boards else ''} "
                                   "ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return self._parse(rows)

    @staticmethod
    def _parse(rows: list) -> list[dict]:
        out = []
        for r in rows:
            d = dict(r)
            d["regions"] = json.loads(d["regions"] or "[]")
            d["advice"] = json.loads(d["advice"]) if d["advice"] else None
            out.append(d)
        return out

    def trend(self, window: int = 50) -> dict:
        """Defect statistics over the last `window` inspected parts vs the window before (unusable images excluded)."""
        with self._lock:
            rows = self.db.execute("SELECT decision, top_label FROM inspections "
                                   "WHERE COALESCE(mode, '') != 'invalid' AND dup_of IS NULL ORDER BY id DESC LIMIT ?",
                                   (2 * window,)).fetchall()
        cur, prev = rows[:window], rows[window:]
        rate = lambda rs: (sum(r["decision"] != "PASS" for r in rs) / len(rs)) if rs else 0.0  # noqa: E731
        labels: dict[str, int] = {}
        for r in cur:
            if r["decision"] != "PASS" and r["top_label"]:
                labels[r["top_label"]] = labels.get(r["top_label"], 0) + 1
        return {"parts": len(cur), "defect_rate": round(rate(cur), 3),
                "prev_defect_rate": round(rate(prev), 3) if prev else None, "by_label": labels}

    def stats(self) -> dict:
        with self._lock:
            rows = self.db.execute("SELECT decision, COUNT(*) c, AVG(latency_ms) l FROM inspections "
                                   "WHERE dup_of IS NULL GROUP BY decision").fetchall()
        return {r["decision"]: {"count": r["c"], "avg_latency_ms": round(r["l"] or 0, 1)} for r in rows}
