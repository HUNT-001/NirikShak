"""Operator dashboard: stdlib HTTP server, no extra dependencies. The page itself is web/index.html.

GET /              page. It asks /api/live once a second and loads other data only when "rev" has changed
GET /api/live      {"rev": change counter, "frame": picture counter, ...camera station status}
GET /api/recent    inspections with advice, newest first: ?n=30&before=ID&only=REJECT gives one row per board
GET /api/report    numbers of a period: ?period=shift|today|week|all; /report.csv the same boards as a table
GET /shot/ID.jpg   the inspected board; /gold/N.png the good board it was compared with
GET /api/stats     counts and latency per decision, line trend
GET /api/causes    where defects keep appearing and what to check first
GET /frame.jpg     latest annotated frame
GET /api/station   camera station status, if the page is the camera (station.py)
POST /api/photo, /api/mode, /api/stack, /api/review   accepted only from the phone itself
"""
from __future__ import annotations

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent.ask import LogAssistant
from .causes import analyse
from .rectify import golden_path
from .report import as_csv, report
from .shots import Shots
from .station import MAX_PHOTO, Station
from .store import Store

CAUSE_BOARDS = 50          # the pattern should describe the process as it is now

WEB = Path(__file__).parent / "web"


ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 192 192"><rect width="192" height="192" rx="40" fill="#123b63"/>'
        '<path d="M58 138V54l76 84V54" fill="none" stroke="#fff" stroke-width="18" stroke-linecap="round" stroke-linejoin="round"/></svg>')
MANIFEST = {"name": "Nirikshak QC station", "short_name": "Nirikshak", "start_url": "/", "display": "standalone",
            "background_color": "#e8ecf1", "theme_color": "#123b63",
            "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any"}]}


class LiveState:
    def __init__(self) -> None:
        self.jpeg: bytes = b""
        self.n = 0
        self.lock = threading.Lock()

    def set(self, jpeg: bytes) -> None:
        with self.lock:
            self.jpeg = jpeg
            self.n += 1

    def get(self) -> bytes:
        with self.lock:
            return self.jpeg


def serve(store: Store, live: LiveState, host: str = "0.0.0.0", port: int = 8000,
          trend_window: int = 50, assistant: LogAssistant | None = None, station: Station | None = None,
          shots: Shots | None = None) -> ThreadingHTTPServer:
    assistant = assistant or LogAssistant(store)

    known: dict = {"id": None}

    def causes() -> dict:
        """Worked out again only after a new inspection."""
        last = store.recent(1)
        if known["id"] != (key := last[0]["id"] if last else 0):
            known.update(id=key, map=analyse(store.recent(CAUSE_BOARDS, boards=True)))
        return known["map"]

    def status() -> dict:
        return {"rev": store.rev, "frame": live.n, **(station.status() if station else {})}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:  # quiet
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200, keep: bool = False, name: str = "") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "private, max-age=86400" if keep else "no-store")
            if name:
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):   # the page was closed or reloaded meanwhile
                pass

        def do_GET(self) -> None:  # noqa: N802
            path, _, query = self.path.partition("?")
            q = {k: v[0] for k, v in urllib.parse.parse_qs(query).items()}
            num = path.rsplit("/", 1)[-1].split(".")[0]
            if path == "/":
                self._send((WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/live":
                self._send(json.dumps(status()).encode(), "application/json")
            elif path == "/api/recent":
                n, before, only = q.get("n", ""), q.get("before", ""), q.get("only")
                rows = store.page(min(100, int(n)), int(before) if before.isdigit() else None, only) if n.isdigit() else store.recent(50)
                self._send(json.dumps(rows).encode(), "application/json")
            elif path == "/api/report":
                self._send(json.dumps(report(store, q.get("period", "today"))).encode(), "application/json")
            elif path == "/report.csv":
                self._send(as_csv(store, q.get("period", "today")).encode("utf-8-sig"), "text/csv; charset=utf-8", name="nirikshak_report.csv")
            elif path.startswith("/shot/") and shots and num.isdigit() and shots.path(int(num)).exists():
                self._send(shots.path(int(num)).read_bytes(), "image/jpeg", keep=True)
            elif path.startswith("/gold/") and station and num.isdigit() and golden_path(station.sheets, int(num)).exists():
                self._send(golden_path(station.sheets, int(num)).read_bytes(), "image/png")
            elif path == "/api/stats":
                body = {"decisions": store.stats(), "trend": store.trend(trend_window)}
                self._send(json.dumps(body).encode(), "application/json")
            elif path == "/api/causes":
                self._send(json.dumps(causes()).encode(), "application/json")
            elif path == "/api/ask":
                self._send(json.dumps(assistant.ask(q.get("q", ""))).encode(), "application/json")
            elif path == "/api/station" and station:
                self._send(json.dumps(station.status()).encode(), "application/json")
            elif path == "/manifest.json":
                self._send(json.dumps(MANIFEST).encode(), "application/manifest+json")
            elif path == "/icon.svg":
                self._send(ICON.encode(), "image/svg+xml")
            elif path == "/frame.jpg" and live.get():
                self._send(live.get(), "image/jpeg")
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:  # noqa: N802
            # Only the page on this phone may feed the camera or teach. The custom header stops other web sites open
            # in the same browser: they would need a CORS preflight, which is never granted.
            url = urllib.parse.urlparse(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            if self.client_address[0] != "127.0.0.1" or not self.headers.get("X-Nirikshak"):
                return self._send(b"only from this device", "text/plain", 403)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
            if url.path == "/api/review":
                ok = q.get("id", "").isdigit() and store.review(int(q["id"]), q.get("v", ""))
                return self._send(json.dumps(status()).encode() if ok else b"bad request", "application/json", 200 if ok else 400)
            if station is None:
                return self._send(b"not found", "text/plain", 404)
            if url.path == "/api/photo" and 0 < size <= MAX_PHOTO:
                station.put(self.rfile.read(size))
            else:
                if url.path == "/api/stack" and station.stack:
                    layer = q.get("layer", "")
                    ok = station.act(q.get("do", ""), int(layer) if layer.isdigit() else None)
                else:
                    ok = url.path == "/api/mode" and station.set_mode(q.get("m", ""))
                if not ok:
                    return self._send(b"bad request", "text/plain", 400)
            self._send(json.dumps(status()).encode(), "application/json")

    httpd = ThreadingHTTPServer((host, port), H)
    threading.Thread(target=httpd.serve_forever, daemon=True, name="dashboard").start()
    return httpd
