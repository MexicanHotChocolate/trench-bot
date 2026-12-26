"""Preview the desktop app in an ordinary browser, on live data (for checking the UI; the real app is ui/desktop_app.py).

    .venv\\Scripts\\python tools\\ui_preview.py [port]      then open http://127.0.0.1:8765/

Serves ui/desktop/ and answers the app's bridge calls (window.pywebview.api.<name>(...)) with the same DesktopApi the desktop
window uses. Bound to 127.0.0.1 only. READ-ONLY by default: calls that change anything (start/stop, settings, actions, links)
are refused unless --allow-writes is given.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ui.desktop_api import DesktopApi  # noqa: E402

UI = ROOT / "ui" / "desktop"
READ_ONLY = {"status", "overview", "bots", "bot", "trades", "trade", "thinking", "decision", "coins", "health", "costs", "training",
             "training_session", "wallet", "chatter", "team", "arena", "quick_settings", "terminal", "overview_periods", "radar"}
SHIM = """
window.pywebview = { api: new Proxy({}, { get: (_t, name) => async (...args) => {
  const r = await fetch('/api/' + String(name), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(args) });
  return r.json();
} }) };
window.dispatchEvent(new Event('pywebviewready'));
"""
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
         ".png": "image/png", ".ico": "image/x-icon"}


def make_handler(api: DesktopApi, allow_writes: bool) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            name = self.path.split("?")[0].lstrip("/") or "index.html"
            if name == "__bridge.js":  # served as a file: the app's content policy allows no inline script
                return self._send(200, SHIM.encode(), TYPES[".js"])
            path = (UI / name).resolve()
            if UI.resolve() not in path.parents or not path.is_file():
                return self._send(404, b"not found", "text/plain")
            body = path.read_bytes()
            if path.name == "index.html":
                body = body.replace(b'<script src="app.js"></script>', b'<script src="__bridge.js"></script>\n<script src="app.js"></script>')
                body = body.replace(b"connect-src 'none'", b"connect-src 'self'")  # this preview only: the bridge talks over HTTP
            self._send(200, body, TYPES.get(path.suffix, "application/octet-stream"))

        def do_POST(self) -> None:  # noqa: N802
            name = self.path.removeprefix("/api/")
            args = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"[]")
            if name.startswith("_") or not hasattr(api, name) or (name not in READ_ONLY and not allow_writes):
                return self._send(200, json.dumps({"error": f"{name} is not available in the read-only preview"}).encode(), "application/json")
            try:
                result = getattr(api, name)(*args)
            except Exception as exc:  # report it the way the app would see it
                result = {"error": f"{type(exc).__name__}: {exc}"}
            self._send(200, json.dumps(result, default=str).encode(), "application/json")

    return Handler


def main() -> None:
    port = int(next((a for a in sys.argv[1:] if a.isdigit()), "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(DesktopApi(), "--allow-writes" in sys.argv))
    print(f"UI preview on http://127.0.0.1:{port}/ ({'writes allowed' if '--allow-writes' in sys.argv else 'read-only'})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
