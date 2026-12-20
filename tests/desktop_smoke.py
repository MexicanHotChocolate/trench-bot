"""Open the real desktop window, let it load, read back what rendered, then close it.

Checks the parts a browser preview cannot: file:// loading in WebView2, the Content-Security-Policy,
and the pywebview js_api bridge to ui/desktop_api.py.

    .venv\\Scripts\\python tests\\desktop_smoke.py
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import webview  # noqa: E402

from ui.desktop_api import DesktopApi  # noqa: E402
from ui.desktop_app import INDEX  # noqa: E402

PROBE = """JSON.stringify({
  label: document.querySelector('#state-label').textContent,
  detail: document.querySelector('#state-detail').textContent,
  headline: document.querySelector('#ov-total').textContent,
  stats: document.querySelector('#ov-stats').textContent.slice(0, 160),
  leaders: document.querySelectorAll('#ov-leaders li').length,
  bots_count: document.querySelector('[data-count="bots"]').textContent,
  controls: document.querySelector('#controls').textContent,
  view: location.hash || '#overview'
})"""

result: dict[str, object] = {}


def probe(window: webview.Window) -> None:
    time.sleep(5)
    try:
        result["overview"] = json.loads(window.evaluate_js(PROBE))
        for view in ("thinking", "wallet", "terminal", "bots", "trades", "coins", "health", "costs"):
            window.evaluate_js(f"location.hash = '#{view}'")
            time.sleep(1.5)
            body = window.evaluate_js(f"document.querySelector('#view-{view}').innerText.slice(0, 220)")
            result[view] = " ".join(str(body).split())
        window.evaluate_js("document.querySelector('[data-mode=\"live\"]').click(); location.hash = '#overview'")
        time.sleep(2)
        result["live_banner"] = " ".join(str(window.evaluate_js("document.querySelector('#live-banner').innerText")).split())
        window.evaluate_js("document.querySelector('[data-mode=\"paper\"]').click()")
        time.sleep(1)
    except Exception as exc:  # report, never hang
        result["error"] = repr(exc)
    finally:
        window.destroy()


def main() -> int:
    window = webview.create_window("Trench Bot (smoke test)", url=INDEX.as_uri(), js_api=DesktopApi(), width=1380, height=880, hidden=False)
    threading.Thread(target=probe, args=(window,), daemon=True).start()
    webview.start(http_server=False, private_mode=True)
    print(json.dumps(result, indent=2))
    ok = "overview" in result and result["overview"]["label"] not in ("Connecting", "")  # type: ignore[index]
    print("DESKTOP SMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
