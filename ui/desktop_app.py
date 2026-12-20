"""Trench Bot desktop app: a native window (WebView2 through pywebview) over local files. No web server, no localhost.

    pythonw ui\\desktop_app.py               # open the window; starts the bot in the background if needed
    pythonw ui\\desktop_app.py --no-autostart

The bot itself runs as its own background process (pythonw main.py --no-ui). Closing this window never
stops trading; use Stop in the sidebar for that. Opening the app starts the bot unless you stopped it
from the app last time, so a reboot or a crash does not silently end a multi-week paper run.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

if __package__ in (None, ""):  # launched as a script (shortcut / double-click): make the project importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import webview  # noqa: E402

from config import DATA_DIR  # noqa: E402
from logging_setup import setup_logging  # noqa: E402
from ui.desktop_api import USER_STOPPED_FLAG, DesktopApi  # noqa: E402

INDEX = Path(__file__).resolve().parent / "desktop" / "index.html"
TITLE = "Trench Bot"
_MUTEX_NAME = "Local\\TrenchBotDesktopApp"
_ERROR_ALREADY_EXISTS = 183


def _claim_single_instance() -> object | None:
    """Hold a named mutex for the window's lifetime; None if another window already holds it."""
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, _MUTEX_NAME)
    if kernel32.GetLastError() == _ERROR_ALREADY_EXISTS:
        return None
    return handle


def _focus_existing() -> None:
    user32 = ctypes.windll.user32
    hwnd = user32.FindWindowW(None, TITLE)
    if hwnd:
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)


def _start_guardian() -> None:
    """The crash guardian keeps the bot alive while this window is closed (it exits at once if one is already running)."""
    import subprocess

    pythonw = Path(sys.executable).with_name("pythonw.exe")
    exe = str(pythonw if pythonw.exists() else Path(sys.executable))
    root = Path(__file__).resolve().parent.parent
    subprocess.Popen([exe, str(root / "tools" / "guardian.py")], cwd=str(root), close_fds=True,
                     creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    parser = argparse.ArgumentParser(description="Trench Bot desktop app")
    parser.add_argument("--no-autostart", action="store_true", help="do not start the bot when the window opens")
    parser.add_argument("--debug", action="store_true", help="enable the WebView developer tools")
    args = parser.parse_args()
    setup_logging("desktop", "INFO", console=False)

    mutex = _claim_single_instance()
    if mutex is None:
        _focus_existing()
        return 0

    api = DesktopApi()
    if not args.no_autostart and not USER_STOPPED_FLAG.exists():
        api.control("start")  # no-op when it is already running
    _start_guardian()

    webview.create_window(
        TITLE,
        url=INDEX.as_uri(),
        js_api=api,
        width=1380,
        height=880,
        min_size=(1024, 680),
        background_color="#0f1113",
        text_select=True,
    )
    webview.start(
        http_server=False,  # local files over file://, never a localhost server
        private_mode=False,
        storage_path=str(DATA_DIR / "webview"),
        debug=args.debug,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
