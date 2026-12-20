"""Crash guardian: keeps the bot running for weeks without anyone watching.

Every 30 seconds: if the bot is not running and you did not stop it (no data/stopped_by_user.flag), start it again
in the background. The supervisor already restarts single crashed processes; this covers the supervisor itself
dying, Windows killing it, or a reboot (a Startup-folder shortcut launches this at login). After a restart it leaves
data/recovered.json, which the trainer turns into a line in the Thinking log. If starts keep failing it backs off.

    .venv\\Scripts\\pythonw tools\\guardian.py      (Stop from the app is respected; delete the Startup shortcut to remove it)
"""

from __future__ import annotations

import ctypes
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psutil  # noqa: E402

from config import DATA_DIR, PROJECT_ROOT  # noqa: E402
from ipc.status_file import RUNTIME_FILE, read_json  # noqa: E402
from logging_setup import setup_logging  # noqa: E402

USER_STOPPED = DATA_DIR / "stopped_by_user.flag"
RECOVERED = DATA_DIR / "recovered.json"
logger = logging.getLogger("trench.guardian")


def bot_running() -> bool:
    runtime = read_json(RUNTIME_FILE)
    if not runtime:
        return False
    pid = int(runtime.get("pid", 0))
    try:
        return bool(pid) and psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower()
    except psutil.Error:
        return False


def start_bot() -> None:
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    exe = str(pythonw if pythonw.exists() else Path(sys.executable))
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    subprocess.Popen([exe, str(PROJECT_ROOT / "main.py"), "--no-ui"], cwd=str(PROJECT_ROOT), creationflags=flags, close_fds=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    setup_logging("guardian", "INFO", console=False)
    handle = ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\TrenchBotGuardian")
    if ctypes.windll.kernel32.GetLastError() == 183:
        return 0  # already guarding
    logger.info("Guardian started")
    restarts: list[float] = []
    while True:
        try:
            if not USER_STOPPED.exists() and not bot_running():
                time.sleep(10)  # let a restart already in progress finish before judging
                if not USER_STOPPED.exists() and not bot_running():
                    now = time.time()
                    restarts = [t for t in restarts if now - t < 1800]
                    if len(restarts) >= 5:
                        logger.error("Bot failed to stay up 5 times in 30 minutes; waiting 10 minutes before trying again. See logs/supervisor.log")
                        time.sleep(600)
                        restarts.clear()
                        continue
                    logger.warning("Bot was not running and was not stopped by you: restarting it")
                    RECOVERED.write_text(json.dumps({"ts": now, "reason": "the bot was not running and had not been stopped from the app"}), encoding="utf-8")
                    start_bot()
                    restarts.append(now)
        except Exception:
            logger.exception("guardian check failed")
        time.sleep(30)
    del handle


if __name__ == "__main__":
    sys.exit(main())
