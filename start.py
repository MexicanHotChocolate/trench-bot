"""The one thing you need to know: double-click start.bat, or run  python start.py

The first time it makes its own Python folder (.venv) and installs what the bot needs, about a minute or two. After that it asks what you want to do.
You can also say it right away:  python start.py look | bot | report | stress | past | luck FILE
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

HOME = Path(__file__).resolve().parent
PAST = HOME / "data" / "past"
A_DAY = "https://huggingface.co/datasets/pumpdatafun/pump-fun-trades-sample/tree/main/data"
MENU = {
    "look": "Look around: the whole app with recorded coins, nothing runs",
    "bot": "Start the bot and its app. Fake money, real market",
    "report": "How is the bot doing? Everything on one page",
    "stress": "Is the AI's profit real? The hard test",
    "past": "Let the AI learn from a whole past day",
    "luck": "Were my own trades good or just lucky?",
}


def python() -> Path:
    return HOME / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def works(exe: Path) -> bool:
    try:
        return subprocess.run([str(exe), "-c", ""], capture_output=True, check=False).returncode == 0
    except OSError:
        return False


def set_up() -> None:
    """Makes .venv if there is none or a broken one, and installs the requirements if they changed."""
    if not works(python()):
        print("Making a Python folder just for this project (.venv) ...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", "--clear", str(HOME / ".venv")], check=True)
    wanted = hashlib.sha256((HOME / "requirements.txt").read_bytes()).hexdigest()
    done = HOME / ".venv" / ".requirements.sha256"  # run_trench_bot.bat looks at the same file
    if not done.exists() or done.read_text(encoding="utf-8", errors="replace").strip() != wanted:
        print("Installing what the bot needs. This takes a minute or two, only the first time ...", flush=True)
        subprocess.run([str(python()), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-r", str(HOME / "requirements.txt")], check=True)
        done.write_text(wanted, encoding="utf-8")


def run(*arguments: str) -> int:
    return subprocess.run([str(python()), "-X", "utf8", *arguments], cwd=HOME, check=False).returncode


def past(ask: Callable[[str], str]) -> int:
    days = sorted(d for d in PAST.glob("*") if any(d.glob("*.parquet")))
    if not days:
        print(f"You need a day first. This one is free, 1.5 GB in four files:\n  {A_DAY}\nPut them into {PAST / '2026-10-15'} and come back.")
        return 1
    if subprocess.run([str(python()), "-c", "import pyarrow"], capture_output=True, check=False).returncode:
        if not yes(ask, "Reading it needs pyarrow (30 MB, stays in .venv). Install it?"):
            return 1
        subprocess.run([str(python()), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "pyarrow"], check=True)
    day = str(days[-1])
    if not any((days[-1] / "coins").glob("coins_*.npz")) and (failed := run("-m", "tools.past_day", day)):
        return failed
    print("Now it learns from that day and trades coins it doesn't know. That takes about 20 minutes.")
    return run("-m", "pilot.past", day)


def yes(ask: Callable[[str], str], question: str) -> bool:
    return ask(f"{question} [y/n] ").strip().lower().startswith("y")


def do(what: str, rest: list[str], ask: Callable[[str], str] = input) -> int:
    if what == "look":
        return run("-m", "tools.demo")
    if what == "bot":
        print("It hears every trade on pump.fun. That's about 0.8 GB of internet per hour, as long as it runs.")
        if not yes(ask, "Start it?"):
            return 0
        return run("-m", "ui.desktop_app") if sys.platform == "win32" else run("main.py")
    if what == "report":
        return run("-m", "tools.home_report")
    if what == "stress":
        return run("-m", "pilot.stress")
    if what == "past":
        return past(ask)
    if what == "luck":
        file = rest[0] if rest else ask("Drop your file with trades in here (CSV or JSON) and press Enter: ").strip().strip('"')
        return run("-m", "luck", file) if file else 0
    print(__doc__)
    return 2


def main(arguments: list[str], ask: Callable[[str], str] = input) -> int:
    if sys.version_info < (3, 12):  # noqa: UP036 - whoever starts this can have any version
        print("This needs Python 3.12 or newer: https://www.python.org/downloads/")
        return 1
    try:
        set_up()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Setting it up didn't work: {exc}")
        return 1
    if arguments:
        return do(arguments[0], arguments[1:], ask)
    names = list(MENU)
    while True:
        print("\nTrench Bot. Nothing in here can spend real money.\n")
        print("\n".join(f"  {n}  {MENU[name]}" for n, name in enumerate(names, 1)), "\n  q  Quit\n", sep="")
        try:
            wish = ask("What do you want to do? ").strip().lower()
        except EOFError:
            return 0
        if wish in ("q", "quit", "exit", ""):
            return 0
        name = names[int(wish) - 1] if wish.isdigit() and 1 <= int(wish) <= len(names) else wish
        if name in MENU:
            do(name, [], ask)
        else:
            print(f"Please type a number from 1 to {len(names)}, or q.")


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print()
