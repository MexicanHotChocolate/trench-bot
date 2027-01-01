"""The one thing you need to know: double-click start.bat, or run  python start.py

The first time it makes its own Python folder (.venv) and installs what the bot needs (about 100 MB), which takes a few minutes. After that it asks what you want to do.
You can also say it right away:  python start.py look | train [AI] [--more] | exam [FILE] | live MY_BOT.py | bot | report | past | numbers
And  python start.py gap [FOLDER]  finds your Freqtrade bot and tells you why it makes less than its backtest,  setup  only installs it,  luck FILE  only asks if trades were luck, and  stress  takes my own AI apart.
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
ANOTHER = "https://pumpdata.fun/pump-fun-bulk-data/free-day"
MENU = {
    "look": "Look around: the whole app with recorded coins, nothing runs",
    "train": "Train your own AI on real launches. It takes less than a minute",
    "exam": "Is a bot, an AI or my own trading ready for real money? Take the exam",
    "live": "Let your own bot trade live, with fake money",
    "bot": "Let my 20 bots trade live with fake money, and watch them in the app",
    "report": "How are they doing? Everything on one page",
    "past": "Test my AI on a whole past day, and let it learn from it",
    "numbers": "Does my AI make money? The honest answer",
    "gap": "My Freqtrade bot makes less than its backtest. Why?",
}


def python() -> Path:
    return HOME / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def works(exe: Path, code: str = "") -> bool:
    try:
        return subprocess.run([str(exe), "-c", code], capture_output=True, check=False).returncode == 0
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
        print("Installing what the bot needs. About 100 MB, so this takes a few minutes, but only the first time ...", flush=True)
        subprocess.run([str(python()), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-r", str(HOME / "requirements.txt")], check=True)
        done.write_text(wanted, encoding="utf-8")


def run(*arguments: str) -> int:
    return subprocess.run([str(python()), "-X", "utf8", *arguments], cwd=HOME, check=False).returncode


def past(ask: Callable[[str], str]) -> int:
    days = sorted(d for d in PAST.glob("*") if any(d.rglob("*.parquet")))
    if not days:
        print(f"You need a day first. This one is free, 1.5 GB in four files:\n  {A_DAY}\nPut them into {PAST / '2026-10-15'} and come back.\n"
              f"Any other day costs an email address, the first one is free:\n  {ANOTHER}\nUnzip it into {PAST / 'YEAR-MONTH-DAY'}.")
        return 1
    if not works(python(), "import pyarrow"):
        if not yes(ask, "Reading it needs pyarrow (30 MB, stays in .venv). Install it?"):
            return 1
        subprocess.run([str(python()), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "pyarrow"], check=True)
    print(f"This is about {days[-1].name}. It takes 10 to 15 minutes. After that the bot learns from this day by itself.")
    return run("-m", "tools.new_day", str(days[-1]))


def why(rest: list[str], ask: Callable[[str], str]) -> int:
    from gap import auto

    return auto.main(rest, ask)


def answer(ask: Callable[[str], str], question: str) -> str | None:
    """None if nobody can answer, for example because another program started this one."""
    try:
        return ask(question).strip()
    except EOFError:
        print("\nNobody is here to answer, so I'm not starting anything.")
        return None


def yes(ask: Callable[[str], str], question: str) -> bool:
    return (answer(ask, f"{question} [y/n] ") or "").lower().startswith("y")


def do(what: str, rest: list[str], ask: Callable[[str], str] = input) -> int:
    if what == "setup":  # main() has done it already
        print("It's ready. Next:  python start.py numbers  or just  python start.py")
        return 0
    if what == "numbers":
        return run("-m", "tools.honest")
    if what in ("train", "exam"):
        return run("-m", "road.learn" if what == "train" else "road.exam", *rest)
    if what == "live":
        print("It hears every trade on pump.fun. That's about 0.8 GB of internet per hour, as long as it runs.")
        return run("-m", "road.live", *rest) if yes(ask, "Start it?") else 0
    if what == "gap":
        return why(rest, ask)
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
        file = rest[0] if rest else (answer(ask, "Drop your file with trades in here (CSV or JSON) and press Enter: ") or "").strip('"')
        return run("-m", "luck", file) if file else 0
    print(__doc__)
    return 2


def main(arguments: list[str], ask: Callable[[str], str] = input) -> int:
    if sys.version_info < (3, 12):  # noqa: UP036 - whoever starts this can have any version
        print("This needs Python 3.12 or newer: https://www.python.org/downloads/")
        return 1
    if arguments[:1] == ["gap"]:  # needs nothing but Python itself
        return why(arguments[1:], ask)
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
            question = {"exam": "A file with trades (CSV or JSON), a rule or an AI (.py)? Or press Enter and watch mine fail: ", "live": "Which one? A rule or an AI (.py). Press Enter for my_bots/my_ai.py: "}.get(name)
            said = answer(ask, question) if question else ""
            if said is None:
                return 0
            file = said.strip('"') or ("my_bots/my_ai.py" if name == "live" else "")
            do(name, [file] if file else [], ask)
        else:
            print(f"Please type a number from 1 to {len(names)}, or q.")


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print()
