"""Does it work on a computer that has never seen it?  python tests/stranger.py [--live]

Does what somebody does who has just downloaded this: set it up, ask if it makes money, train an AI, take the exam, open the app. It only needs Python itself.
GitHub runs it on fresh Windows, Mac and Linux machines after every push (.github/workflows/other-computers.yml). With --live two bots also
trade live for a few minutes, with fake money: the new AI, and a rule that buys nearly every launch, so that there really are trades to look at.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))


def start(*arguments: str, answers: str = "") -> str:
    print(f"\n> python start.py {' '.join(arguments)}", flush=True)
    began = time.time()
    done = subprocess.run([sys.executable, "start.py", *arguments], cwd=HOME, input=answers, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, check=False)
    print(done.stdout + done.stderr + f"({time.time() - began:.0f} s)", flush=True)
    if done.returncode:
        raise SystemExit(f"python start.py {' '.join(arguments)} ended with {done.returncode}")
    return done.stdout


def hears(said: str) -> bool:
    """Any number of launches but zero. "10 launches" ends with "0 launches" too, so the whole number counts."""
    return any(int(n.replace(",", "")) for n in re.findall(r"([\d,]+) launches and", said))


def app_opens() -> bool:
    """The whole app with recorded coins, as a page in the browser."""
    from start import python

    server = subprocess.Popen([str(python()), "-X", "utf8", "-m", "tools.demo", "--no-open"], cwd=HOME, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            time.sleep(1)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8765/", timeout=5) as page:
                    return b"Trench Bot" in page.read()
            except OSError:
                continue
        return False
    finally:
        server.terminate()


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {sys.platform}")
    start("setup")
    looks = {"the honest numbers": "DOES IT MAKE MONEY? No" in start("numbers"), "my AI fails the exam": "NOT READY FOR REAL MONEY: 1 of 6" in start("exam"),
             "a rule takes the exam": "THE EXAM: take_profit" in start("exam", "playground/rules/take_profit.py"), "a new AI learns": "Now the exam" in start("train"),
             "the new AI takes the exam": "THE EXAM: my_ai" in start("exam", "my_bots/my_ai.py"), "the menu opens and closes": "What do you want to do?" in start(answers="q\n"), "the app opens": app_opens()}
    if "--live" in sys.argv:
        said = start("live", "my_bots/my_ai.py", "--minutes", "3", answers="y\n")
        looks["it hears the market live"] = hears(said)
        start("live", "playground/rules/buy_everything.py", "--minutes", "5", answers="y\n")
        trades = HOME / "my_bots" / "buy_everything.live.csv"
        looks["a bot really buys and sells live"] = trades.exists() and len(trades.read_text(encoding="utf-8").splitlines()) > 3
        looks["its live trades can take the exam"] = trades.exists() and "THE EXAM: buy_everything.live.csv" in start("exam", "my_bots/buy_everything.live.csv", "--live")
    print("\n" + "\n".join(f"{'ok  ' if ok else 'FAIL'} {name}" for name, ok in looks.items()))
    return 0 if all(looks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
