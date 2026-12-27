"""The skill for AI assistants: the same in both folders, every command and page in it exists, and the honest numbers come out of the test files. Called by tests/offline_checks.py."""

from __future__ import annotations

import importlib.util
import re
import shlex
from collections.abc import Callable
from pathlib import Path

import start
from tools import honest

Check = Callable[[str, bool], None]
ROOT = Path(__file__).resolve().parents[1]
FOLDERS = (".claude", ".agents")  # Claude Code reads the first one; Codex, Gemini and Antigravity read the second one


def check_skill(check: Check) -> None:
    texts = [(ROOT / folder / "skills" / "trench-bot" / "SKILL.md").read_text(encoding="utf-8") for folder in FOLDERS]
    skill = texts[0]
    check("skill: Claude gets exactly the same one as Codex, Gemini and Antigravity", texts[0] == texts[1])
    head = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n", skill)
    check("skill: its head is one that all of them can read", head is not None and head[1] == "trench-bot" and len(head[2]) <= 1024 and ": " not in head[2])  # a colon would break the YAML

    code = re.findall(r"`([^`\n]+)`", skill)
    starts = {shlex.split(c)[2] for c in code if c.startswith("python start.py ")}
    modules = {shlex.split(c.replace("-X utf8 ", ""))[2] for c in code if c.startswith(("python -m ", "python -X utf8 -m ")) and "..." not in c}
    check("skill: every command in it exists", {"train", "exam", "live"} <= starts <= {*start.MENU, "setup", "stress"} and len(modules) >= 3 and all(importlib.util.find_spec(m) for m in modules))
    pages = {c for c in code if c.endswith(".md") and "*" not in c}
    check("skill: every page it sends people to is there", len(pages) >= 6 and all((ROOT / p).is_file() for p in pages))
    check("skill: it never asks for keys, and asks before it downloads a lot", all(t in skill for t in ("Never ask for a wallet key", "0.8 GB of internet per hour", "1.5 GB", "Don't build it")))
    # The only number about profit in it is the one it warns about. Everything else has to come from the command
    check("skill: no number about profit is typed into it", re.findall(r"[+-]\d+(?:\.\d+)?%", skill) == ["+23.6%"])

    f = honest.facts()
    said = honest.answer(f, "it hasn't run yet.")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    shown = [f"{f['unseen']['average']:+.1f}%", f"{f['recorded'].mean():+.1f}%", f"{sum(f['rules']) / len(f['rules']):+.1f}%"]
    check("numbers: they're the ones from the README, and orders that never went through don't count", len(f["rules"]) == 1847 and all(n in said and n in readme for n in shown))
    check("numbers: the first words are the honest ones", said.startswith("DOES IT MAKE MONEY? No, not yet.") == (f["unseen"]["average"] < 0) and said.index(shown[0]) < said.index(shown[1]))
