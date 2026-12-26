"""python -m playground MY_RULE.py      test your rule
python -m playground --examples      all example rules in one table
python -m playground MY_RULE.py --trades      every single trade of it"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import traceback
from pathlib import Path

from playground.engine import (
    BET,
    DELAY,
    PROOF,
    SLOT_S,
    Rule,
    RuleError,
    Score,
    Trade,
    test,
)

RULES = Path(__file__).parent / "rules"
TRIED = Path("data/playground.json")  # which rules have seen the newer coins, on this PC


def load(path: Path) -> Rule:
    if not path.is_file():
        raise RuleError(f"There is no file {path}.")
    spec = importlib.util.spec_from_file_location("your_rule", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise RuleError(f"{path.name} cannot be loaded: {type(exc).__name__}: {exc}") from exc
    if not callable(getattr(module, "rule", None)):
        raise RuleError(f"{path.name} needs a function called rule(coin). Look at playground/rules for examples.")
    return module.rule


def remember(path: Path) -> int:
    """How many different rules have been tried on the newer coins, this one included. A changed rule is a new one, and the examples don't count."""
    def marked(file: Path) -> str:
        return hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]

    tried = json.loads(TRIED.read_text(encoding="utf-8")) if TRIED.exists() else []
    mark = marked(path)
    if mark not in tried and mark not in map(marked, RULES.glob("*.py")):
        tried.append(mark)
        TRIED.parent.mkdir(exist_ok=True)
        TRIED.write_text(json.dumps(tried), encoding="utf-8")
    return max(1, len(tried))


def verdict(s: Score, tried: int) -> str:
    if s.trades < 20:
        return f"Only {s.trades} trades on the newer coins, that says nothing. Loosen the rule a bit."
    if s.high < 0:
        return "It loses money, and that's not bad luck."
    need = PROOF * tried
    if s.money >= need and s.without_best > 0:
        return "PROVEN on these coins. Now it has to work on coins from another day. Open an issue, I want to see this."
    if s.average <= 0:
        return "It loses money on average."
    luck = " Without its best trade it would have lost." if s.without_best <= 0 else ""
    return f"It made money, but that can still be luck.{luck} Gamblers betting on it turned 1 into {s.money:.1f}, and proof takes {need:.0f}."


def line(name: str, s: Score) -> str:
    return f"{name:28}{s.coins:>7}{s.trades:>8}{s.won:>7.0%}{s.average:>+10.1f}%{s.typical:>+9.1f}%{s.total:>+9.2f} SOL" if s.trades else f"{name:28}{s.coins:>7}{0:>8}"


HEAD = f"{'':28}{'coins':>7}{'trades':>8}{'won':>7}{'average':>11}{'typical':>10}{'together':>13}"


def report(name: str, old: Score, new: Score, tried: int) -> str:
    text = [f"{name}: {BET} SOL a trade, all fees, every order {DELAY * SLOT_S:.1f} seconds late", "", HEAD, line("older coins (to try things)", old), line("newer coins (the test)", new), ""]
    if new.trades:
        text.append(f"On the newer coins: 95% range {new.low:+.1f}% to {new.high:+.1f}%, without the best trade {new.without_best:+.1f}%, {new.crashed} times still in when one person crashed the coin.")
    text.append(verdict(new, tried))
    if tried > 1:
        text.append(f"You have tried {tried} rules on the newer coins. With enough tries one always looks good, so the proof gets harder every time.")
    return "\n".join(text)


def listed(trades: list[Trade]) -> str:
    rows = [f"{'coin':>6}{'bought at':>12}{'sold at':>10}{'result':>10}"]
    return "\n".join(rows + [f"{t.coin:>6}{t.bought:>10.1f} s{t.sold:>8.1f} s{t.result:>+9.1f}%{'   crashed' if t.crashed else ''}" for t in trades])


def main(arguments: list[str]) -> int:
    files = [a for a in arguments if not a.startswith("--")]
    try:
        if "--examples" in arguments:
            print(HEAD)
            for path in sorted(RULES.glob("*.py")):
                print(line(path.stem, test(load(path))[1]), flush=True)
            print("\nOnly the newer coins, which is the test. Nobody has beaten them yet.")
            return 0
        if len(files) != 1:
            print(__doc__)
            return 2
        path = Path(files[0])
        rule = load(path)
        try:
            old, new, trades = test(rule)
        except RuleError:
            raise
        except Exception as exc:
            where = next((f for f in reversed(traceback.extract_tb(exc.__traceback__)) if Path(f.filename).resolve() == path.resolve()), None)
            raise RuleError(f"Your rule stopped with {type(exc).__name__}: {exc}" + (f"\n  line {where.lineno}: {where.line}" if where else "")) from exc
    except RuleError as exc:
        print(exc)
        return 1
    if "--trades" in arguments:
        print(listed(trades) + "\n")
    print(report(path.name, old, new, remember(path) if new.trades else 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
