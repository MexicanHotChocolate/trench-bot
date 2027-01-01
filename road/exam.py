"""The exam. Every bot takes the same one before it gets near real money: a rule, an AI you trained, any other bot, or you.

    python start.py exam MY_RULE.py          a rule for the playground, or an AI from  python start.py train
    python start.py exam MY_TRADES.csv       the trades of any bot or backtest, or the ones you made by hand
    python start.py exam MY_TRADES.csv --live     they weren't a backtest: every one was made live, on paper or for real
    python start.py exam                     my own AI. It fails
    python start.py exam --all               everybody who has taken it so far

--more: it also has to win on a whole second day, October 15 (one download of 15 MB, takes a minute or two). For rules, and for AIs that haven't learned that day.
--tried 30: you tried 30 versions before this one. With enough tries one always looks good, so the fifth gate gets harder.

Six gates. A backtest can pass five of them at most, because the last one is the only place where nobody can cheat, not even by accident.
Nothing in here sends a real transaction or needs a key. Passing is no advice and no promise, it only means that the usual ways to fool yourself are ruled out.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from luck.engine import PROOF, CantRead, Trades, decisions as group_decisions, gamblers, read
from playground import engine
from playground.__main__ import RULES, load, remember

ROOT = Path(__file__).resolve().parents[1]
BOTS = Path(__file__).parent / "bots"
ENOUGH, LUCKY, WORSE, LATE, DAYS = 50, 3, 2.0, 5, 14
# trades it takes, best trades that get taken away, points that every trade gets worse on a bad day, blocks an order needs then (1.1 s), days of live trading
LATER = "Still wins in the later half"  # what the second gate is called for a list of trades: nobody knows which of them were unseen
GATES = ("Enough trades", "Wins on coins it has never seen", f"Still wins without its best {LUCKY}", "Survives a bad day", "Can't be luck", "Did it live")


@dataclass(frozen=True)
class Gate:
    name: str
    passed: bool | None  # None: nobody can know that from this
    seen: str


@dataclass(frozen=True)
class Card:
    who: str
    gates: tuple[Gate, ...]
    average: float
    trades: int

    @property
    def passed(self) -> int:
        return sum(g.passed is True for g in self.gates)

    @property
    def ready(self) -> bool:
        return self.passed == len(GATES)


def grade(who: str, unseen: Sequence[float], bad_day: Sequence[float], money: float, tried: int = 1, live_days: int | None = None, where: str = "", decisions: int | None = None) -> Card:
    """``unseen``: the result of every trade in % that counts. ``bad_day``: the same with late orders and worse prices. ``money``: what the gamblers have made
    of 1 (luck/engine.py). ``live_days``: on how many different days they were made live, None for a backtest."""
    r, bad = np.asarray(unseen, float), np.asarray(bad_day, float)
    n, average = len(r), float(np.mean(r)) if len(r) else 0.0
    rest = float(np.sort(r)[:-LUCKY].mean()) if n > LUCKY else 0.0
    worse, goal = float(bad.mean()) if len(bad) else 0.0, PROOF * max(1, tried)
    some, count = n > 0, n if decisions is None else decisions
    gate1 = f"{count:,} {'decision' if count == 1 else 'decisions'} out of {n:,} trades (it takes {ENOUGH})" if count < n else f"{n:,} (it takes {ENOUGH})"
    return Card(who, (
        Gate(GATES[0], count >= ENOUGH, gate1),
        Gate(GATES[1], some and average > 0, f"{average:+.1f}% per trade{where}" if some else "no trades"),
        Gate(GATES[2], some and rest > 0, f"{rest:+.1f}%" if n > LUCKY else "not enough trades"),
        Gate(GATES[3], some and worse > 0, f"{worse:+.1f}% with late orders and worse prices" if some else "no trades"),
        Gate(GATES[4], money >= goal and average > 0, f"a gambler made {money:,.1f} out of 1 (it takes {goal:,.0f})"),
        Gate(GATES[5], None if live_days is None else live_days >= DAYS and n >= ENOUGH, "a backtest can't show that" if live_days is None else f"on {live_days} different day{'s' if live_days != 1 else ''} (it takes {DAYS})")), average, n)


def of_rule(path: Path, tried: int | None = None, second_day: Iterable[dict[str, Any]] = ()) -> Card:
    """Plays the newer launches, which nobody may learn from, twice: with normal orders and on a bad day. If there is a ``second_day`` it has to win on that one too."""
    from road.learn import is_ai, player

    if is_ai(path):
        play = player(path)
    else:
        rule = load(path)
        play = lambda record, delay: engine.play(rule, record, delay)  # noqa: E731
    newer = [c for c in engine.recordings() if c["start"] >= engine.NEWER]
    if tried is None:  # the examples don't count, also not if somebody copied one
        same = lambda p: p.read_bytes().replace(b"\r\n", b"\n")  # noqa: E731
        tried = 1 if any(same(path) == same(p) for p in [*RULES.glob("*.py"), *BOTS.glob("*.py")]) else None
    good, late = ([t for c in newer if (t := play(c, delay)) is not None] for delay in (engine.DELAY, LATE))
    card = grade(path.stem, [t.result for t in good], [t.result - WORSE for t in late], engine.gamblers(good), (remember(path) if good else 1) if tried is None else tried, None, f" on {len(newer)} launches")
    other = [t.result for c in second_day if (t := play(c, engine.DELAY)) is not None]
    if not other:
        return card
    seen = Gate(GATES[1], bool(card.average > 0 and np.mean(other) > 0), f"{card.gates[1].seen}, and {np.mean(other):+.1f}% on another day ({len(other):,} trades)")
    return Card(card.who, (card.gates[0], seen, *card.gates[2:]), card.average, card.trades)


def of_trades(who: str, t: Trades, tried: int = 1, live: bool = False, most: float = 100.0) -> Card:
    """``most``: what one trade can lose at most, in % of its stake (a stop that really holds). luck/engine.js does exactly the same on the website, a test compares
    them. The later half has to win as well: nobody can say here which trades were used to build the strategy, but usually it's the older ones."""
    r = t.result
    later = r[len(r) // 2:]
    bets = r * (100 / most)
    if t.one_time:
        grouped = group_decisions(bets, t.opened)
        seq = np.arange(len(grouped), dtype=float)
        money, count = gamblers(grouped, seq, seq), len(grouped)
    else:
        money, count = gamblers(bets, t.opened, t.closed), len(r)
    card = grade(who, r, r - WORSE, money, tried, (len(set((t.opened // 86_400).tolist())) if t.timed else 0) if live else None, decisions=count)
    half = Gate(LATER, bool(r.mean() > 0 and later.mean() > 0), f"{r.mean():+.1f}% per trade, {later.mean():+.1f}% in the later half")
    return Card(who, (card.gates[0], half, *card.gates[2:]), card.average, card.trades)


def of_mine() -> Card:
    """The AI pilot, on the day it had never seen (pilot/october.json)."""
    unseen = json.loads((ROOT / "pilot" / "october.json").read_text(encoding="utf-8"))["the version that ships"]
    r = np.array(unseen["results"], float)
    at = np.arange(len(r), dtype=float)
    return grade("the AI pilot", r, r - WORSE, gamblers(r, at, at), 1, None, f" on {unseen['coins']:,} launches of October 15")


NEXT = (
    "Let it trade more often, or for longer. With so few trades even a coin flip looks like a genius.",
    "It doesn't make money yet, after all fees. Change what it looks at:  python start.py train",
    "A few lucky trades carry everything. That can happen again, or never. Find out what those trades have in common before you trust it.",
    "It only works if every order is fast and every price is perfect. Real ones aren't. It needs a bigger edge, or it has to hold longer.",
    "It looks good, and it can still be luck. More trades decide that, not more tuning.",
    f"Now it has to do the same live, with fake money, on {DAYS} different days:  python start.py live MY_BOT.py")

LOST_IT = "It doesn't make money, or it stopped making any. Find out what has changed before you put more into it."  # the second one for a list of trades


def tell(card: Card) -> str:
    lines = [f"THE EXAM: {card.who}", ""]
    lines += [f"  {'pass' if g.passed else ' -  ' if g.passed is None else 'FAIL'}  {n}. {g.name:{max(len(x.name) for x in card.gates)}}  {g.seen}" for n, g in enumerate(card.gates, 1)]
    lines.append("")
    if card.ready:
        return "\n".join([*lines, "6 of 6. You're the first one I know of. Please open an issue and show me: https://github.com/MexicanHotChocolate/trench-bot/issues",
                          "It means that nothing in here could prove you wrong. It doesn't mean that you'll win tomorrow. What you do with your money is up to you."])
    stopped = next(k for k, g in enumerate(card.gates) if not g.passed)
    advice = LOST_IT if stopped == 1 and card.gates[1].name == LATER else NEXT[stopped]
    return "\n".join([*lines, f"NOT READY FOR REAL MONEY: {card.passed} of {len(GATES)}", f"Next: {advice}"])


def table(cards: Sequence[Card]) -> str:
    """The best one first. Whoever passed as many gates as somebody else is sorted by the average."""
    best = sorted(cards, key=lambda c: (-c.passed, -c.average))
    return "\n".join(["| Who | Gates | Average per trade | Trades |", "|---|---|---|---|", *(f"| {c.who} | {c.passed} of {len(GATES)} | {c.average:+.1f}% | {c.trades:,} |" for c in best)])


def everybody(say: Callable[[str], None] = lambda _: None) -> list[Card]:
    cards = [of_mine()]
    for path in [*sorted(BOTS.glob("*.py")), *sorted(RULES.glob("*.py"))]:
        say(path.stem)
        cards.append(of_rule(path, tried=1))
    mine = read((ROOT / "results" / "paper_trades.csv").read_text(encoding="utf-8"))
    real = np.array([r > -99.9 for r in mine.result])  # an order that never went through is no trade
    kept = Trades(mine.result[real], mine.opened[real], mine.closed[real], [w for w, k in zip(mine.what, real, strict=True) if k], [w for w, k in zip(mine.who, real, strict=True) if k], mine.notes, mine.timed, mine.one_time)
    return [*cards, of_trades("my 20 bots with rules, live on paper", kept, live=True)]


def main(arguments: list[str] | None = None) -> int:
    ask = argparse.ArgumentParser(prog="python start.py exam", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("file", type=Path, nargs="?")
    ask.add_argument("--live", action="store_true", help="these trades were made live, on paper or for real")
    ask.add_argument("--more", action="store_true", help="it also has to win on a second day")
    ask.add_argument("--tried", type=int, help="how many versions you tried, this one included")
    ask.add_argument("--most", type=float, default=100.0, help="what one trade can lose at most, in %% of its stake, if a stop really holds")
    ask.add_argument("--stake", type=float, help="what went into every trade, if the file doesn't say it")
    ask.add_argument("--all", action="store_true", help="everybody who has taken it so far")
    a = ask.parse_args(arguments)
    try:
        if a.all:
            print(table(everybody(lambda name: print(f"{name} ...", file=sys.stderr, flush=True))))
        elif a.file is None:
            print(tell(of_mine()))
        elif a.file.suffix == ".py":
            day: Iterable[dict[str, Any]] = ()
            if a.more:
                from road import learn, more

                if learn.is_ai(a.file) and learn.trained(a.file).exists() and learn.learned_more(a.file):
                    print("It has already learned that day, so it can't be the test. This is the exam without it.\n")
                elif more.ask():
                    day = more.launches()
            print(tell(of_rule(a.file, a.tried, day)))
        else:
            print(tell(of_trades(a.file.name, read(a.file.read_text(encoding="utf-8-sig"), a.stake), a.tried or 1, a.live, a.most)))
    except (CantRead, engine.RuleError) as exc:
        print(exc)
        return 1
    except FileNotFoundError:
        print(f"There is no file {a.file}. Is the name right?")
        return 1
    except (OSError, UnicodeDecodeError, EOFError) as exc:
        print(f"That didn't work ({a.file}): {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
