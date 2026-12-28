"""Is a trading record real or luck? Takes any list of trades. engine.js does exactly the same in the browser, a test compares them.

The proof: a gambler starts with 1 and follows the trades. When a trade opens they bet a fixed share of their free money on it, when it closes they get it
back plus or minus the result. If the trades have no edge, this money can't be expected to grow, whatever the results look like and however much the trades
hang together (many bots in the same coin, or all coins falling at once). So the chance that it ever gets to 100 is at most 1 in 100 (Ville's inequality).
Only money that is free counts, so nothing is won before a trade is closed.

The only assumption: how much one trade can lose at most. That's the whole stake if you don't say anything. With a stop that really holds at 5% the gambler can
bet 20 times as much, and small edges get proven a lot faster. A usual t-test or Sharpe ratio assumes more than that, for example that trades don't hang together.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

BETS, PROOF = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5), 100.0  # like the bot's own proof in trainer/paper_ledger.py
DRAWS, SEED = 1000, 7
SHARES = (0.01, 0.05, 0.1, 0.25)  # of the whole account in one trade
LEAST = 20
WINDOW = 3600  # seconds: with only one time per trade we don't know which were open together, so trades within an hour of the one before count as one decision

NAMES = {  # what other programs call their columns, the best one first
    "percent": ("roi_pct", "profit_pct", "pnl_pct", "return_pct", "net_pnl_%", "profit_%", "pnl_%", "return_%", "roi_%", "net_p&l_%", "p&l_%", "gain_%", "change_%", "roi", "profit_percent", "return_percent", "percent"),
    "ratio": ("profit_ratio", "return_ratio", "pnl_ratio", "returnpct", "return"),
    "profit": ("pnl_sol", "net_pnl", "realized_pnl", "profit_abs", "net_profit", "pnl", "p&l", "profit_loss", "net_p&l_usd", "profit_usd", "pnl_usd", "profit_usdt", "profit"),
    "stake": ("spent_sol", "stake_amount", "stake", "spent", "invested", "cost", "amount_in", "buy_amount", "size_usd", "notional", "position_size_value", "position_size"),
    "opened": ("opened_at", "open_date", "entry_time", "entry_date", "open_time", "entrytime", "entry_timestamp", "opened", "buy_time", "date/time", "date_and_time", "date", "time", "timestamp"),
    "closed": ("closed_at", "close_date", "exit_time", "exit_date", "close_time", "exittime", "exit_timestamp", "closed", "sell_time"),
    "what": ("coin", "pair", "symbol", "mint", "token", "ticker", "asset", "market", "instrument"),
    "who": ("bot", "strategy", "strategy_name", "enter_tag", "system", "trader"),
    "number": ("trade_#", "trade_number", "trade_no"),
}


class CantRead(Exception):
    """Said to the user as it is."""


@dataclass
class Trades:
    result: np.ndarray  # in % of the stake
    opened: np.ndarray  # seconds, or just the place in the list if there are no times
    closed: np.ndarray
    what: list[str]
    who: list[str]
    notes: list[str] = field(default_factory=list)  # how the file was read
    timed: bool = True
    one_time: bool = False  # only one time per trade was given, so close trades count as one decision


def _name(text: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[\s().-]+", "_", text.strip().lower())).strip("_")


def _number(text: Any) -> float:
    """A number as programs write it: 1,234.5 or $-3.2 or (12%) for a loss."""
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip().replace("\u2212", "-")
    minus = s.startswith("(") and s.endswith(")")
    s = re.sub(r"[^0-9.,eE+-]", "", s)
    if "," in s and s.rfind(".") > s.rfind(","):
        s = s.replace(",", "")  # 1,234.5
    elif "," in s:
        s = s.replace(",", "") if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+", s) else s.replace(".", "").replace(",", ".")  # 1,234 or 1.234,5
    try:
        value = float(s)
    except ValueError:
        return math.nan
    return -value if minus else value


def _moment(text: Any) -> float:
    s = str(text).strip()
    if re.fullmatch(r"\d{9,}(\.\d+)?", s):
        t = float(s)
        while t > 1e11:  # milliseconds, microseconds or nanoseconds
            t /= 1000
        return t
    m = re.match(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T ]+(\d{1,2}):(\d{2})(?::(\d{2})(\.\d+)?)?)?\s*(Z|[+-]\d{2}:?\d{2})?", s)
    if not m:
        return math.nan
    try:
        t = datetime(int(m[1]), int(m[2]), int(m[3]), int(m[4] or 0), int(m[5] or 0), int(m[6] or 0), tzinfo=UTC).timestamp() + float(m[7] or 0)
    except ValueError:
        return math.nan
    zone = (m[8] or "Z").replace(":", "")
    return t if zone == "Z" else t - (1 if zone[0] == "+" else -1) * (int(zone[1:3]) * 3600 + int(zone[3:5]) * 60)


def _table(text: str) -> list[dict[str, Any]]:
    text = text.lstrip("\ufeff").strip()
    if not text:
        raise CantRead("That file is empty.")
    if text[0] in "[{":
        try:
            found = json.loads(text)
        except ValueError as exc:
            raise CantRead("That looks like JSON, but it's broken.") from exc
        if isinstance(found, dict) and isinstance(found.get("strategy"), dict):  # a Freqtrade backtest
            found = [t for s in found["strategy"].values() for t in s.get("trades", [])]
        elif isinstance(found, dict):
            found = found.get("trades")
        if not isinstance(found, list) or not all(isinstance(r, dict) for r in found):
            raise CantRead("I found no list of trades in that JSON.")
        return [{_name(str(k)): v for k, v in r.items()} for r in found]
    first = text.split("\n", 1)[0]
    mark = max(",;\t", key=first.count)
    rows = list(csv.reader(io.StringIO(text), delimiter=mark))
    head = [_name(c) for c in rows[0]]
    return [dict(zip(head, r, strict=False)) for r in rows[1:] if any(c.strip() for c in r)]


def read(text: str, stake: float | None = None) -> Trades:
    """The trades of a CSV or JSON file, oldest first. ``stake``: what went into every trade, if the file only has the profit."""
    rows = _table(text)
    if not rows:
        raise CantRead("There are no trades in that file.")
    has = {k for r in rows for k in r}
    column = {kind: next((n for n in names if n in has), None) for kind, names in NAMES.items()}
    notes: list[str] = []
    if column["number"] and "type" in has:  # TradingView writes two rows for every trade
        last: dict[str, dict[str, Any]] = {}
        for r in rows:
            number, entry = str(r[column["number"]]), "entry" in str(r.get("type", "")).lower()
            trade = last.setdefault(number, {})
            trade.update({"closed_at" if not entry else "opened_at": r.get(column["opened"] or "")})
            if not entry:
                trade.update({k: v for k, v in r.items() if k != column["opened"]})
        rows = [t for t in last.values() if column["number"] in t]
        column["opened"], column["closed"] = "opened_at", "closed_at"
        notes.append("two rows per trade, like TradingView writes them")
    profit, spent = column["profit"], column["stake"]
    if profit and (spent or stake):
        results = [100 * _number(r.get(profit)) / s if (s := abs(_number(r.get(spent)) if spent else float(stake or 0))) > 0 else math.nan for r in rows]
        notes.append(f"result = {profit} / {spent or f'{stake:g} per trade'}")
    elif column["percent"]:
        results = [_number(r.get(column["percent"])) for r in rows]
        notes.append(f"result = {column['percent']}, in percent")
        if len(rows) >= LEAST and max((abs(r) for r in results if math.isfinite(r)), default=9) <= 1:
            notes.append("every result is below 1%. If 0.05 means 5% in your file, call that column profit_ratio")
    elif column["ratio"]:
        results = [100 * _number(r.get(column["ratio"])) for r in rows]
        notes.append(f"result = {column['ratio']}, where 0.05 means 5%")
    elif profit:
        raise CantRead(f"I found the profit ({profit}), but not how much went into each trade. Tell me the stake, or add a column called stake.")
    else:
        raise CantRead(f"I can't find the results. I need a column like roi_pct, or profit and stake. Yours are: {', '.join(sorted(has)[:12])}")
    good = [i for i, r in enumerate(results) if math.isfinite(r)]
    if len(good) < len(rows):
        notes.append(f"{len(rows) - len(good)} rows without a result are left out")
    if not good:
        raise CantRead("None of the rows has a result I can read.")
    opened = [_moment(rows[i].get(column["opened"])) if column["opened"] else math.nan for i in good]
    closed = [_moment(rows[i].get(column["closed"])) if column["closed"] else math.nan for i in good]
    either = [o if math.isfinite(o) else c for o, c in zip(opened, closed, strict=True)]
    timed = all(math.isfinite(t) for t in either)
    one_time = False
    if timed:
        begin = np.array(either)
        end = np.array([c if math.isfinite(c) and c >= o else o for o, c in zip(either, closed, strict=True)])
        one_time = not any(math.isfinite(o) and math.isfinite(c) for o, c in zip(opened, closed, strict=True))
    else:
        begin = end = np.arange(len(good), dtype=float)
        notes.append("no times I can read, so I take the trades in the order of the file, one after the other")
    order = np.argsort(begin, kind="stable")
    ordered_result = np.array([results[good[i]] for i in order])
    ordered_begin = begin[order]
    if one_time:
        n_groups = len(decisions(ordered_result, ordered_begin))
        n_trades = len(ordered_result)
        notes.append(f"only one time per trade, so trades within an hour of each other count as one decision ({n_groups:,} {'decision' if n_groups == 1 else 'decisions'} out of {n_trades:,} {'trade' if n_trades == 1 else 'trades'}). Give me the opening and the closing time and I can be exact")
    name = lambda kind, other: [str(rows[good[i]].get(column[kind]) or other) if column[kind] else other for i in order]  # noqa: E731
    return Trades(ordered_result, ordered_begin, end[order], name("what", ""), name("who", "all"), notes, timed, one_time)


def decisions(result: Sequence[float], opened: Sequence[float]) -> np.ndarray:
    """Group sorted trades where a new decision starts more than WINDOW seconds after the last trade, returning each group's average result."""
    if len(result) == 0:
        return np.array([], dtype=float)
    out: list[float] = []
    total, count = float(result[0]), 1
    for i in range(1, len(result)):
        if float(opened[i]) - float(opened[i - 1]) > WINDOW:
            out.append(total / count)
            total, count = float(result[i]), 1
        else:
            total += float(result[i])
            count += 1
    out.append(total / count)
    return np.array(out, dtype=float)


def _gamble(bets: np.ndarray, opened: np.ndarray, closed: np.ndarray, one_time: bool) -> tuple[np.ndarray, float]:
    if one_time:
        grouped = decisions(bets, opened)
        seq = np.arange(len(grouped), dtype=float)
        return grouped, gamblers(grouped, seq, seq)
    return bets, gamblers(bets, opened, closed)


def follow(result: Sequence[float], opened: Sequence[float], closed: Sequence[float]) -> tuple[float, float, float]:
    """Gamblers who start with 1 and bet on every trade: (free money at the end, the most free money they ever had, all of it at the end with open trades
    counted as what went in). ``closed`` is infinite for a trade that is still open. Within a second the old trades end first, then the new ones begin. So
    trades that begin in the same second are always open together, and nobody can use the result of one for the next."""
    n = len(result)
    events = sorted([(closed[i], 1 if closed[i] > opened[i] else 3, i) for i in range(n) if closed[i] < math.inf] + [(opened[i], 2, i) for i in range(n)])
    free, stakes, best = [1.0] * len(BETS), {}, 1.0
    for _, kind, i in events:
        if kind == 2:
            stakes[i] = [bet * f for bet, f in zip(BETS, free, strict=True)]
            free = [f - s for f, s in zip(free, stakes[i], strict=True)]
        else:
            back = 1 + float(result[i]) / 100
            free = [min(1e18, f + s * back) for f, s in zip(free, stakes.pop(i), strict=True)]
            best = max(best, sum(free) / len(free))
    now = sum(free) / len(free)
    return now, best, now + sum(map(sum, stakes.values())) / len(free)


def gamblers(result: Sequence[float], opened: Sequence[float], closed: Sequence[float]) -> float:
    return follow(result, opened, closed)[0]


def noise(count: int, seed: int = SEED) -> np.ndarray:
    """The same "random" numbers as in the browser (mulberry32)."""
    with np.errstate(over="ignore"):
        a = np.uint32(seed) + np.arange(1, count + 1, dtype=np.uint32) * np.uint32(0x6D2B79F5)
        t = (a ^ (a >> np.uint32(15))) * (a | np.uint32(1))
        t ^= t + (t ^ (t >> np.uint32(7))) * (t | np.uint32(61))
        return (t ^ (t >> np.uint32(14))).astype(np.float64) / 4294967296.0


def futures(result: np.ndarray) -> list[dict[str, float]]:
    """If the next trades are drawn from these: what an account becomes that puts this share of itself into every one, and how often it is cut in half."""
    n = min(len(result), 1000)
    drawn = result[(noise(DRAWS * n) * len(result)).astype(np.int64)].reshape(DRAWS, n) / 100
    out = []
    for share in SHARES:
        path = np.cumsum(np.log(np.maximum(1e-9, 1 + share * drawn)), 1)
        out.append({"share": share, "typical": float(100 * (math.exp(np.sort(path[:, -1])[DRAWS // 2]) - 1)), "halved": float((path.min(1) <= math.log(0.5)).mean())})
    return out


def still_needed(result: np.ndarray, proof: float = PROOF) -> int | None:
    """How many more trades like these until it's proof. None if they never get there."""
    goal, best = math.log(proof * len(BETS)), math.inf
    for bet in BETS:
        logs = np.log(np.maximum(1e-9, 1 + bet * result / 100))
        if logs.sum() > 1e-9:
            best = min(best, max(0.0, goal - float(logs.sum())) / float(logs.mean()))
    return math.ceil(best) if math.isfinite(best) else None


def _spread(result: np.ndarray, groups: Sequence[str]) -> float:
    """The standard error of the average, where trades in the same coin count as one group (if there are enough coins for that)."""
    if len(set(groups)) < LEAST:
        groups = [str(i) for i in range(len(result))]
    sums: dict[str, float] = {}
    for g, r in zip(groups, (result - result.mean()).tolist(), strict=True):
        sums[g] = sums.get(g, 0.0) + r
    k = len(sums)
    return math.sqrt(sum(s * s for s in sums.values()) * k / max(1, k - 1)) / len(result)


def odd(t: Trades) -> list[str]:
    """Things in a record that usually mean that something is wrong with it."""
    r, n, found = t.result, len(t.result), []
    if n < LEAST:
        return found
    won = float((r > 0).mean())
    if not (r < 0).any():
        found.append("Not a single trade lost. Nobody trades like that, so the losing ones are probably still open or missing.")
    elif won > 0.9:
        found.append(f"{100 * won:.0f}% of the trades won. That often means that losing trades are kept open and aren't in the list, or that the test could see the future.")
    if t.timed and (t.closed > t.opened).any():
        instant = int(((t.closed == t.opened) & (r > 0)).sum())
        if instant >= 0.1 * n:
            found.append(f"{instant} winning trades were opened and closed in the same second. A real order needs time.")
    copies = n - len(set(zip(t.opened.tolist(), t.closed.tolist(), t.what, t.who, r.tolist(), strict=True)))
    if t.timed and copies >= 3:
        found.append(f"{copies} trades are in there twice.")
    if len(np.unique(r)) <= 2 and n >= 50:
        found.append("There are only two different results. Real orders never fill at exactly the same price every time, so costs and slippage are probably missing.")
    return found


def judge(t: Trades, tried: int = 1, most: float = 100.0) -> dict[str, Any]:
    """Everything the page and the command show. ``tried``: how many versions of the strategy there were, this one included. ``most``: what one trade can lose
    at most, in % of its stake. It has to be known before, like a stop, and not read off the results."""
    r, n, tried = t.result, len(t.result), max(1, int(tried))
    if not most > 0 or r.min() < -most * 1.000001:
        raise CantRead(f"One trade lost {-r.min():.1f}%, so a trade can lose more than {most:g}%. Tell me the most it can lose (with leverage that's more than 100%).")
    bets = r * (100 / most)  # what the gamblers bet on: the result as a share of the most they can lose
    average, error = float(r.mean()), _spread(r, t.what)
    best = np.sort(r)[::-1]
    left = np.cumsum(best[::-1])[::-1]  # what is left without the best 0, 1, 2 ... trades
    few = next((k for k in range(1, max(3, n // 20) + 1) if k < n and left[k] <= 0), None) if average > 0 else None
    grouped_bets, money = _gamble(bets, t.opened, t.closed, t.one_time)
    n_decisions = len(grouped_bets)
    goal = PROOF * tried
    half = n // 2
    who: dict[str, list[int]] = {}
    for i, w in enumerate(t.who):
        who.setdefault(w, []).append(i)
    each = []
    for w, at in who.items():
        own = np.array(at)
        each.append({"name": w, "trades": len(at), "average": float(r[own].mean()), "money": _gamble(bets[own], t.opened[own], t.closed[own], t.one_time)[1] if len(who) > 1 else money})
    each.sort(key=lambda e: (e["trades"] < LEAST, -math.floor(e["money"] * 1e9 + 0.5), e["name"]))  # two lucky trades don't make the best bot
    if n_decisions < LEAST:
        verdict = "few"
    elif average <= 0:
        verdict = "loses"
    elif money >= goal:
        verdict = "real"
    elif money * 5 >= goal:
        verdict = "close"
    else:
        verdict = "luck"
    return {"verdict": verdict, "trades": n, "decisions": n_decisions, "things": len(set(t.what)), "won": float((r > 0).mean()), "average": average, "low": average - 1.96 * error, "high": average + 1.96 * error, "typical": float(np.sort(r)[n // 2]),
            "best": float(best[0]), "worst": float(best[-1]), "without_best": float(left[1] / (n - 1)) if n > 1 else 0.0, "few": few, "first_half": float(r[:half].mean()) if half else average, "second_half": float(r[half:].mean()),
            "money": money, "goal": goal, "tried": tried, "most": float(most), "needed": still_needed(grouped_bets, goal) if average > 0 else None, "futures": futures(r), "who": each, "odd": odd(t), "notes": t.notes}


def words(j: dict[str, Any]) -> tuple[str, str]:
    """(the answer, why)"""
    chance = j["money"] / j["tried"]  # every try is another chance to get lucky
    many = f" after {j['tried']} tries" if j["tried"] > 1 else ""
    if j["verdict"] == "few":
        if j["decisions"] < j["trades"]:
            return "Too few trades", f"{j['decisions']:,} {'decision' if j['decisions'] == 1 else 'decisions'} out of {j['trades']:,} trades {'says' if j['decisions'] == 1 else 'say'} nothing, good or bad. Come back with at least {LEAST}, better a few hundred."
        return "Too few trades", f"{j['trades']} trades say nothing, good or bad. Come back with at least {LEAST}, better a few hundred."
    if j["verdict"] == "loses":
        return "It loses money", f"{j['average']:+.1f}% per trade on average." + (" It could still be bad luck, the range goes above zero." if j["high"] > 0 else " And that's no bad luck, the whole range is below zero.")
    if j["verdict"] == "real":
        return "That's not luck", f"Without a real edge you'd get this far at most once in {min(chance, 1e6):,.0f} times{many}. It only counts if the prices, the fees and the delays in these trades were real, and markets change."
    unit = "decisions" if j["decisions"] < j["trades"] else "trades"
    more = f" About {j['needed']:,} more {unit} like these would be proof." if j["needed"] else " With results like these it would never become a proof, because the losses eat the wins."
    if j["worst"] > -j["most"] / 4:
        more += f" It would go faster with a real limit: I assume that one trade can lose {j['most']:g}%, and your worst one lost {max(0.0, -j['worst']):.1f}%."
    if j["verdict"] == "close":
        return "Good sign, but no proof", f"Without any edge you'd get this far at most once in {chance:,.0f} times{many}, and I want {PROOF:,.0f}.{more}"
    if j["money"] <= 1.05:
        why = "A gambler who followed these trades would have made nothing, although the average is above zero."
    elif chance <= 1.05:
        why = f"With {j['tried']:,} tries one gets this far anyway, also without any edge."
    else:
        why = f"Without any edge you'd still get this far up to once in {chance:,.1f} times{many}, and I want {PROOF:,.0f}."
    return "This could be luck", why + more
