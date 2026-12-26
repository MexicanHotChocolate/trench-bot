"""Reads what happened to coins after they graduated, on any past day, from the free public Solana server.  python -m tools.chain_history december|before|after

december: random graduates of December 12 to 22, 2026, looked at about every 30 seconds for 15 minutes (paper/predictions_history.md, done).
before, after: the same for July, before and after pump.fun began to buy every graduate (paper/predictions_boost.md). Once both are there it prints the test.
In July nine of ten graduation transactions failed, and a list of all of them would cost 16 of the 20 MB. So it takes an hour and a half from every day,
beginning at a random moment, and draws from the graduations in there. Every graduation still has the same chance.

It stops at the data limit of its test and goes on where it was when it is started again. Nothing here trades, and no key is needed.

A transaction says how much was in the pool after it, so all it needs is the last one before each moment. One request lists the last
1,000 of a pool. For the busy ones there is a trick for the rest: "the last transaction of this pool before that signature" is one tiny request, and the
signature can belong to anybody. So the graduations of other coins, and launches where those are too far apart, serve as the clock.
"""

from __future__ import annotations

import gzip
import http.client
import json
import sys
import threading
import time
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
from solders.pubkey import Pubkey

from chain.constants import WSOL_MINT
from chain.pump_amm import canonical_pool
from streams.graduates import GONE, GONE_WITHIN_S
from tools.after_report import (
    LEAST,
    MINUTES,
    NORMAL_SOL,
    Pool,
    from_file,
    judge,
    words,
)

HOST = "api.mainnet-beta.solana.com"
GRADUATIONS = "39azUYFWPz3VHgKCf3VChUwbpURdCHRxjWVowf5jUJjg"  # signs every graduation
LAUNCHES = "TSLvdd1pWpHVjahSpsvCXUbgwsL3JAcvokwaKt1eokM"  # in every launch: about 50 a minute
SEED = 26
EVERY_S = 30
FAR_S = 45  # graduations further apart than this need launches in between
NEAR_S = 15  # a moment is looked at if there is a signature this close to it
A_SECOND, AT_ONCE = 0.9, 1  # questions of one kind. The free server takes 10 in 10 seconds, counts refused ones too, and refuses half of them in groups
PAGE, PAGES = 1000, 1  # signatures of the pool itself
WINDOW_S = 5400  # out of every day in July
TOGETHER = 8  # coins at the same time: for old days the server needs 4 to 19 seconds per answer, but it answers many at once
HEADERS = 900  # bytes around every answer

Mark = tuple[int, str]  # (unix time, signature)


def _day(month: int, day: int) -> int:
    return int(datetime(2026, month, day, tzinfo=UTC).timestamp())


@dataclass(frozen=True)
class Days:
    since: int
    until: int
    coins: int
    limit_mb: float
    home: Path  # what was read so far, not in Git
    shared: Path


TESTS = {
    "december": Days(_day(12, 12), _day(12, 23), LEAST, 30.0, Path("data/history"), Path("paper/graduates_history.json")),
    "before": Days(_day(7, 7), _day(7, 20), 60, 20.0, Path("data/history_before"), Path("paper/graduates_before.json")),
    "after": Days(_day(7, 23), _day(8, 5), 60, 20.0, Path("data/history_after"), Path("paper/graduates_after.json")),
}


class Enough(Exception):
    """The data limit is reached."""


class Server:
    """One connection per thread. Asks slowly, asks again what was refused, and counts every byte."""

    def __init__(self, limit_mb: float, used: int = 0) -> None:
        self.limit, self.used = limit_mb * 1e6, used
        self.lock, self.free_at, self.own = threading.Lock(), {}, threading.local()
        self.asked, self.refused, self.slow = 0, 0, 0.0  # to see how it goes

    def _post(self, body: bytes) -> list[dict[str, Any]]:
        if self.used >= self.limit:
            raise Enough
        for attempt in range(6):
            try:
                if getattr(self.own, "line", None) is None:
                    self.own.line = http.client.HTTPSConnection(HOST, timeout=90)
                began = time.monotonic()
                self.own.line.request("POST", "/", body, {"Content-Type": "application/json", "Accept-Encoding": "gzip"})
                answer = self.own.line.getresponse()
                raw = answer.read()
                with self.lock:
                    self.used += len(raw) + len(body) + HEADERS
                    self.slow = max(self.slow, time.monotonic() - began)
                if answer.status == 200:
                    found = json.loads(gzip.decompress(raw) if answer.headers.get("Content-Encoding") == "gzip" else raw)
                    return found if isinstance(found, list) else [found]
            except (OSError, http.client.HTTPException, ValueError):
                self.own.line = None  # a cut line: open a new one
            time.sleep(2.0 * 2**attempt)
        raise OSError("the server does not answer")

    def ask(self, method: str, questions: list[list[Any]]) -> list[Any]:
        """The answers in the order of the questions, None for what the server does not know."""
        out: list[Any] = [None] * len(questions)
        left, refused = list(range(len(questions))), 0
        while left:
            now, later = left[:AT_ONCE], left[AT_ONCE:]
            with self.lock:
                start = max(time.monotonic(), self.free_at.get(method, 0.0))
                self.free_at[method] = start + len(now) / A_SECOND
            time.sleep(max(0.0, start - time.monotonic()))
            again = set(now)
            for a in self._post(json.dumps([{"jsonrpc": "2.0", "id": i, "method": method, "params": questions[i]} for i in now]).encode()):
                if (a.get("error") or {}).get("code") != 429 and a.get("id") in again:
                    out[a["id"]] = a.get("result")
                    again.discard(a["id"])
            with self.lock:
                self.asked, self.refused = self.asked + len(now), self.refused + len(again)
            refused = refused + 1 if len(again) == len(now) else 0
            if refused > 8:
                raise OSError("the server refuses everything")
            if again:
                time.sleep(3.0 * (1 + refused))
            left = sorted(again) + later
        return out


Ask = Callable[[str, list[list[Any]]], list[Any]]


def graduations(ask: Ask, since: int, before: str | None = None, known: list[Mark] | None = None, save: Callable[[list[Mark]], None] | None = None) -> list[Mark]:
    """Every transaction of the graduation account since then, newest first, 1,000 at a time. Failed ones are good enough for the clock and are marked with "!"."""
    marks = list(known or [])
    while not marks or marks[-1][0] >= since:
        last = marks[-1][1].lstrip("!") if marks else before
        page = ask("getSignaturesForAddress", [[GRADUATIONS, {"limit": 1000, **({"before": last} if last else {})}]])[0]
        if not page:
            break
        marks += [(s["blockTime"], ("!" if s["err"] else "") + s["signature"]) for s in page]
        if save:
            save(marks)
    return marks


def signature_at(ask: Ask, when: int) -> str:
    """A transaction from up to ten minutes after that moment. The list of graduations can begin there instead of today."""
    def block_time(slot: int) -> tuple[int, int]:
        for k in range(slot, slot + 20):  # not every slot has a block
            if (t := ask("getBlockTime", [[k]])[0]) is not None:
                return k, t
        raise OSError(f"no block near {slot}")

    high = block_time(ask("getSlot", [[]])[0] - 200)
    low = block_time(high[0] - 200_000_000)  # about two years. The server doesn't know when the very old blocks were
    if not low[1] < when < high[1]:
        raise OSError("that moment is too long ago or not over yet")
    at = high
    for k in range(40):
        if 0 <= at[1] - when <= 600 or high[0] - low[0] < 40:
            break
        share = (when + 300 - low[1]) / (high[1] - low[1]) if k % 3 else 0.5  # mostly a straight line, and every third time the middle, so it always gets there
        at = block_time(min(high[0] - 1, max(low[0] + 1, low[0] + round(share * (high[0] - low[0])))))
        low, high = (at, high) if at[1] < when else (low, at)
    for k in range(high[0] if at[1] < when else at[0], high[0] + 100):
        block = ask("getBlock", [[k, {"transactionDetails": "signatures", "rewards": False, "maxSupportedTransactionVersion": 1}]])[0]
        if block and block.get("signatures"):
            return block["signatures"][0]
    raise OSError("no block with transactions")


def windows(ask: Ask, days: Days, store: Path) -> tuple[list[Mark], list[Mark]]:
    """(the clock, the graduations to draw from): WINDOW_S out of every day, beginning at a random moment. Finished days are stored."""
    done = json.loads(store.read_text()) if store.exists() else {}
    begins = [day + int(x * 86400) for day, x in zip(range(days.since, days.until, 86400), np.random.default_rng(SEED + 1).random((days.until - days.since) // 86400), strict=True)]
    for begin in begins:
        if str(begin) not in done:
            last = signature_at(ask, begin + WINDOW_S + 60 * MINUTES + 120)
            done[str(begin)] = [m for m in graduations(ask, begin, last) if m[0] >= begin]
            store.write_text(json.dumps(done))
    clock = sorted({(t, s) for begin in begins for t, s in done[str(begin)]})
    return clock, sorted({m for begin in begins for m in clock if begin <= m[0] < begin + WINDOW_S and not m[1].startswith("!")})


def pool_after(tx: dict[str, Any] | None, pool: str) -> tuple[float, float] | None:
    """(tokens, SOL) in the pool after a transaction."""
    found: dict[str, float] = {}
    for b in ((tx or {}).get("meta") or {}).get("postTokenBalances") or []:
        if b.get("owner") == pool:
            found["sol" if b["mint"] == str(WSOL_MINT) else "coin"] = int(b["uiTokenAmount"]["amount"]) / 10 ** b["uiTokenAmount"]["decimals"]
    return (found["coin"], found["sol"]) if len(found) == 2 and min(found.values()) > 0 else None


def read(signature: str) -> list[Any]:
    return [signature, {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 1}]


def new_coin(tx: dict[str, Any] | None) -> tuple[str, str] | None:
    """(coin, pool) of a graduation, or None if it is something else."""
    if not tx or (tx.get("meta") or {}).get("err") is not None:
        return None
    here = {k["pubkey"] for k in tx["transaction"]["message"]["accountKeys"]}
    for mint in sorted({b["mint"] for b in tx["meta"].get("postTokenBalances") or []} - {str(WSOL_MINT)}):
        pool = str(canonical_pool(Pubkey.from_string(mint)))
        if pool in here:
            return mint, pool
    return None


def moments(ask: Ask, clock: list[Mark], start: Mark) -> list[tuple[int, str]]:
    """(seconds after the start, a signature from about then) for every 30 seconds. ``clock``: the graduations of everybody, oldest first."""
    first = bisect_left(clock, (start[0] + 1, ""))
    near = [start] + [m for m in clock[first:bisect_left(clock, (start[0] + 60 * MINUTES + 120, ""))]]
    gaps = [(a, b) for a, b in zip(near, near[1:], strict=False) if b[0] - a[0] > FAR_S]
    for more in ask("getSignaturesForAddress", [[LAUNCHES, {"limit": 1000, "before": b[1].lstrip("!"), "until": a[1].lstrip("!")}] for a, b in gaps]):
        near += [(s["blockTime"], s["signature"]) for s in more or []]
    near.sort()
    out: list[tuple[int, str]] = []
    for at in range(EVERY_S, 60 * MINUTES + 1, EVERY_S):
        t, signature = min(near, key=lambda m: abs(m[0] - start[0] - at))
        if abs(t - start[0] - at) <= NEAR_S and (not out or signature != out[-1][1]):
            out.append((t - start[0], signature.lstrip("!")))
    return out


def listed(ask: Ask, clock: list[Mark], start: Mark, pool: str) -> tuple[list[tuple[int, str]], int]:
    """(second, last transaction of the pool before it) for every 30 seconds, and from which second on this is known. Newest first is how the server
    answers, so with a very busy pool the beginning is missing."""
    end = next((m for m in clock[bisect_left(clock, (start[0] + 60 * MINUTES, "")):]), None)
    if end is None:
        return [], 60 * MINUTES + 1
    found, before, whole = [], end[1].lstrip("!"), False
    for _ in range(PAGES):
        page = ask("getSignaturesForAddress", [[pool, {"limit": PAGE, "before": before, "until": start[1]}]])[0] or []
        found += [(s["blockTime"], s["signature"]) for s in page if s["err"] is None]
        if whole := len(page) < PAGE:
            break
        before = page[-1]["signature"]
    found.reverse()  # now in the order of the chain
    since = 0 if whole else found[0][0] - start[0] if found else 60 * MINUTES + 1
    times, out = [t for t, _ in found], []
    for at in range(EVERY_S, 60 * MINUTES + 1, EVERY_S):
        if at >= since:
            k = bisect_right(times, start[0] + at) - 1
            out.append((at, found[k][1] if k >= 0 else start[1]))
    return out, since


def follow(ask: Ask, clock: list[Mark], start: Mark, tx: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """One graduate: [seconds, tokens, SOL] for every look. Only the first look when it has no normal pool, None when the transaction was no graduation."""
    tx = tx or ask("getTransaction", [read(start[1])])[0]
    if (coin := new_coin(tx)) is None:
        return None
    mint, pool = coin
    if (now := pool_after(tx, pool)) is None:
        return {"mint": mint, "start": start[0], "looks": []}
    looks = [[0, *now]]
    if now[1] < NORMAL_SOL:
        return {"mint": mint, "start": start[0], "looks": looks}
    seen, emptied = {start[1]: now}, False
    ready, since = listed(ask, clock, start, pool)
    todo = [(at, s, False) for at, s in (moments(ask, clock, start) if since else []) if at < since] + [(at, s, True) for at, s in ready]
    for part in (todo[k:k + 10] for k in range(0, len(todo), 10)):
        if emptied:  # what is left to know is only the price at minute 9
            part = [m for m in part if m[0] <= 540][-1:]
        last = [s for _, s, _ in part]  # known already, or still to be asked for
        asking = [k for k, (*_, known) in enumerate(part) if not known]
        for k, a in zip(asking, ask("getSignaturesForAddress", [[pool, {"limit": 1, "before": last[k]}] for k in asking]), strict=True):
            last[k] = a[0]["signature"] if a else start[1]
        for _ in range(3):
            fresh = [s for s in dict.fromkeys(last) if s not in seen]
            for s, t in zip(fresh, ask("getTransaction", [read(s) for s in fresh]), strict=True):
                seen[s] = pool_after(t, pool)
            mute = [k for k, s in enumerate(last) if seen[s] is None]
            if not mute:
                break
            # it does not say what is in the pool (a failed one, for example), but the one before it may
            said = ask("getSignaturesForAddress", [[pool, {"limit": 1, "before": last[k]}] for k in mute])
            for k, a in zip(mute, said, strict=True):
                last[k] = a[0]["signature"] if a else start[1]
        for (at, *_), s in zip(part, last, strict=True):
            if seen.get(s) is not None:
                emptied |= at - looks[-1][0] <= GONE_WITHIN_S and seen[s][1] < (1 - GONE) * looks[-1][2]
                looks.append([at, *seen[s]])
    return {"mint": mint, "start": start[0], "looks": looks}


def collect(server: Server, clock: list[Mark], order: list[Mark], store: Path, wanted: int = LEAST) -> list[dict[str, Any]]:
    """Follows the drawn coins until enough have a normal pool. Every finished one is stored at once."""
    done = {r["signature"]: r for r in map(json.loads, store.read_text(encoding="utf-8").splitlines())} if store.exists() else {}

    def one(start: Mark) -> dict[str, Any] | None:
        if start[1] in done:
            return done[start[1]]
        try:
            row = {**(follow(server.ask, clock, start) or {"mint": None, "start": start[0], "looks": []}), "signature": start[1]}
        except (Enough, OSError) as exc:
            return {"stopped": str(exc) or "the data limit is reached"}
        with server.lock, store.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row

    coins, met = [], set()
    with ThreadPoolExecutor(TOGETHER) as pool:
        for k in range(0, len(order), TOGETHER):  # small parts, so not much more is read than needed
            for row in pool.map(one, order[k:k + TOGETHER]):
                if "stopped" in row:
                    print("stopped:", row["stopped"])
                    return coins
                if row["mint"] and row["mint"] not in met and row["looks"] and row["looks"][0][2] >= NORMAL_SOL:
                    met.add(row["mint"])
                    coins.append(row)
            print(f"{time.strftime('%H:%M')}  {len(coins)} of {wanted} coins, {server.used / 1e6:.1f} MB, {server.refused} of {server.asked} questions refused, longest answer {server.slow:.0f} s", flush=True)
            store.with_name("bytes.txt").write_text(str(server.used))  # it can be stopped at any time
            if len(coins) >= wanted:
                break
    print()
    return coins[:wanted]


def waited(coins: list[Pool]) -> tuple[int, int]:
    """Of the coins that were not empty after one minute: (emptied between minute 1 and 4, all of them). A coin that was lost from sight before minute 4 doesn't count."""
    gone = [p["gone"] for p in coins if p["gone"] is not None or p["until"] >= 4]
    alive = [g for g in gone if g is None or g > 1]
    return sum(g is not None and g <= 4 for g in alive), len(alive)


def by_luck(a: int, n: int, b: int, m: int) -> float:
    """Fisher's exact test, one-sided: how often a or more of the a + b would fall into the first group if it made no difference."""
    return sum(comb(n, k) * comb(m, a + b - k) for k in range(a, min(n, a + b) + 1)) / comb(n + m, a + b)


def boost_test(before: list[Pool], after: list[Pool]) -> str:
    (a, n), (b, m) = waited(before), waited(after)
    if not n or not m:
        return "Not enough coins for the test."
    p = by_luck(a, n, b, m)
    says = "So they did get emptied earlier before pump.fun's buying: the prediction came true." if p < 0.01 else "That's no clear difference: the prediction failed."
    return (f"Emptied between minute 1 and 4, of the coins that were not empty after one minute:\n  before July 21: {a} of {n} ({a / n:.0%})\n  after it:       {b} of {m} ({b / m:.0%})\n"
            f"By luck that would happen in {p:.1%} of all cases (needed: below 1%). {says}")


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in TESTS:
        print("python -m tools.chain_history december|before|after")
        return 2
    days = TESTS[sys.argv[1]]
    days.home.mkdir(parents=True, exist_ok=True)
    listed, spent = days.home / "graduations.json", days.home / "bytes.txt"
    server = Server(days.limit_mb, int(spent.read_text()) if spent.exists() else 0)
    try:
        if sys.argv[1] == "december":
            known = [(t, s) for t, s in json.loads(listed.read_text())] if listed.exists() else []
            begin = None if known else signature_at(server.ask, days.until + 60 * MINUTES + 600)
            clock = sorted(graduations(server.ask, days.since, begin, known, lambda m: listed.write_text(json.dumps(m)) and None))
            drawn = [m for m in clock if days.since <= m[0] < days.until and not m[1].startswith("!")]
        else:
            clock, drawn = windows(server.ask, days, listed)
        order = [drawn[i] for i in np.random.default_rng(SEED).permutation(len(drawn))]
        print(f"{len(drawn):,} graduations to draw from, {server.used / 1e6:.1f} MB so far", flush=True)
        coins = collect(server, clock, order, days.home / "coins.jsonl", days.coins)
    except Enough:
        print("The data limit was reached before the list was complete.")
        return 1
    except OSError as exc:
        print(f"Stopped: {exc}. Start it again later, it goes on where it was.")
        return 1
    finally:
        spent.write_text(str(server.used))
    if len(coins) < days.coins and server.used < server.limit:
        print(f"{len(coins)} of {days.coins} coins so far. Start it again, it goes on where it was. I don't show half a result, that would be peeking.")
        return 1
    rows = [{"day": time.strftime("%Y-%m-%d", time.gmtime(c["start"])), "looks": [[t, round(base, 1), round(sol, 3)] for t, base, sol in c["looks"]], "radar_highest": None} for c in coins]
    days.shared.write_text("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]\n", encoding="utf-8", newline="\n")
    if sys.argv[1] == "december":
        found = from_file(days.shared)
        print(words(judge(found), len(found)))
    elif all(TESTS[name].shared.exists() for name in ("before", "after")):
        print(boost_test(from_file(TESTS["before"].shared), from_file(TESTS["after"].shared)))
    else:
        print(f"{len(coins)} coins are in {days.shared}. The test needs the other group too.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
