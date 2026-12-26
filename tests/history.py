"""The reader of past days (tools/chain_history.py), against a made-up chain. Called by tests/offline_checks.py."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from solders.pubkey import Pubkey

import tools.chain_history as history
import tools.graduate as graduate
from chain.constants import WSOL_MINT
from chain.pump_amm import canonical_pool, pool_shares
from tools.after_report import pools


class _Chain:
    """Pools whose SOL is a function of time. Signatures say when they happened, so the test can check every answer."""

    def __init__(self, coins: dict[str, tuple[int, Callable[[int], float], int]], launches_every: int = 4) -> None:
        self.coins, self.every, self.asked = coins, launches_every, []
        self.pool = {str(canonical_pool(Pubkey.from_string(m))): m for m in coins}

    @staticmethod
    def time(signature: str) -> int:
        return int(signature.rsplit("@", 1)[1])

    def _tx(self, mint: str, at: int, strange: bool = False) -> dict[str, Any]:
        start, sol, _ = self.coins[mint]
        quote, pool = sol(at - start), str(canonical_pool(Pubkey.from_string(mint)))
        money = lambda m, amount, digits: {"mint": m, "owner": pool, "uiTokenAmount": {"amount": str(int(amount * 10**digits)), "decimals": digits}}  # noqa: E731
        return {"meta": {"err": None, "postTokenBalances": [] if strange else [money(mint, 16e9 / quote, 6), money(str(WSOL_MINT), quote, 9)]},
                "transaction": {"message": {"accountKeys": [{"pubkey": pool}, {"pubkey": "somebody"}]}}}

    def ask(self, method: str, questions: list[list[Any]]) -> list[Any]:
        self.asked.append((method, len(questions)))
        out: list[Any] = []
        for q in questions:
            if method == "getTransaction":
                kind = q[0].split("@")[0]
                out.append(self._tx(kind.removeprefix("odd-"), self.time(q[0]), kind.startswith("odd-")) if kind.removeprefix("odd-") in self.coins else {"meta": {"err": None, "postTokenBalances": []}, "transaction": {"message": {"accountKeys": []}}})
            elif q[0] == history.LAUNCHES:
                a, b = self.time(q[1]["until"]), self.time(q[1]["before"])
                out.append([{"signature": f"launch@{t}", "blockTime": t, "err": None} for t in range(b - 1, a, -self.every)])
            elif "until" in q[1]:  # a pool, everything in between
                mint = self.pool[q[0]]
                start, _, step = self.coins[mint]
                times = [t for t in range(start + step, self.time(q[1]["before"]), step) if t > self.time(q[1]["until"])][::-1]
                out.append([{"signature": f"{'odd-' if t % 7 == 0 else ''}{mint}@{t}", "blockTime": t, "err": {"x": 1} if t % 11 == 0 else None} for t in times[:q[1]["limit"]]])
            else:  # a pool: it trades every so many seconds
                mint = self.pool[q[0]]
                start, _, step = self.coins[mint]
                last = start + (self.time(q[1]["before"]) - 1 - start) // step * step
                out.append([{"signature": f"{'odd-' if last % 7 == 0 else ''}{mint}@{last}", "blockTime": last, "err": None}] if last > start else [])
        return out


def check_history(check: Callable[[str, bool], None]) -> None:
    fine, dies, small = (str(Pubkey.from_bytes(bytes([k]) * 32)) for k in (3, 5, 9))
    t0 = 1_797_000_000
    chain = _Chain({fine: (t0, lambda s: 80.0 + s / 100, 1), dies: (t0 + 5, lambda s: 90.0 if s < 400 else 2.0, 3), small: (t0, lambda s: 0.7, 9)})
    clock = sorted([(t0, f"{fine}@{t0}"), (t0 + 5, f"{dies}@{t0 + 5}")] + [(t0 + s, f"!other@{t0 + s}") for s in (31, 58, 200, 330, 700, 880, 1010)])
    quiet = history.follow(chain.ask, clock, clock[0])
    asked, chain.asked = chain.asked, []
    exact = [abs(sol - (80 + (t - 1) / 100)) < 0.05 or t == 0 for t, _, sol in quiet["looks"]]
    check("history: a normal pool needs one list, and then every look is the last transaction before that moment",
          len(quiet["looks"]) == 31 and all(exact) and [n for m, n in asked if m == "getSignaturesForAddress"][0] == 1 and [t for t, *_ in quiet["looks"]] == list(range(0, 901, 30)))
    history.PAGE, history.PAGES = 100, 2  # now it is far too busy for that: only the last minutes fit into the lists
    good = history.follow(chain.ask, clock, clock[0])
    looks = good["looks"]
    check("history: every look is what was in the pool at that moment, and the clock has no large holes although graduations are rare",
          len(looks) >= 26 and all(abs(sol - (80 + (t - 1) / 100)) < 0.05 or t == 0 for t, _, sol in looks) and max(b[0] - a[0] for a, b in zip(looks, looks[1:], strict=False)) <= 65 and looks[-1][0] >= 870)
    bad = history.follow(chain.ask, clock, clock[1])
    seen = pools([("x", t, base * 1e6, sol * 1e9) for t, base, sol in bad["looks"]])[0]
    check("history: a pool that is emptied is found at its minute, and after that only the price at minute 9 is asked for",
          seen["gone"] is not None and 6.5 <= seen["gone"] <= 7.3 and len(bad["looks"]) < len(looks) and any(500 < t <= 540 for t, *_ in bad["looks"]))
    history.PAGE, history.PAGES = 1000, 2
    before = len(chain.asked)
    tiny = history.follow(chain.ask, clock, (t0, f"{small}@{t0}"))
    check("history: a pool that is not normal costs one request, and other transactions are no graduations", len(tiny["looks"]) == 1 and len(chain.asked) == before + 1 and history.follow(chain.ask, clock, (t0, f"other@{t0}")) is None)

    shares = str(pool_shares(canonical_pool(Pubkey.from_string(dies))))

    def alone(method: str, questions: list[list[Any]]) -> list[Any]:
        """What one coin needs on top: the transaction that opened its pool, and a block from later (the first two slots have none)."""
        if not questions:
            return []
        q = questions[0]
        if q[0] == shares:
            return [[{"signature": f"other@{t0 + 9}", "blockTime": t0 + 9, "err": None}, {"signature": f"{dies}@{t0 + 5}", "blockTime": t0 + 5, "err": None}, {"signature": f"bad@{t0}", "blockTime": t0, "err": {"x": 1}}]]
        if method == "getBlock":
            return [{"signatures": [f"block@{t0 + 1025}"]} if q[0] % 3 == 0 else None]
        if q[0] == history.GRADUATIONS:
            return [[{"signature": m[1].lstrip("!"), "blockTime": m[0], "err": m[1].startswith("!") or None} for m in reversed(clock) if m[0] > t0 + 5]]
        return chain.ask(method, questions)

    start, tx = graduate.graduation(alone, dies)
    text = graduate.words(history.follow(alone, graduate.clock_after(alone, start, 3000), start, tx))
    check("history: one coin can be looked up by its address, and the text says when it was emptied",
          start == (t0 + 5, f"{dies}@{t0 + 5}") and "with 90 SOL" in text and "emptied at minute 7" in text and "-100%" in text and "not emptied" in graduate.words(good) and "no normal pool" in graduate.words(tiny))

    listed = [{"signature": f"g@{t0 - k}", "blockTime": t0 - k, "err": {"x": 1} if k % 5 == 0 else None} for k in range(2500)]

    def pages(_method: str, questions: list[list[Any]]) -> list[Any]:
        options = questions[0][1]
        first = next((i + 1 for i, s in enumerate(listed) if s["signature"] == options.get("before")), 0)
        return [listed[first:first + 1000]]

    kept: list[int] = []
    marks = history.graduations(pages, t0 - 1500, None, None, lambda m: kept.append(len(m)))
    more = history.graduations(pages, t0 - 2400, None, marks)
    check("history: the list of graduations is read page by page, can be continued, and remembers which ones failed",
          len(marks) == 2000 and kept == [1000, 2000] and [t for t, _ in more] == [t0 - k for k in range(2500)] and marks[5][1] == f"!g@{t0 - 5}" and marks[6][1] == f"g@{t0 - 6}")
    _server(check)


def _server(check: Callable[[str, bool], None]) -> None:
    server, real = history.Server(1.0), history.time
    history.time = SimpleNamespace(sleep=lambda _s: None, monotonic=real.monotonic, strftime=real.strftime, gmtime=real.gmtime)  # type: ignore[assignment]
    try:
        calls: list[list[int]] = []

        def post(body: bytes) -> list[dict[str, Any]]:
            asked = [q["id"] for q in json.loads(body)]
            calls.append(asked)
            return [{"id": i, "error": {"code": 429}} if len(calls) < 3 and i % 2 else {"id": i, "error": {"code": -32004}} if i == 4 else {"id": i, "result": f"answer {i}"} for i in reversed(asked)]

        server._post = post  # type: ignore[method-assign]
        answers = server.ask("m", [[k] for k in range(9)])
        check("history: refused questions are asked again, the order stays, and what the server does not know is empty",
              answers == [None if i == 4 else f"answer {i}" for i in range(9)] and all(len(c) <= history.AT_ONCE for c in calls))
        poor = history.Server(0.001, 2000)
        try:
            poor._post(b"{}")
            stopped = False
        except history.Enough:
            stopped = True
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            store = Path(folder) / "coins.jsonl"
            coins = [(k, f"s{k}") for k in range(20)]
            follow, history.follow = history.follow, lambda _ask, _clock, start: {"mint": f"m{start[0] // 2}", "start": start[0], "looks": [[0, 1.0, 80.0 if start[0] % 4 < 2 else 0.5]]}
            try:
                first = history.collect(SimpleNamespace(ask=None, lock=__import__("threading").Lock(), used=0, asked=0, refused=0, slow=0.0), [], coins, store, 3)  # type: ignore[arg-type]
                history.follow = lambda *_a: (_ for _ in ()).throw(history.Enough())  # nothing new may be asked for now
                again = history.collect(SimpleNamespace(ask=None, lock=__import__("threading").Lock(), used=0, asked=0, refused=0, slow=0.0), [], coins, store, 3)  # type: ignore[arg-type]
            finally:
                history.follow = follow
        check("history: it stops at the data limit, counts every coin once in the order it was drawn, and goes on where it was",
              stopped and [c["mint"] for c in first] == ["m0", "m2", "m4"] and [c["mint"] for c in again] == ["m0", "m2", "m4"])
    finally:
        history.time = real  # type: ignore[assignment]
