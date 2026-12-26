"""Checks for radar/check.py: a made-up chain that starts with a real launch and ends in a crash. Called by tests/offline_checks.py."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import sys
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from solders.pubkey import Pubkey

from chain.pump_state import pump_codec
from radar.check import NotFound, first_trades, judge, words
from radar.predict import Radar

K, X0, TOKENS_OFF_CURVE = 32_190_000_000 * 10**15, 30 * 10**9, 279_900_000 * 10**6


def _event(name: str, values: dict[str, Any]) -> str:
    fields = {f["name"]: {"pubkey": Pubkey.default(), "bool": False, "string": ""}.get(f["type"], 0) if isinstance(f["type"], str) else [] for f in pump_codec().types[name]["type"]["fields"]}
    return "Program data: " + base64.b64encode(pump_codec().event_disc[name] + pump_codec()._encode({"defined": {"name": name}}, fields | values)).decode()


def check_any_coin(check: Callable[[str, bool], None], launch_logs: Sequence[str]) -> None:
    launch = dict(pump_codec().decode_log_events(launch_logs))
    mint, creator = launch["CreateEvent"]["mint"], bytes(launch["TradeEvent"]["user"])
    chain: list[tuple[int, list[str], bool]] = [(100, list(launch_logs), False)]  # (slot, logs, failed), oldest first
    x, held = int(launch["TradeEvent"]["virtual_sol_reserves"]), {}
    rng = np.random.default_rng(3)

    def trade(slot: int, wallet: bytes, lamports: int, tokens: int = 0) -> None:
        nonlocal x
        before = K // x
        x = x + lamports if lamports else K // (before + tokens)
        after = K // x
        held[wallet] = held.get(wallet, 0) + before - after
        chain.append((slot, ["Program 6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P invoke [1]",
                             _event("TradeEvent", {"mint": mint, "user": Pubkey.from_bytes(wallet), "is_buy": lamports > 0, "sol_amount": lamports or K // before - x, "token_amount": abs(before - after),
                                                   "virtual_sol_reserves": x, "virtual_token_reserves": after, "real_sol_reserves": x - X0, "real_token_reserves": after - TOKENS_OFF_CURVE})], False))

    crowd = [bytes([n + 1]) * 32 for n in range(60)]
    for n, wallet in enumerate(crowd):
        trade(103 + n, wallet, int(rng.integers(5, 40)) * 10**7)
        if n % 5 == 0:
            chain.append((103 + n, ["Program Other111 invoke [1]"], False))  # touches the coin, but is no trade
            chain.append((103 + n, [], True))  # failed
    held[creator] = int(launch["TradeEvent"]["token_amount"])
    for wallet in [creator, *crowd[:45]]:
        trade(200, wallet, 0, held[wallet])
    trade(203, bytes([200]) * 32, 10**8)

    asked: list[str] = []

    async def signatures(_curve: Pubkey, limit: int, before: str | None) -> list[dict[str, Any]]:
        newest_first = [{"signature": str(i), "err": {"x": 1} if failed else None} for i, (_s, _l, failed) in enumerate(chain)][::-1]
        start = next((i + 1 for i, e in enumerate(newest_first) if e["signature"] == before), 0)
        return newest_first[start:start + limit]

    async def transaction(signature: str) -> dict[str, Any] | None:
        asked.append(signature)
        slot, logs, _failed = chain[int(signature)]
        return {"slot": slot, "meta": {"logMessages": logs}}

    async def forgetful(signature: str) -> dict[str, Any] | None:
        return None if signature == "9" else await transaction(signature)

    radar = Radar.load()
    who, launched, trades = asyncio.run(first_trades(mint, signatures, transaction, 300))
    v = judge(who, launched, trades, radar)
    text = words(v, radar)
    check("radar for any coin: it reads the launch and every trade in order, skips failed ones and what is no trade, and stops the clock at the crash",
          who == creator and launched == 100 and v.trades == 61 and v.wallets == 61 and v.crashed == 46 and all(not chain[int(s)][2] for s in asked) and v.came_back == 0)
    check("radar for any coin: the answer is said in words, with its limits", "61 trades before the crash by 61 wallets" in text and "46 wallets sold in the same block" in text and "it can be wrong" in text)

    def refuses(*args: Any) -> str:
        try:
            asyncio.run(first_trades(*args))
        except NotFound as sorry:
            return str(sorry)
        return ""

    async def another_kind(_signature: str) -> dict[str, Any]:
        return {"slot": 100, "meta": {"logMessages": [_event("CreateEvent", {**launch["CreateEvent"], "is_mayhem_mode": True})]}}

    check("radar for any coin: no verdict about coins it doesn't know, like those in mayhem mode", "only knows normal coins" in refuses(mint, signatures, another_kind, 50))

    from radar import check as script
    from rpc.helius_client import RpcError

    async def busy(_mint: Pubkey, _most: int) -> str:
        raise RpcError("getTransaction", 429, "too many requests")

    real_ask, real_arguments, said = script.ask, sys.argv, io.StringIO()
    script.ask, sys.argv = busy, ["check", str(mint)]
    try:
        with contextlib.redirect_stdout(said):
            code = script.main()
    finally:
        script.ask, sys.argv = real_ask, real_arguments
    check("radar for any coin: a busy server gives a sentence, not a traceback", code == 1 and "Try again in a minute" in said.getvalue())

    chain_without_launch = refuses(Pubkey.new_unique(), signatures, transaction, 50)
    check("radar for any coin: no verdict when trades are missing or the launch is not there", "left out" in refuses(mint, signatures, forgetful, 300) and "launch" in chain_without_launch)
