"""What happened to a coin after it graduated?  python -m tools.graduate COIN_ADDRESS

Reads the coin's pool about every 30 seconds for its first 15 minutes, from the free public Solana server and for any day in the past. That takes one to two
minutes and less than a megabyte. It only reads, and no key is needed.
"""

from __future__ import annotations

import sys
import time
from typing import Any

from solders.pubkey import Pubkey

from chain.pump_amm import canonical_pool, pool_shares
from tools.after_report import MINUTES, NORMAL_SOL, pools
from tools.chain_history import (
    GRADUATIONS,
    Ask,
    Enough,
    Mark,
    Server,
    follow,
    new_coin,
    read,
)

SLOT_S = 0.216
MB = 3.0


def graduation(ask: Ask, mint: str) -> tuple[Mark, dict[str, Any]] | None:
    """The transaction that opened the coin's pool. Its curve is no help: some coins are still used there in hundreds of transactions after that."""
    page = ask("getSignaturesForAddress", [[str(pool_shares(canonical_pool(Pubkey.from_string(mint)))), {"limit": 1000}]])[0] or []
    for s in [s for s in reversed(page) if s["err"] is None][:3]:
        tx = ask("getTransaction", [read(s["signature"])])[0]
        if (new_coin(tx) or ("",))[0] == mint:
            return (s["blockTime"], s["signature"]), tx
    return None


def clock_after(ask: Ask, start: Mark, slot: int) -> list[Mark]:
    """The graduations of other coins in the minutes after it. A block from 17 minutes later says where to begin."""
    later = None
    for k in range(8):  # not every slot has a block
        block = ask("getBlock", [[slot + round((60 * MINUTES + 120) / SLOT_S) + k, {"transactionDetails": "signatures", "rewards": False, "maxSupportedTransactionVersion": 1}]])[0]
        if block and block.get("signatures"):
            later = block["signatures"][0]
            break
    page = ask("getSignaturesForAddress", [[GRADUATIONS, {"limit": 1000, "until": start[1], **({"before": later} if later else {})}]])[0] or []
    return sorted([start, *((s["blockTime"], ("!" if s["err"] else "") + s["signature"]) for s in page)] + ([(start[0] + 60 * MINUTES + 120, later)] if later else []))


def words(coin: dict[str, Any]) -> str:
    looks, when = coin["looks"], time.strftime("%B %d, %Y, %H:%M UTC", time.gmtime(coin["start"]))
    if not looks:
        return f"It graduated on {when}, but its pool is not in SOL."
    lines, most = [f"It graduated on {when} with {looks[0][2]:.0f} SOL in the pool.", ""], max(sol for *_, sol in looks)
    shown = -1.0
    for t, _, sol in looks:
        if t / 60 >= shown + 0.95:
            shown = t / 60
            lines.append(f"  minute {t / 60:4.1f} {sol:9.1f} SOL  {'#' * max(1, round(40 * sol / most))}")
    if looks[0][2] < NORMAL_SOL:
        return "\n".join([*lines, "", "That is no normal pool (those begin with 67 SOL or more), so there is nothing to compare it with."])
    path = pools([("x", t, base * 1e6, sol * 1e9) for t, base, sol in looks])
    gone = path[0]["gone"] if path else None  # the price below comes from the tokens that are left (streams/graduates.py says why)
    return "\n".join([*lines, "", f"It was emptied at minute {gone:.1f}: most of the SOL was gone between two looks." if gone is not None else "It was not emptied in its first 15 minutes.",
                      f"The price went {100 * ((looks[0][1] / looks[-1][1]) ** 2 - 1):+.0f}% in {looks[-1][0] / 60:.0f} minutes."])


def main() -> int:
    if len(sys.argv) != 2:
        print("python -m tools.graduate COIN_ADDRESS")
        return 2
    try:
        mint = str(Pubkey.from_string(sys.argv[1]))
    except ValueError:
        print("That is no coin address.")
        return 2
    server = Server(MB)
    try:
        print("Looking for its graduation...", flush=True)
        if (found := graduation(server.ask, mint)) is None:
            print("I can't find a graduation. Either it never filled its curve, or it is no pump.fun coin.")
            return 1
        start, tx = found
        print("Reading its first 15 minutes, this takes a minute or two...", flush=True)
        coin = follow(server.ask, clock_after(server.ask, start, tx["slot"]), start, tx)
    except (Enough, OSError) as exc:
        print(f"The server did not play along: {exc or 'too much data'}. Try again in a few minutes.")
        return 1
    print("\n" + words(coin or {"start": start[0], "looks": []}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
