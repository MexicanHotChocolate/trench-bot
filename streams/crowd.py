"""Who is behind a coin? Every wallet that traded it, counted from the coin's first second.

Most big losses are coins that fall 80-90% inside one block, before any order can land. In a recording of every pump.fun trade
(2026-12-23) those coins had something in common long before the crash: a big crowd in which almost nobody had ever sold. People take
profits on the way up. A crowd that only ever holds is one person with a hundred wallets, and it sells all at once.

So the bot follows each new coin from birth (one free log subscription per coin, dropped as soon as the coin dies) and keeps this
ledger. What it cannot see is the very first moment: the trades in the block the coin was created in are over before anybody can
subscribe. They show up as ``early_pct``, the share of the supply that was already gone at the first trade the bot saw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from filters.holder_groups import BIG_WALLET_PCT

SUPPLY = 1_000_000_000 * 10**6
CURVE_TOKENS = 793_100_000 * 10**6  # what a normal coin's curve has to sell
DUST = SUPPLY // 100_000  # a wallet left with less than 0.001% of the supply holds nothing


@dataclass(slots=True)
class Crowd:
    """The ledger of one coin."""

    from_birth: bool  # followed since it was created: only then does the reading say anything
    creator: bytes = b""
    early_tokens: int | None = None  # out of the curve before the first trade we saw
    net: dict[bytes, int] = field(default_factory=dict)  # wallet -> tokens bought minus sold
    sellers: set[bytes] = field(default_factory=set)
    trades: int = 0

    def created(self, creator: bytes, tokens: int) -> None:
        """The creator's own first buy comes with the announcement of the coin."""
        self.creator = creator
        if creator and tokens > 0:
            self.net[creator] = self.net.get(creator, 0) + tokens

    def on_trade(self, wallet: bytes, is_buy: bool, tokens: int, real_tokens_after: int) -> None:
        if self.early_tokens is None:
            before = real_tokens_after + tokens if is_buy else real_tokens_after - tokens
            self.early_tokens = max(0, CURVE_TOKENS - before)
        self.trades += 1
        self.net[wallet] = self.net.get(wallet, 0) + (tokens if is_buy else -tokens)
        if not is_buy:
            self.sellers.add(wallet)

    def read(self) -> dict[str, Any]:
        """The numbers the rules and the app use, all in percent."""
        traders = len(self.net)
        held = [n for n in self.net.values() if n > DUST]
        big = [n for n in held if 100.0 * n / SUPPLY >= BIG_WALLET_PCT]
        return {
            "born": self.from_birth,
            "traders": traders,
            "sellers_pct": round(100.0 * len(self.sellers) / traders, 1) if traders else 0.0,
            "holders": len(held),
            "top_pct": round(100.0 * max(held, default=0) / SUPPLY, 2),
            "top10_pct": round(100.0 * sum(sorted(held, reverse=True)[:10]) / SUPPLY, 2),
            "big_pct": round(100.0 * sum(big) / SUPPLY, 2),
            "big_wallets": len(big),
            "creator_pct": round(100.0 * max(0, self.net.get(self.creator, 0)) / SUPPLY, 2) if self.creator else None,
            "early_pct": round(100.0 * (self.early_tokens or 0) / SUPPLY, 1),
        }
