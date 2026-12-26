"""Group dumps: what happens to the price if a coin's big wallets sell together?

Most of the bot's big losses are not one whale. They are several wallets with a few percent of the supply each that sell in the
same moment. Looking only at the biggest holder misses them: ten wallets with 3% each look as safe as ten normal buyers.

The bot already reads a coin's 20 biggest token accounts right before it buys, so this needs no extra request. The answer is a
price drop, not a share of the supply, because the same share hurts far more late on the curve, where few tokens are left in it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

BIG_WALLET_PCT = 1.0  # a wallet counts toward the group from this share of the supply


@dataclass(frozen=True, slots=True)
class HolderRead:
    """One look at a coin's biggest holders, the bonding curve's own account left out."""

    top_pct: float = 0.0  # the biggest wallet's share of the supply
    group_pct: float = 0.0  # what the big wallets hold together
    wallets: int = 0  # how many big wallets there are
    group_drop_pct: float | None = None  # how far the price falls if they all sell now; None when the curve's state is unknown

    def as_detail(self) -> dict[str, float | int | None]:
        """For the decision log and the trade's record, so the limit can be judged later against what the coin did."""
        return {"top_pct": round(self.top_pct, 2), "group_pct": round(self.group_pct, 2), "wallets": self.wallets,
                "group_drop_pct": None if self.group_drop_pct is None else round(self.group_drop_pct, 1)}


def price_drop_pct(tokens: float, virtual_tokens: float) -> float:
    """How far selling ``tokens`` moves the curve's price. The price is Vs / Vt with Vs * Vt constant, so it goes with 1 / Vt^2."""
    if tokens <= 0 or virtual_tokens <= 0:
        return 0.0
    return 100.0 * (1.0 - (virtual_tokens / (virtual_tokens + tokens)) ** 2)


def read_holders(largest: Iterable[Mapping[str, Any]], exclude: set[str], supply: int, virtual_tokens: int | None = None) -> HolderRead:
    """``largest`` is getTokenLargestAccounts' value list (20 accounts at most); ``exclude`` holds the curve's own token account."""
    if supply <= 0:
        return HolderRead()
    amounts = [int(e.get("amount") or 0) for e in largest if str(e.get("address")) not in exclude]
    big = [a for a in amounts if 100.0 * a / supply >= BIG_WALLET_PCT]
    drop = price_drop_pct(sum(big), virtual_tokens) if virtual_tokens else None
    return HolderRead(100.0 * max(amounts, default=0) / supply, 100.0 * sum(big) / supply, len(big), drop)
