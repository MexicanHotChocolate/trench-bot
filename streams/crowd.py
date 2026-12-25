"""Who is behind a coin? Every wallet that traded it, counted from the coin's first second.

Most big losses are coins that fall 80-90% inside one block, before any order can land. In a recording of every pump.fun trade
(2026-12-23) that happened 32 times an hour, and almost always the same way: 100 to 340 wallets sell in the same block, together holding
half the coin. Before that they look like a natural crowd, buying small random amounts at random times. Two things give them away:

* People take profits on the way up. A crowd in which almost nobody has ever sold is one person with a hundred wallets.
* That person uses the same wallets again, for some minutes. Two crashes less than five minutes apart share a sixth of their wallets, after 20
  minutes hardly any. So the list of known wallets only catches those who are at work right now; the crash radar (radar/) does the rest.

So the bot listens to every trade of pump.fun (one free subscription) and keeps this ledger for each new coin. ``early_pct`` is the share
that was gone after the first blocks, often half the supply. Only when the bot missed the launch itself are the trades of the first block
fetched afterwards (``complete_birth``).
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from filters.holder_groups import BIG_WALLET_PCT

SUPPLY = 1_000_000_000 * 10**6
CURVE_TOKENS = 793_100_000 * 10**6  # what a normal coin's curve has to sell
DUST = SUPPLY // 100_000  # a wallet left with less than 0.001% of the supply holds nothing
MASS_DUMP_WALLETS = 30  # this many wallets selling one coin in one block...
MASS_DUMP_FALL = 0.40  # ...while its price falls this much is one person at work
FIRST_BLOCKS = 2  # who bought in these blocks after the launch was ready before it: insiders and snipers
MISSED_MAX_PCT = 3.0  # of the supply: the bot may have missed this much and still judge the coin
CREW_SHARE = 0.5  # a wallet is crew when at least half of the coins it traded ended with it in a mass dump (others just sold in that second)
CREW_MEMORY_S = 2 * 86_400.0  # crews move on to new wallets within a day or so: older crashes say nothing about the next coin
CREW_RECORD = 34  # bytes per wallet in a stored mass dump: its key, and how many coins it had traded by then


class KnowsCrews(Protocol):
    def is_crew(self, wallet: bytes) -> bool: ...

    def traded(self, wallet: bytes) -> None: ...


class Crews:
    """The wallets that crash coins together, learned from the dumps the bot has watched."""

    def __init__(self, limit: int = 300_000) -> None:
        self._limit = limit
        self._coins: OrderedDict[bytes, int] = OrderedDict()  # wallet -> coins it traded
        self._dumps: dict[bytes, int] = {}  # wallet -> mass dumps it took part in

    def __len__(self) -> int:
        return len(self._dumps)

    def is_crew(self, wallet: bytes) -> bool:
        dumps = self._dumps.get(wallet, 0)
        return dumps > 0 and dumps >= CREW_SHARE * self._coins.get(wallet, dumps)

    def traded(self, wallet: bytes) -> None:
        """The wallet's first trade in one more coin."""
        self._coins[wallet] = self._coins.get(wallet, 0) + 1
        self._coins.move_to_end(wallet)
        while len(self._coins) > self._limit:
            gone, _count = self._coins.popitem(last=False)
            self._dumps.pop(gone, None)

    def dumped(self, wallets: Iterable[bytes]) -> None:
        for wallet in wallets:
            self._dumps[wallet] = self._dumps.get(wallet, 0) + 1

    def pack(self, wallets: Iterable[bytes], per_part: int = 38) -> list[str]:
        """A mass dump in pieces small enough for one bus message each."""
        records = [w + min(65_535, self._coins.get(w, 1)).to_bytes(2, "little") for w in sorted(wallets) if len(w) == CREW_RECORD - 2]
        return [base64.b64encode(b"".join(records[i:i + per_part])).decode() for i in range(0, len(records), per_part)]

    def restore(self, stored: Iterable[str]) -> int:
        """After a restart: every mass dump on record, oldest first."""
        for part in stored:
            for wallet, coins in unpack(part):
                self._dumps[wallet] = self._dumps.get(wallet, 0) + 1
                self._coins[wallet] = max(coins, self._coins.get(wallet, 0), self._dumps[wallet])
        return len(self._dumps)


def unpack(part: str) -> Iterator[tuple[bytes, int]]:
    """(wallet, coins it had traded by then) of one stored piece of a mass dump."""
    raw = base64.b64decode(part)
    for i in range(0, len(raw) - CREW_RECORD + 1, CREW_RECORD):
        yield raw[i:i + CREW_RECORD - 2], int.from_bytes(raw[i + CREW_RECORD - 2:i + CREW_RECORD], "little")


class CrewHistory:
    """What the bot knew about a wallet at an earlier moment, for replaying recordings without looking ahead."""

    def __init__(self, dumps: Iterable[tuple[float, bytes, int]]) -> None:
        self._seen: dict[bytes, list[tuple[float, int]]] = {}
        for ts, wallet, coins in sorted(dumps, key=lambda d: d[0]):
            self._seen.setdefault(wallet, []).append((ts, coins))
        self.now = 0.0

    def __len__(self) -> int:
        return len(self._seen)

    def is_crew(self, wallet: bytes) -> bool:
        before = [coins for ts, coins in self._seen.get(wallet, ()) if ts < self.now]
        return bool(before) and len(before) >= CREW_SHARE * max(before[-1], len(before))

    def traded(self, wallet: bytes) -> None:
        """Counted when the dump was stored."""


@dataclass(slots=True)
class Crowd:
    """The ledger of one coin."""

    from_birth: bool  # followed since it was created: only then does the reading say anything
    creator: bytes = b""
    early_tokens: int | None = None  # out of the curve after its first blocks, or before the first trade we saw when we came late
    born_slot: int = 0  # the block it was launched in, when we know it
    left: int | None = None  # tokens still in the curve after the newest trade, and that trade's block
    left_slot: int = 0
    announced: int = 0  # the creator's first buy as announced, until the real trade is known
    net: dict[bytes, int] = field(default_factory=dict)  # wallet -> tokens bought minus sold
    sellers: set[bytes] = field(default_factory=set)
    crew: set[bytes] = field(default_factory=set)  # its wallets that were known to crash coins when they came in
    trades: int = 0
    price: float = 0.0
    block: int = 0  # the block being filled: who sells in it, and the price before it
    block_sellers: set[bytes] = field(default_factory=set)
    block_open: float = 0.0

    def created(self, creator: bytes, tokens: int) -> None:
        """The creator's own first buy comes with the announcement of the coin."""
        self.creator = creator
        if creator and tokens > 0:
            self.net[creator] = self.net.get(creator, 0) + tokens
            self.announced = tokens

    def complete_birth(self, trades: Iterable[tuple[bytes, bool, int]] = (), crews: KnowsCrews | None = None) -> None:
        """The (wallet, bought?, tokens) of the first block, fetched afterwards. They replace what the announcement said about the creator."""
        if self.announced:
            self.net[self.creator] -= self.announced
            self.announced = 0
        for wallet, is_buy, tokens in trades:
            self._book(wallet, is_buy, tokens, crews)

    def on_trade(self, wallet: bytes, is_buy: bool, tokens: int, real_tokens_after: int, *, slot: int = 0, price: float = 0.0,
                 crews: KnowsCrews | None = None, launch: bool = False) -> frozenset[bytes] | None:
        """Book one trade. Returns the wallets of a mass dump when the block before this trade turns out to have been one.
        ``launch``: it came with the launch itself, so more trades of that first block may still be unknown."""
        dump = None
        if slot > self.block:
            dump = self.close_block()
            self.block, self.block_open = slot, self.price or price
        if slot >= self.left_slot:
            self.left, self.left_slot = real_tokens_after, slot
        if self.born_slot and slot <= self.born_slot + FIRST_BLOCKS:
            self.early_tokens = max(self.early_tokens or 0, CURVE_TOKENS - real_tokens_after)
        elif self.early_tokens is None and not launch:
            before = real_tokens_after + tokens if is_buy else real_tokens_after - tokens
            self.early_tokens = max(0, CURVE_TOKENS - before)
        self._book(wallet, is_buy, tokens, crews)
        self.price = price
        if not is_buy:
            self.block_sellers.add(wallet)
        return dump

    def _book(self, wallet: bytes, is_buy: bool, tokens: int, crews: KnowsCrews | None) -> None:
        if crews is not None and wallet not in self.net:
            if crews.is_crew(wallet):
                self.crew.add(wallet)
            crews.traded(wallet)
        self.trades += 1
        self.net[wallet] = self.net.get(wallet, 0) + (tokens if is_buy else -tokens)
        if not is_buy:
            self.sellers.add(wallet)

    def close_block(self) -> frozenset[bytes] | None:
        """The block is over: who sold in it, if it was a mass dump."""
        sellers, self.block_sellers = self.block_sellers, set()
        fell = 1.0 - self.price / self.block_open if self.block_open > 0 else 0.0
        return frozenset(sellers) if len(sellers) >= MASS_DUMP_WALLETS and fell >= MASS_DUMP_FALL else None

    def missed_pct(self) -> float:
        """How much of the supply moved without us hearing it. All wallets together must hold exactly what has left the curve."""
        return 0.0 if self.left is None else 100.0 * abs(CURVE_TOKENS - self.left - sum(self.net.values())) / SUPPLY

    def read(self) -> dict[str, Any]:
        """The numbers the rules and the app use, all in percent."""
        traders = len(self.net)
        held = [n for n in self.net.values() if n > DUST]
        big = [n for n in held if 100.0 * n / SUPPLY >= BIG_WALLET_PCT]
        missed = self.missed_pct()
        return {
            "born": self.from_birth and missed <= MISSED_MAX_PCT,  # a ledger with a hole says nothing about the coin
            "missed_pct": round(missed, 1),
            "traders": traders,
            "sellers_pct": round(100.0 * len(self.sellers) / traders, 1) if traders else 0.0,
            "crew_pct": round(100.0 * len(self.crew) / traders, 1) if traders else 0.0,
            "holders": len(held),
            "top_pct": round(100.0 * max(held, default=0) / SUPPLY, 2),
            "top10_pct": round(100.0 * sum(sorted(held, reverse=True)[:10]) / SUPPLY, 2),
            "big_pct": round(100.0 * sum(big) / SUPPLY, 2),
            "big_wallets": len(big),
            "creator_pct": round(100.0 * max(0, self.net.get(self.creator, 0)) / SUPPLY, 2) if self.creator else None,
            "early_pct": round(100.0 * (self.early_tokens or 0) / SUPPLY, 1),
        }
