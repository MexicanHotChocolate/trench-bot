"""Helius (or public) Solana WebSocket at ``processed`` commitment.

Per watched bonding curve:
* ``accountSubscribe(curve)`` - the raw curve account on every change (reserves for pricing, raw
  bytes for LiteSVM forks, and the primary anti-rug reflex: a large reserve drop from *any* signer);
* ``logsSubscribe(mentions=[curve])`` - every transaction touching the curve; ``TradeEvent``s are
  decoded from the ``Program data:`` lines (trader, size, fees) for per-trade features.

Optional ``logsSubscribe`` on wallets (creator / whales) and ``slotSubscribe`` for a slot clock.
Every received byte is metered against the Helius credit budget (2 credits per 0.1 MB).

The stream keeps a *desired* set of subscriptions; after any reconnect it re-subscribes everything.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import itertools
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import orjson
from solders.pubkey import Pubkey
from solders.signature import Signature
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from chain.constants import MINT_AUTHORITY_PDA, PUMP_PROGRAM_ID, bonding_curve_pda
from chain.pump_state import BondingCurveAccount, TradeTick, pump_codec
from rpc.budget import CreditBudget

logger = logging.getLogger("trench.helius_ws")

PUBLIC_WS = "wss://api.mainnet-beta.solana.com"  # free, no key; allows about five connections per home

# A node also sends log subscribers the trades somebody only tested (simulated transactions, which have an all-zero signature). They
# never reach the chain: on a live recording not one of them moved the price.
DRY_RUN_SIGNATURE = str(Signature.default())
HEALTHY_AFTER_S = 10.0  # a connection that lasted this long was fine: reconnect without a pause
SPARE_DELAY_S = 5.0  # the spare connection starts this much later


def _unsubscribe_method(key: str) -> str:
    if key.startswith("acct:"):
        return "accountUnsubscribe"
    if key == "slot":
        return "slotUnsubscribe"
    return "logsUnsubscribe"


class _Counted(ClientConnection):
    """Counts what really came over the internet: messages arrive packed and are several times bigger once unpacked."""

    wire = 0

    def data_received(self, data: bytes) -> None:
        self.wire += len(data)
        super().data_received(data)


CurveHandler = Callable[[Pubkey, int, BondingCurveAccount, bytes, int], Awaitable[None]]  # mint, slot, decoded, raw, lamports
TradesHandler = Callable[[list[TradeTick], int, str, str], Awaitable[None]]  # ticks, slot, signature, watch key
SlotHandler = Callable[[int], Awaitable[None]]
LaunchHandler = Callable[[dict[str, Any], list[TradeTick], int, str], Awaitable[None]]  # the CreateEvent, trades of the same transaction, slot, signature
LAUNCHES = "launches"
MARKET = "market"


@dataclass(frozen=True, slots=True)
class _Sub:
    key: str  # "acct:<mint>" | "logs:<mint>" | "wallet:<addr>" | "slot"
    method: str
    params: tuple[Any, ...]
    unsubscribe: str


class HeliusStream:
    def __init__(
        self,
        ws_url: str,
        budget: CreditBudget,
        *,
        name: str,
        on_curve: CurveHandler,
        on_trades: TradesHandler,
        on_slot: SlotHandler | None = None,
        on_tested: TradesHandler | None = None,
        on_launch: LaunchHandler | None = None,
        on_down: Callable[[HeliusStream], Awaitable[None]] | None = None,
        logs_at: str = "processed",
        compression: str | None = None,
    ) -> None:
        self._url = ws_url
        self._compression = compression
        self._budget = budget
        self.name = name
        self._on_curve = on_curve
        self._on_trades = on_trades
        self._on_slot = on_slot
        self._on_tested = on_tested
        self._on_launch = on_launch
        self._on_down = on_down
        self._logs_at = logs_at
        self._desired: dict[str, _Sub] = {}
        self._mint_of_key: dict[str, Pubkey] = {}
        self._active: dict[int, str] = {}  # subscription id -> key
        self._key_to_sub_id: dict[str, int] = {}
        self._pending: dict[int, str] = {}  # request id -> key
        self._ids = itertools.count(1)
        self._ws: ClientConnection | None = None
        self._send_lock = asyncio.Lock()
        self.connected = asyncio.Event()
        self.last_slot = 0
        self.bytes_received = 0  # unpacked, as Helius bills it
        self._wire_before = 0  # over the internet, by the connections that are gone
        self.stall_timeout_s = 30.0
        self.stalls = 0

    @property
    def wire_bytes(self) -> int:
        return self._wire_before + getattr(self._ws, "wire", 0)

    # ------------------------------------------------------------------ desired subscriptions

    @property
    def watched_curves(self) -> set[Pubkey]:
        return {m for k, m in self._mint_of_key.items() if k.startswith("acct:")}

    @property
    def logged_curves(self) -> set[Pubkey]:
        return {m for k, m in self._mint_of_key.items() if k.startswith("logs:")}

    async def _ensure(self, sub: _Sub, mint: Pubkey) -> None:
        if sub.key not in self._desired:
            self._desired[sub.key] = sub
            self._mint_of_key[sub.key] = mint
            await self._subscribe(sub)

    async def watch_account(self, mint: Pubkey, curve: Pubkey) -> None:
        """Curve account updates only (~0.6 KB per change): reserves, progress, reflex triggers."""
        await self._ensure(_Sub(f"acct:{mint}", "accountSubscribe", (str(curve), {"encoding": "base64", "commitment": "processed"}), "accountUnsubscribe"), mint)

    async def watch_logs(self, mint: Pubkey, curve: Pubkey) -> None:
        """Full transaction logs (~5 KB per trade): trader identity and exact amounts per trade."""
        await self._ensure(_Sub(f"logs:{mint}", "logsSubscribe", ({"mentions": [str(curve)]}, {"commitment": self._logs_at}), "logsUnsubscribe"), mint)

    async def unwatch_account(self, mint: Pubkey) -> None:
        await self._drop(f"acct:{mint}")

    async def unwatch_logs(self, mint: Pubkey) -> None:
        await self._drop(f"logs:{mint}")

    async def watch_curve(self, mint: Pubkey, curve: Pubkey, *, logs: bool = True) -> None:
        await self.watch_account(mint, curve)
        if logs:
            await self.watch_logs(mint, curve)

    async def unwatch_curve(self, mint: Pubkey) -> None:
        await self.unwatch_account(mint)
        await self.unwatch_logs(mint)

    async def watch_wallet(self, wallet: Pubkey) -> None:
        sub = _Sub(f"wallet:{wallet}", "logsSubscribe", ({"mentions": [str(wallet)]}, {"commitment": "processed"}), "logsUnsubscribe")
        if sub.key not in self._desired:
            self._desired[sub.key] = sub
            await self._subscribe(sub)

    async def unwatch_wallet(self, wallet: Pubkey) -> None:
        await self._drop(f"wallet:{wallet}")

    @property
    def has_market(self) -> bool:
        return MARKET in self._desired

    async def watch_market(self) -> None:
        """Every trade and launch of every pump.fun coin, about 0.5 GB an hour (measured 2026-12-24). "confirmed" on purpose: it is only 0.2 s behind
        "processed", where the server tells every transaction twice and sniper bots poke at each new coin thousands of times. Following 16 coins one
        by one at "processed" took three times as much data as this takes for all of them."""
        if MARKET not in self._desired:
            sub = _Sub(MARKET, "logsSubscribe", ({"mentions": [str(PUMP_PROGRAM_ID)]}, {"commitment": "confirmed"}), "logsUnsubscribe")
            self._desired[MARKET] = sub
            await self._subscribe(sub)

    async def unwatch_market(self) -> None:
        await self._drop(MARKET)

    async def watch_launches(self) -> None:
        """Every new coin on pump.fun, straight from the chain (about 1 MB a minute before compression)."""
        if LAUNCHES not in self._desired:
            sub = _Sub(LAUNCHES, "logsSubscribe", ({"mentions": [str(MINT_AUTHORITY_PDA)]}, {"commitment": "processed"}), "logsUnsubscribe")
            self._desired[LAUNCHES] = sub
            await self._subscribe(sub)

    async def watch_slots(self) -> None:
        sub = _Sub("slot", "slotSubscribe", (), "slotUnsubscribe")
        if sub.key not in self._desired:
            self._desired[sub.key] = sub
            await self._subscribe(sub)

    async def _drop(self, key: str) -> None:
        sub = self._desired.pop(key, None)
        self._mint_of_key.pop(key, None)
        if sub is None:
            return
        sub_id = self._key_to_sub_id.pop(key, None)
        if sub_id is not None:
            self._active.pop(sub_id, None)
            await self._send({"jsonrpc": "2.0", "id": next(self._ids), "method": sub.unsubscribe, "params": [sub_id]})

    async def _subscribe(self, sub: _Sub) -> None:
        if self._ws is None:
            return
        request_id = next(self._ids)
        self._pending[request_id] = sub.key
        await self._send({"jsonrpc": "2.0", "id": request_id, "method": sub.method, "params": list(sub.params)})

    async def _send(self, message: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None:
            return
        async with self._send_lock:
            with contextlib.suppress(ConnectionClosed):
                await ws.send(orjson.dumps(message).decode())

    # ------------------------------------------------------------------ main loop

    async def run(self) -> None:
        backoff = 1.0
        while True:
            opened = 0.0
            try:
                async with connect(self._url, max_size=2**24, ping_interval=20, ping_timeout=20, open_timeout=10, compression=self._compression,
                                   create_connection=_Counted) as ws:
                    self._ws, opened = ws, time.monotonic()
                    self._active.clear()
                    self._key_to_sub_id.clear()
                    self._pending.clear()
                    for sub in list(self._desired.values()):
                        await self._subscribe(sub)
                    self.connected.set()
                    backoff = 1.0
                    logger.info("%s WebSocket connected (%d subscriptions).", self.name, len(self._desired))
                    while True:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=self.stall_timeout_s)
                        except TimeoutError:
                            # The slot subscription alone produces ~2.5 messages/s; silence means a dead socket.
                            self.stalls += 1
                            logger.warning("%s WebSocket silent for %.0fs; reconnecting.", self.name, self.stall_timeout_s)
                            break
                        size = len(raw)
                        self.bytes_received += size
                        self._budget.record_ws_bytes(size)
                        await self._dispatch(raw)
            except asyncio.CancelledError:
                raise
            except (ConnectionClosed, InvalidStatus, OSError, TimeoutError) as exc:
                lived = time.monotonic() - opened if opened else 0.0
                if lived > HEALTHY_AFTER_S:
                    logger.info("%s WebSocket cut after %.0fs (%s); back at once.", self.name, lived, type(exc).__name__)
                else:
                    logger.warning("%s WebSocket disconnected (%s); reconnecting in %.0fs.", self.name, type(exc).__name__, backoff)
            finally:
                self._wire_before, self._ws = self.wire_bytes, None
                self.connected.clear()
                if self._on_down is not None and opened:
                    await self._on_down(self)
            if opened and time.monotonic() - opened > HEALTHY_AFTER_S:
                continue  # it worked until the server cut it, as the free one does about once a minute: come back at once
            await asyncio.sleep(backoff)
            backoff = min(30.0, backoff * 2)

    async def _dispatch(self, raw: str | bytes) -> None:
        try:
            message = orjson.loads(raw)
        except orjson.JSONDecodeError:
            return
        if "id" in message and "result" in message:
            key = self._pending.pop(int(message["id"]), None)
            if key is not None and isinstance(message["result"], int):
                if key in self._desired:
                    self._active[message["result"]] = key
                    self._key_to_sub_id[key] = message["result"]
                else:  # unwatched while the subscribe was in flight: cancel it right away
                    await self._send({"jsonrpc": "2.0", "id": next(self._ids), "method": _unsubscribe_method(key), "params": [message["result"]]})
            return
        if "error" in message:
            key = self._pending.pop(int(message.get("id", -1)), None) if "id" in message else None
            logger.warning("%s subscription error for %s: %s", self.name, key, message["error"])
            return
        method = message.get("method")
        params = message.get("params") or {}
        key = self._active.get(params.get("subscription", -1))
        result = params.get("result") or {}
        try:
            if method == "slotNotification":
                slot = int(result.get("slot", 0))
                self.last_slot = max(self.last_slot, slot)
                if self._on_slot is not None:
                    await self._on_slot(slot)
            elif method == "accountNotification" and key is not None:
                await self._handle_account(key, result)
            elif method == "logsNotification" and key is not None:
                await self._handle_logs(key, result)
        except Exception:
            logger.exception("%s handler failed for %s", self.name, method)

    async def _handle_account(self, key: str, result: dict[str, Any]) -> None:
        mint = self._mint_of_key.get(key)
        value = result.get("value") or {}
        data_field = value.get("data")
        if mint is None or not isinstance(data_field, list):
            return
        raw = base64.b64decode(data_field[0])
        slot = int((result.get("context") or {}).get("slot", 0))
        self.last_slot = max(self.last_slot, slot)
        curve = BondingCurveAccount.decode(bonding_curve_pda(mint), raw)
        await self._on_curve(mint, slot, curve, raw, int(value.get("lamports", 0)))

    async def _handle_logs(self, key: str, result: dict[str, Any]) -> None:
        value = result.get("value") or {}
        if value.get("err") is not None:
            return  # failed transactions changed nothing
        events = pump_codec().decode_log_events(value.get("logs") or [])
        ticks = [TradeTick.from_event(body) for name, body in events if name == "TradeEvent"]
        slot = int((result.get("context") or {}).get("slot", 0))
        signature = str(value.get("signature", ""))
        launched = [body for name, body in events if name == "CreateEvent"] if key in (LAUNCHES, MARKET) else []
        if launched and signature != DRY_RUN_SIGNATURE and self._on_launch is not None:
            for body in launched:
                await self._on_launch(body, ticks, slot, signature)
            return
        if not ticks or launched or key == LAUNCHES:
            return
        self.last_slot = max(self.last_slot, slot)
        if signature != DRY_RUN_SIGNATURE:
            await self._on_trades(ticks, slot, signature, key)
        elif self._on_tested is not None:
            await self._on_tested(ticks, slot, signature, key)

    async def close(self) -> None:
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()


class SparedStream:
    """The whole market over one connection. The free public server cuts every connection about once a minute, and then a second one takes over.
    That leaves holes: the address stands for many servers, some of them six seconds behind the others, and what happened in between is never
    told when the job moves from a slow one to a fast one (2026-12-24: a sixth of all trades was missing). So the second connection listens to
    the few coins that matter (``watch_coin``) all the time, and launches, few and urgent, are heard on both. Listening to everything twice
    would double the data; a tiny coin that fell into a hole is found out by its ledger instead (crowd.py ``missed_pct``)."""

    def __init__(self, ws_url: str, budget: Any, *, name: str, **handlers: Any) -> None:
        self.streams = tuple(HeliusStream(ws_url, budget, name=f"{name}-{i + 1}", compression="deflate", logs_at="confirmed", on_down=self._take_over, **handlers)
                             for i in range(2))
        self.coins: dict[Pubkey, Pubkey] = {}  # the ones that matter: mint -> curve
        self.takeovers = 0

    @property
    def is_connected(self) -> bool:
        return any(s.connected.is_set() for s in self.streams)

    @property
    def wire_bytes(self) -> int:
        return sum(s.wire_bytes for s in self.streams)

    @property
    def stalls(self) -> int:
        return sum(s.stalls for s in self.streams)

    @property
    def hears_market(self) -> bool:
        return any(s.has_market and s.connected.is_set() for s in self.streams)

    async def watch_market(self) -> None:
        """Start (again) with the whole market on the first connection and the coins that matter on the second."""
        if any(s.has_market for s in self.streams):
            return
        await self.streams[0].watch_market()
        for mint, curve in list(self.coins.items()):
            await self.streams[1].watch_logs(mint, curve)
            await self.streams[0].unwatch_logs(mint)

    async def rest_market(self) -> None:
        """Only the coins that matter and the launches from now on."""
        for stream in self.streams:
            await stream.unwatch_market()

    def _second(self) -> HeliusStream:
        """The connection that does not carry the market right now."""
        return self.streams[1] if self.streams[0].has_market else self.streams[0]

    async def watch_coin(self, mint: Pubkey, curve: Pubkey) -> None:
        if mint not in self.coins:
            self.coins[mint] = curve
            await self._second().watch_logs(mint, curve)

    async def unwatch_coin(self, mint: Pubkey) -> None:
        if self.coins.pop(mint, None) is not None:
            for stream in self.streams:
                await stream.unwatch_logs(mint)

    async def _take_over(self, cut: HeliusStream) -> None:
        other = self.streams[0] if cut is self.streams[1] else self.streams[1]
        if cut.has_market and other.connected.is_set():  # with nobody there it stays with the first, which is back in a moment
            await other.watch_market()  # first the market, then its coins go: nothing falls in between
            await cut.unwatch_market()
            for mint, curve in list(self.coins.items()):
                await cut.watch_logs(mint, curve)
                await other.unwatch_logs(mint)
            self.takeovers += 1

    async def watch_launches(self) -> None:
        for stream in self.streams:
            await stream.watch_launches()

    async def watch_slots(self) -> None:
        for stream in self.streams:
            await stream.watch_slots()

    async def run(self) -> None:
        async def spare() -> None:
            await asyncio.sleep(SPARE_DELAY_S)
            await self.streams[1].run()

        await asyncio.gather(self.streams[0].run(), spare())

    async def close(self) -> None:
        for stream in self.streams:
            await stream.close()
