"""PumpPortal data WebSocket (``wss://pumpportal.fun/api/data``).

Pricing (verified Nov 2026, https://pumpportal.fun/fees):
* ``subscribeNewToken`` and ``subscribeMigration`` are free - used for discovery;
* ``subscribeTokenTrade`` / ``subscribeAccountTrade`` need an API key with a funded linked wallet and
  cost 0.01 SOL per 10,000 messages (= 1,000 lamports each). They are used only for small,
  high-value sets (tracked smart wallets, open positions as a backup feed) under a daily SOL cap.

Rules: one connection only, at most 200 subscription messages/s, at most 5,000 keys per message.
Prices in messages are floats in SOL / whole tokens (lossy) - authoritative curve state comes from
Helius; PumpPortal is for discovery and wallet activity.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

import orjson
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from ipc.shm_counters import SharedCounters

logger = logging.getLogger("trench.pumpportal")

LAMPORTS_PER_PAID_MESSAGE = 1_000  # 0.01 SOL / 10,000 messages
_MAX_KEYS_PER_MESSAGE = 1_000

NewTokenHandler = Callable[[dict[str, Any]], Awaitable[None]]
TradeHandler = Callable[[dict[str, Any]], Awaitable[None]]


class PumpPortalStream:
    def __init__(
        self,
        url: str,
        *,
        has_api_key: bool,
        daily_sol_cap: float,
        counters: SharedCounters | None,
        role: str,
        on_new_token: NewTokenHandler,
        on_migration: NewTokenHandler,
        on_trade: TradeHandler,
    ) -> None:
        self._url = url
        self._has_key = has_api_key
        self._cap_lamports = int(daily_sol_cap * 1_000_000_000)
        self._counters = counters
        self._role = role
        self._on_new_token = on_new_token
        self._on_migration = on_migration
        self._on_trade = on_trade
        self._token_keys: set[str] = set()
        self._account_keys: set[str] = set()
        self._ws: ClientConnection | None = None
        self._send_lock = asyncio.Lock()
        self._paid_suspended = False
        self.connected = asyncio.Event()
        self.messages = 0
        self.stall_timeout_s = 180.0
        self.stalls = 0

    # ------------------------------------------------------------------ paid subscriptions

    @property
    def paid_enabled(self) -> bool:
        return self._has_key and self._cap_lamports > 0 and not self._paid_suspended

    def spent_lamports_today(self) -> float:
        return self._counters.total("pumpportal_lamports") if self._counters else 0.0

    async def watch_tokens(self, mints: Iterable[str]) -> None:
        new = {m for m in mints if m not in self._token_keys}
        if not new or not self.paid_enabled:
            return
        self._token_keys |= new
        await self._send_keys("subscribeTokenTrade", sorted(new))

    async def unwatch_tokens(self, mints: Iterable[str]) -> None:
        gone = {m for m in mints if m in self._token_keys}
        if not gone:
            return
        self._token_keys -= gone
        await self._send_keys("unsubscribeTokenTrade", sorted(gone))

    async def watch_accounts(self, wallets: Iterable[str]) -> None:
        new = {w for w in wallets if w not in self._account_keys}
        if not new or not self.paid_enabled:
            return
        self._account_keys |= new
        await self._send_keys("subscribeAccountTrade", sorted(new))

    async def unwatch_accounts(self, wallets: Iterable[str]) -> None:
        gone = {w for w in wallets if w in self._account_keys}
        if not gone:
            return
        self._account_keys -= gone
        await self._send_keys("unsubscribeAccountTrade", sorted(gone))

    async def _send_keys(self, method: str, keys: list[str]) -> None:
        for start in range(0, len(keys), _MAX_KEYS_PER_MESSAGE):
            await self._send({"method": method, "keys": keys[start : start + _MAX_KEYS_PER_MESSAGE]})

    async def _send(self, message: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None:
            return  # (re)subscribed on the next connect
        async with self._send_lock:
            try:
                await ws.send(orjson.dumps(message).decode())
                await asyncio.sleep(0.01)  # stay far below 200 subscription messages per second
            except ConnectionClosed:
                return

    async def _suspend_paid(self) -> None:
        if self._paid_suspended:
            return
        self._paid_suspended = True
        logger.warning("PumpPortal daily cap reached (%.4f SOL); paid trade streams paused until tomorrow.", self._cap_lamports / 1e9)
        tokens, accounts = sorted(self._token_keys), sorted(self._account_keys)
        if tokens:
            await self._send_keys("unsubscribeTokenTrade", tokens)
        if accounts:
            await self._send_keys("unsubscribeAccountTrade", accounts)

    # ------------------------------------------------------------------ main loop

    async def run(self) -> None:
        backoff = 1.0
        while True:
            try:
                async with connect(self._url, max_size=2**22, ping_interval=20, ping_timeout=20, open_timeout=10) as ws:
                    self._ws = ws
                    await self._subscribe_all()
                    self.connected.set()
                    backoff = 1.0
                    logger.info("PumpPortal connected (paid streams %s).", "on" if self.paid_enabled else "off")
                    while True:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=self.stall_timeout_s)
                        except TimeoutError:
                            # New coins launch every few seconds; minutes of silence means a dead socket.
                            self.stalls += 1
                            logger.warning("PumpPortal silent for %.0fs; reconnecting.", self.stall_timeout_s)
                            break
                        await self._dispatch(raw)
            except asyncio.CancelledError:
                raise
            except (ConnectionClosed, InvalidHandshake, OSError, TimeoutError) as exc:
                logger.warning("PumpPortal disconnected (%s); reconnecting in %.0fs.", type(exc).__name__, backoff)
            except Exception:  # whatever it was, it always tries again
                logger.exception("PumpPortal failed; reconnecting in %.0fs.", backoff)
            finally:
                self._ws = None
                self.connected.clear()
            await asyncio.sleep(backoff)
            backoff = min(30.0, backoff * 2)

    async def _subscribe_all(self) -> None:
        await self._send({"method": "subscribeNewToken"})
        await self._send({"method": "subscribeMigration"})
        if self._paid_suspended and self.spent_lamports_today() < self._cap_lamports:
            self._paid_suspended = False  # new UTC day
        if self.paid_enabled:
            if self._token_keys:
                await self._send_keys("subscribeTokenTrade", sorted(self._token_keys))
            if self._account_keys:
                await self._send_keys("subscribeAccountTrade", sorted(self._account_keys))

    async def _dispatch(self, raw: str | bytes) -> None:
        try:
            message = orjson.loads(raw)
        except orjson.JSONDecodeError:
            return
        if not isinstance(message, dict) or "message" in message and "mint" not in message:
            return  # subscription acknowledgements / notices
        self.messages += 1
        tx_type = str(message.get("txType", "")).lower()
        try:
            if tx_type == "create":
                await self._on_new_token(message)
            elif "migrat" in tx_type:
                await self._on_migration(message)
            elif tx_type in ("buy", "sell"):
                if self._counters is not None:
                    self._counters.add(self._role, "pumpportal_msgs", 1)
                    self._counters.add(self._role, "pumpportal_lamports", LAMPORTS_PER_PAID_MESSAGE)
                    if self.spent_lamports_today() >= self._cap_lamports:
                        await self._suspend_paid()
                await self._on_trade(message)
        except Exception:  # a handler bug must never kill the feed
            logger.exception("PumpPortal handler failed for %s message", tx_type or "unknown")

    async def close(self) -> None:
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
