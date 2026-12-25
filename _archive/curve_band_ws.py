"""Free discovery of coins that are already deep into their bonding curve.

The free PumpPortal stream only announces *new* coins, so after a restart the bot is blind to every
coin already climbing toward graduation, and those are exactly the coins Final Stretch trades. This
stream fixes that at zero Helius cost: it asks the public Solana RPC (``programSubscribe``) for every
pump.fun bonding-curve account whose virtual SOL reserves sit in a band, filtered on chain with
``memcmp`` on byte 4 of ``virtual_quote_reserves`` (offset 16 + 4). Byte value v covers
[v * 2^32, (v + 1) * 2^32) lamports, about 4.3 SOL each, so 0x12..0x1A spans roughly 55% to 100%
progress. Every trade on such a coin pushes the account, so the stream is also a free exact-state feed.

The account does not hold its mint, so an unknown curve is resolved once with
``getTokenAccountsByOwner`` (the curve owns its token vault) and checked against the PDA.
Measured 2026-11-16: ~2 KB/s for the whole band, a handful of active curves per 30 s.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable

import httpx
import websockets
from solders.pubkey import Pubkey

from chain.constants import PUMP_PROGRAM_ID, bonding_curve_pda
from chain.pump_state import BondingCurveAccount

logger = logging.getLogger("trench.curve_band")

PUBLIC_WS = "wss://api.mainnet-beta.solana.com"
PUBLIC_HTTP = "https://api.mainnet-beta.solana.com"
TOKEN_PROGRAMS = ("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA", "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb")
BAND_BYTES = range(0x12, 0x1B)  # ~55.6% .. 100% progress of a standard SOL curve
STALL_S = 120.0

OnCurve = Callable[[Pubkey, Pubkey, int, BondingCurveAccount], Awaitable[None]]  # (mint, curve, slot, decoded)


class CurveBandStream:
    def __init__(self, on_curve: OnCurve, *, known_mint: Callable[[Pubkey], Pubkey | None], ws_url: str = PUBLIC_WS, http_url: str = PUBLIC_HTTP,
                 lookups_per_s: float = 2.0) -> None:
        self._on_curve = on_curve
        self._known_mint = known_mint  # curve -> mint for coins the universe already tracks
        self._ws_url = ws_url
        self._http_url = http_url
        self._interval = 1.0 / lookups_per_s
        self._resolved: OrderedDict[Pubkey, Pubkey | None] = OrderedDict()  # curve -> mint (None: not a SOL pump.fun coin)
        self._pending: dict[Pubkey, tuple[int, BondingCurveAccount]] = {}
        self._queue: asyncio.Queue[Pubkey] = asyncio.Queue(maxsize=500)
        self.connected = asyncio.Event()
        self.messages = 0
        self.bytes = 0
        self.stalls = 0
        self.reconnects = 0
        self.discovered = 0
        self.lookups = 0
        self.last_message_ts = 0.0

    async def run(self) -> None:
        await asyncio.gather(self._stream_loop(), self._lookup_loop())

    # ------------------------------------------------------------------ stream

    async def _stream_loop(self) -> None:
        backoff = 1.0
        while True:
            try:
                async with websockets.connect(self._ws_url, max_size=2**22, ping_interval=20, ping_timeout=20) as ws:
                    for i, v in enumerate(BAND_BYTES):
                        band = base64.b64encode(bytes([v, 0, 0, 0])).decode()
                        params = [str(PUMP_PROGRAM_ID), {"encoding": "base64", "commitment": "processed",
                                                         "filters": [{"memcmp": {"offset": 20, "bytes": band, "encoding": "base64"}}]}]
                        await ws.send(json.dumps({"jsonrpc": "2.0", "id": i + 1, "method": "programSubscribe", "params": params}))
                    self.connected.set()
                    logger.info("Curve band stream connected (public RPC, %d bands)", len(BAND_BYTES))
                    backoff = 1.0
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=STALL_S)
                        await self._handle(raw)
            except TimeoutError:
                self.stalls += 1
                logger.warning("Curve band stream quiet for %.0fs; reconnecting", STALL_S)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # network drops, public RPC hiccups: reconnect with backoff
                logger.warning("Curve band stream dropped (%s); retrying in %.0fs", type(exc).__name__, backoff)
            self.connected.clear()
            self.reconnects += 1
            await asyncio.sleep(backoff)
            backoff = min(60.0, backoff * 2)

    async def _handle(self, raw: str | bytes) -> None:
        self.bytes += len(raw)
        msg = json.loads(raw)
        params = msg.get("params")
        if not params:
            return
        self.messages += 1
        self.last_message_ts = time.time()
        result = params["result"]
        value = result["value"]
        curve = Pubkey.from_string(value["pubkey"])
        try:
            decoded = BondingCurveAccount.decode(curve, base64.b64decode(value["account"]["data"][0]))
        except Exception:
            return
        if not decoded.is_sol_paired or decoded.curve.is_mayhem_mode:
            return
        slot = int(result["context"]["slot"])
        mint = self._known_mint(curve)
        if mint is None and curve in self._resolved:
            mint = self._resolved[curve]
            if mint is None:
                return
        if mint is not None:
            await self._on_curve(mint, curve, slot, decoded)
            return
        if decoded.curve.complete:
            return
        fresh = curve not in self._pending
        self._pending[curve] = (slot, decoded)  # keep the newest state while the lookup waits
        if fresh:
            with contextlib.suppress(asyncio.QueueFull):
                self._queue.put_nowait(curve)

    # ------------------------------------------------------------------ curve -> mint

    async def _lookup_loop(self) -> None:
        async with httpx.AsyncClient(timeout=15.0) as client:
            while True:
                curve = await self._queue.get()
                started = time.monotonic()
                mint = None
                try:
                    mint = await self._resolve(client, curve)
                except Exception as exc:
                    logger.debug("mint lookup failed for %s: %s", curve, exc)
                    self._pending.pop(curve, None)
                    await asyncio.sleep(2.0)
                    continue
                self._remember(curve, mint)
                pending = self._pending.pop(curve, None)
                if mint is not None and pending is not None:
                    self.discovered += 1
                    await self._on_curve(mint, curve, pending[0], pending[1])
                await asyncio.sleep(max(0.0, self._interval - (time.monotonic() - started)))

    async def _resolve(self, client: httpx.AsyncClient, curve: Pubkey) -> Pubkey | None:
        for program in TOKEN_PROGRAMS:
            self.lookups += 1
            body = {"jsonrpc": "2.0", "id": 1, "method": "getTokenAccountsByOwner",
                    "params": [str(curve), {"programId": program}, {"encoding": "jsonParsed", "commitment": "confirmed"}]}
            response = await client.post(self._http_url, json=body)
            response.raise_for_status()
            for account in response.json().get("result", {}).get("value", []):
                mint = Pubkey.from_string(account["account"]["data"]["parsed"]["info"]["mint"])
                if bonding_curve_pda(mint) == curve:
                    return mint
        return None

    def _remember(self, curve: Pubkey, mint: Pubkey | None) -> None:
        self._resolved[curve] = mint
        self._resolved.move_to_end(curve)
        while len(self._resolved) > 20_000:
            self._resolved.popitem(last=False)

    def status(self) -> dict[str, object]:
        return {"band_connected": self.connected.is_set(), "band_messages": self.messages, "band_mb": round(self.bytes / 1e6, 2),
                "band_discovered": self.discovered, "band_stalls": self.stalls, "band_reconnects": self.reconnects}
