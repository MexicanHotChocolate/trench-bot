"""Used by watch_launches and by road/live.py: every transaction that mentions an address, live and without a key."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator

import websockets

SERVER = "wss://api.mainnet-beta.solana.com"


async def blocks(address: str, seconds: float) -> AsyncIterator[tuple[int, list[str]]]:
    """(which block, the log lines) of each successful transaction. The free server hangs up when it gets quiet, then this simply calls again."""
    end = time.time() + seconds
    ask = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "logsSubscribe", "params": [{"mentions": [address]}, {"commitment": "confirmed"}]})
    while time.time() < end:
        try:
            async with websockets.connect(SERVER, max_size=None) as line:
                await line.send(ask)
                while (left := end - time.time()) > 0:
                    result = json.loads(await asyncio.wait_for(line.recv(), left)).get("params", {}).get("result", {})
                    if (value := result.get("value")) and not value["err"]:
                        yield result["context"]["slot"], value["logs"]
        except TimeoutError:
            return
        except (OSError, websockets.WebSocketException):
            await asyncio.sleep(2)


async def logs(address: str, seconds: float) -> AsyncIterator[list[str]]:
    async for _, lines in blocks(address, seconds):
        yield lines
