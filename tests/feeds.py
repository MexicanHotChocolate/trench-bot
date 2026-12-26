"""The feeds must survive whatever the internet sends: rubbish, half answers, login pages of a Wi-Fi, cut connections. A small server on this PC sends all of
that on purpose. Called by tests/offline_checks.py."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

import httpx

RUBBISH: tuple[Any, ...] = (
    "", "no json", "{", "null", "42", '"text"', "[]", "[1, 2]", "{}", b"\xff\x00\x01", '{"id": null, "error": {"code": -32700, "message": "Parse error"}}', '{"id": "x", "result": 1}',
    '{"id": null, "result": 5}', '{"id": 1, "result": null}', '{"error": "busy"}', '{"method": "slotNotification"}', '{"method": "slotNotification", "params": null}',
    '{"method": "slotNotification", "params": []}', '{"method": "slotNotification", "params": {"result": 7}}', '{"method": "slotNotification", "params": {"result": {"slot": "soon"}}}',
    '{"method": "logsNotification", "params": {"subscription": [], "result": {}}}', '{"method": 5, "params": {"subscription": {"a": 1}}}', '{"txType": "create"}',
    '{"txType": "create", "mint": 5}', '{"txType": null, "mint": null}', '{"txType": "migrate", "mint": "not an address"}', '{"txType": ["buy"], "mint": {}}', '{"message": "rate limited", "txType": 1}')
WRONG_ANSWERS = (b"", b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n<html>Please log in to this Wi-Fi</html>", b"HTTP/1.1 302 Found\r\nLocation: http://login.test/\r\n\r\n", b"\x15\x03\x01 what?")


async def _survives(make: Callable[[str], Any], good: str, heard: Callable[[], bool]) -> tuple[bool, bool, int]:
    """(it heard the good message after all the rubbish, it is still running, how often it connected)"""
    from websockets.asyncio.server import serve

    connections = 0

    async def wrong(_reader: asyncio.StreamReader, writer: asyncio.StreamWriter, answer: bytes) -> None:
        await _reader.read(100)
        writer.write(answer)
        await writer.drain()
        writer.close()

    async def rubbish(ws: Any) -> None:
        nonlocal connections
        connections += 1
        for message in (*RUBBISH, good):
            await ws.send(message)
        await asyncio.sleep(0.3)

    real_sleep = asyncio.sleep
    port, server = 0, None
    try:
        asyncio.sleep = lambda s, *a: real_sleep(min(s, 0.02), *a)  # type: ignore[assignment]  # no long pauses between two attempts
        feed = None
        for answer in WRONG_ANSWERS:  # first nobody there speaks the right language...
            server = await asyncio.start_server(lambda r, w, a=answer: wrong(r, w, a), "127.0.0.1", port)
            port = server.sockets[0].getsockname()[1]
            if feed is None:
                feed = make(f"ws://127.0.0.1:{port}")
                running = asyncio.create_task(feed.run())
            await real_sleep(0.12)
            server.close()
            await real_sleep(0.02)
        server = await serve(rubbish, "127.0.0.1", port)  # ...then somebody does, but talks rubbish
        for _ in range(500):  # Windows takes two seconds to notice that nobody listens on a port, and a busy one longer
            await real_sleep(0.05)
            if heard() or running.done():
                break
        alive = not running.done()
        if not alive:
            print("   the feed stopped:", repr(running.exception()))
        elif not heard():
            print("   the feed runs, but has not heard anything after", connections, "connections")
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        server.close()
        return heard(), alive, connections
    finally:
        asyncio.sleep = real_sleep


def check_feeds(check: Callable[[str, bool], None], trade_logs: list[str]) -> None:
    from rpc.helius_client import RpcError, SolanaRpc
    from streams.helius_processed_ws import HeliusStream
    from streams.pumpportal_ws import PumpPortalStream

    logging.disable(logging.CRITICAL)
    slots: list[int] = []
    tokens: list[str] = []

    class Budget:
        def record_ws_bytes(self, _n: int) -> None: ...
        def require(self, *_a: Any) -> None: ...
        def spend(self, *_a: Any) -> None: ...

    async def nothing(*_a: Any) -> None: ...
    async def slot(n: int) -> None:
        slots.append(n)
    async def token(message: dict[str, Any]) -> None:
        tokens.append(message["mint"])

    try:
        heard, alive, _ = asyncio.run(_survives(lambda url: HeliusStream(url, Budget(), name="test", on_curve=nothing, on_trades=nothing, on_slot=slot),
                                                '{"method": "slotNotification", "params": {"result": {"slot": 123}}}', lambda: 123 in slots))
        check("feeds: rubbish, login pages and cut connections never stop the market feed", heard and alive)
        heard, alive, _ = asyncio.run(_survives(lambda url: PumpPortalStream(url, has_api_key=False, daily_sol_cap=0.0, counters=None, role="market", on_new_token=token, on_migration=nothing, on_trade=nothing),
                                                '{"txType": "create", "mint": "good"}', lambda: "good" in tokens))
        check("feeds: ...nor the one for new coins", heard and alive)

        # and the good case, with a real launch: subscribe, be confirmed, hear the trade, be cut, come back and hear the next one
        trades: list[tuple[int, str]] = []

        async def traded(ticks: list[Any], slot: int, signature: str, _key: str) -> None:
            trades.append((slot, signature))

        async def normal() -> int:
            from solders.pubkey import Pubkey
            from websockets.asyncio.server import serve

            asked: list[dict[str, Any]] = []

            async def server(ws: Any) -> None:
                question = json.loads(await ws.recv())
                asked.append(question)
                n = len(asked)
                await ws.send(json.dumps({"jsonrpc": "2.0", "id": question["id"], "result": 7000 + n}))
                await ws.send(json.dumps({"jsonrpc": "2.0", "method": "logsNotification", "params": {"subscription": 7000 + n, "result": {
                    "context": {"slot": 500 + n}, "value": {"signature": f"sig{n}", "err": None, "logs": trade_logs}}}}))
                await asyncio.sleep(0.1)  # and then the server cuts it

            async with serve(server, "127.0.0.1", 0) as listening:
                feed = HeliusStream(f"ws://127.0.0.1:{listening.sockets[0].getsockname()[1]}", Budget(), name="test", on_curve=nothing, on_trades=traded, on_slot=slot)
                await feed.watch_logs(Pubkey.new_unique(), Pubkey.new_unique())
                running = asyncio.create_task(feed.run())
                for _ in range(500):
                    await asyncio.sleep(0.05)
                    if len(trades) >= 2:
                        break
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)
            return len(asked)

        connected = asyncio.run(normal())
        check("feeds: a real trade is heard, also after the server has cut the connection", trades[:2] == [(501, "sig1"), (502, "sig2")] and connected >= 2)

        async def ask(body: bytes) -> str:
            rpc = SolanaRpc("http://test.invalid", budget=Budget(), rps=1000)
            await rpc._client.aclose()
            rpc._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _request: httpx.Response(200, content=body)))
            try:
                await rpc.call("getSlot", [], subsystem="poll")
                return "answer"
            except RpcError:
                return "RpcError"
            except Exception as exc:
                return type(exc).__name__
            finally:
                await rpc.aclose()

        said = {body: asyncio.run(ask(body)) for body in (b"<html>Please log in</html>", b"", b"null", b"[]", b"5", b'{"error": "busy"}', b'{"error": {"code": null}}', json.dumps({"id": 1}).encode())}
        check("feeds: a server that answers with a web page or half an answer is an error everybody knows how to handle", set(said.values()) == {"RpcError"})
        if set(said.values()) != {"RpcError"}:
            print("  ", said)
    finally:
        logging.disable(logging.NOTSET)
