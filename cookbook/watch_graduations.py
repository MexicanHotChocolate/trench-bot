"""Every coin that graduates, about 15 seconds after it happens.  python -m cookbook.watch_graduations [SECONDS]

Free and without a key. Some hours there is one every minute, some hours one every five. More than half of all graduates never had a crowd: their creator bought the whole curve.
"""

import sys
import time

from tools.chain_history import GRADUATIONS, Server, new_coin, pool_after, read

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
EVERY_S = 15

server, seen = Server(limit_mb=20), set()
newest = server.ask("getSignaturesForAddress", [[GRADUATIONS, {"limit": 1}]])[0][0]["signature"]
end = time.time() + SECONDS
while time.time() < end:
    time.sleep(min(EVERY_S, max(0.0, end - time.time())))
    page = server.ask("getSignaturesForAddress", [[GRADUATIONS, {"limit": 50, "until": newest}]])[0] or []
    if page:
        newest = page[0]["signature"]
    for tx in server.ask("getTransaction", [read(s["signature"]) for s in reversed(page) if not s["err"]]):
        coin = new_coin(tx)
        if coin and coin[0] not in seen:
            seen.add(coin[0])
            inside = pool_after(tx, coin[1])
            print(f"{time.strftime('%H:%M:%S', time.localtime(tx['blockTime']))}  {coin[0]}  {f'with {inside[1]:.1f} SOL' if inside else 'not in SOL'}", flush=True)
print(f"\n{len(seen)} graduates in {SECONDS:.0f} seconds. In 15 minutes you can see how it went:  python -m tools.graduate COIN_ADDRESS")
