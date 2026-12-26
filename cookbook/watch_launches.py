"""Every new pump.fun coin, the moment it is created.  python -m cookbook.watch_launches [SECONDS]

Free and without a key. It only listens to launches (about 50 a minute), not to every trade, so it needs almost no data.
"""

import asyncio
import sys
import time

from chain.pump_state import pump_codec
from cookbook._listen import logs

LAUNCHES = "TSLvdd1pWpHVjahSpsvCXUbgwsL3JAcvokwaKt1eokM"  # is part of every launch
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0


async def main() -> None:
    seen = set()
    async for lines in logs(LAUNCHES, SECONDS):
        events = pump_codec().decode_log_events(lines)
        new = next((e for name, e in events if name == "CreateEvent"), None)
        if new and new["mint"] not in seen:  # the server sometimes says the same thing twice
            seen.add(new["mint"])
            bought = sum(e["sol_amount"] for name, e in events if name == "TradeEvent" and e["is_buy"]) / 1e9
            print(f"{time.strftime('%H:%M:%S')}  {new['symbol'][:12]:12}  {new['mint']}  creator put in {bought:6.2f} SOL", flush=True)
    print(f"\n{len(seen)} new coins in {SECONDS:.0f} seconds. Ask the radar about one:  python -m radar.check COIN_ADDRESS")


asyncio.run(main())
