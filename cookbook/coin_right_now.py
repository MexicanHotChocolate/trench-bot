"""How full is a coin's curve, or what is left in its pool?  python -m cookbook.coin_right_now COIN_ADDRESS

One or two small requests to the free Solana server, no key.
"""

import base64
import json
import sys
import urllib.request

from solders.pubkey import Pubkey

from chain.constants import bonding_curve_pda
from chain.pump_amm import AmmPool, canonical_pool
from chain.pump_state import BondingCurveAccount


def accounts(*addresses: Pubkey) -> list[bytes | None]:
    ask = {"jsonrpc": "2.0", "id": 1, "method": "getMultipleAccounts", "params": [[str(a) for a in addresses], {"encoding": "base64"}]}
    request = urllib.request.Request("https://api.mainnet-beta.solana.com", json.dumps(ask).encode(), {"Content-Type": "application/json"})
    answer = json.load(urllib.request.urlopen(request, timeout=20))
    return [base64.b64decode(a["data"][0]) if a else None for a in answer["result"]["value"]]


def amount(token_account: bytes) -> int:
    return int.from_bytes(token_account[64:72], "little")


if len(sys.argv) != 2:
    sys.exit(__doc__)
mint = Pubkey.from_string(sys.argv[1])
curve_address, pool_address = bonding_curve_pda(mint), canonical_pool(mint)
curve, pool = accounts(curve_address, pool_address)
if pool:
    p = AmmPool.decode(pool_address, pool)
    coins, sol = accounts(p.pool_base_token_account, p.pool_quote_token_account)
    print(f"It has graduated. {amount(sol) / 1e9:,.1f} SOL and {amount(coins) / 1e12:,.1f} million tokens are in the pool.")
    print(f"All coins together are worth {amount(sol) / amount(coins) * 1e6:,.0f} SOL at this price. Most pools begin with 67 SOL.")
elif curve:
    state = BondingCurveAccount.decode(curve_address, curve).curve
    print(f"Still on its curve: {state.real_sol_reserves / 1e9:.2f} of 85 SOL are in, so it's {state.real_sol_reserves / 85.005359056e9:.0%} of the way.")
else:
    print("There is no pump.fun coin with this address.")
