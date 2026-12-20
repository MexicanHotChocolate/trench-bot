"""Online drift detector: replay real mainnet pump trades through the local quote engine.

Run:  .venv\\Scripts\\python.exe -m tests.chain_checks [--txs 60]

It fetches recent pump-program transactions (read-only), decodes every SOL-paired ``TradeEvent``
with the vendored IDL, reconstructs the pre-trade curve, and asserts that the local integer math
reproduces the on-chain amounts *exactly*:

* buys:  ``sol_amount == floor(n * Vs / (Vt - n)) + 1``
* sells: ``sol_amount == floor(n * Vs / (Vt + n))``
* fees:  each leg ``== ceil(sol_amount * bps / 10_000)``

Also checks that Global/FeeConfig decode and that PDAs match on-chain addresses. A failure here
after a pump.fun upgrade means the IDL/maths must be refreshed before trading.
"""

from __future__ import annotations

import argparse
import base64
import sys
import time
from collections import Counter

import httpx

from chain.constants import FEE_CONFIG_PDA, GLOBAL_PDA, PUMP_PROGRAM_ID
from chain.pump_state import FeeSchedule, GlobalState, TradeTick, pump_codec
from config import get_settings
from math_engine.bonding_curve import buy_cost_for_tokens, ceil_div, state_before_trade


def _rpc(client: httpx.Client, url: str, method: str, params: list) -> object:
    for attempt in range(6):
        response = client.post(url, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        if response.status_code == 429:
            time.sleep(1.0 + attempt)
            continue
        body = response.json()
        if "error" in body:
            raise RuntimeError(f"{method}: {body['error']}")
        return body["result"]
    raise RuntimeError(f"{method}: still rate limited")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--txs", type=int, default=60, help="recent pump transactions to scan")
    args = parser.parse_args()
    url = get_settings().rpc_url
    codec = pump_codec()
    failures: list[str] = []
    stats: Counter[str] = Counter()

    with httpx.Client(timeout=20) as client:
        g = _rpc(client, url, "getAccountInfo", [str(GLOBAL_PDA), {"encoding": "base64"}])
        global_state = GlobalState.decode(base64.b64decode(g["value"]["data"][0]))  # type: ignore[index]
        fc = _rpc(client, url, "getAccountInfo", [str(FEE_CONFIG_PDA), {"encoding": "base64"}])
        schedule = FeeSchedule.decode(base64.b64decode(fc["value"]["data"][0]))  # type: ignore[index]
        print(f"Global: virtual {global_state.initial_virtual_sol_reserves / 1e9:.0f} SOL / "
              f"{global_state.initial_virtual_token_reserves / 1e12:.3f}B tokens, real {global_state.initial_real_token_reserves / 1e12:.4f}B, "
              f"buyback recipients {len(global_state.buyback_fee_recipients)}")
        print(f"FeeConfig: flat {schedule.flat}, tiers {[(t.market_cap_lamports_threshold, t.fees) for t in schedule.tiers]}")

        sigs = _rpc(client, url, "getSignaturesForAddress", [str(PUMP_PROGRAM_ID), {"limit": args.txs}])
        for entry in sigs:  # type: ignore[union-attr]
            if entry.get("err"):
                continue
            tx = _rpc(client, url, "getTransaction", [entry["signature"], {"encoding": "json", "maxSupportedTransactionVersion": 1, "commitment": "confirmed"}])
            if not tx:
                continue
            for name, event in codec.decode_log_events(tx["meta"].get("logMessages") or []):  # type: ignore[index]
                if name != "TradeEvent":
                    continue
                tick = TradeTick.from_event(event)
                if not tick.is_sol_paired:
                    stats["skipped_non_sol_quote"] += 1
                    continue
                if tick.sol_amount == 0 or tick.token_amount == 0:
                    stats["skipped_zero"] += 1
                    continue
                before = state_before_trade(tick.after, is_buy=tick.is_buy, sol_amount=tick.sol_amount, token_amount=tick.token_amount)
                if tick.is_buy:
                    expected = buy_cost_for_tokens(before, tick.token_amount)
                else:
                    expected = tick.token_amount * before.virtual_sol_reserves // (before.virtual_token_reserves + tick.token_amount)
                if tick.is_buy and tick.ix_name.startswith(("buy_exact_quote_in", "buy_exact_sol_in")):
                    # Exact-quote buys put the whole net budget into the curve; check the token side instead:
                    # tokens_out == floor((net - 1) * Vt / (Vs + net - 1)) with net == sol_amount.
                    net = tick.sol_amount
                    expected_tokens = (net - 1) * before.virtual_token_reserves // (before.virtual_sol_reserves + net - 1)
                    expected = tick.sol_amount if expected_tokens == tick.token_amount else -expected_tokens
                kind = f"{'buy' if tick.is_buy else 'sell'}:{tick.ix_name}{':MAYHEM' if tick.after.is_mayhem_mode else ''}"
                if expected == tick.sol_amount:
                    stats[f"ok {kind}"] += 1
                else:
                    failures.append(f"{entry['signature'][:16]} {kind} sol_amount {tick.sol_amount} != expected {expected} (diff {tick.sol_amount - expected})")
                fee_ok = (
                    tick.protocol_fee == ceil_div(tick.sol_amount * tick.protocol_fee_bps, 10_000)
                    and tick.creator_fee == ceil_div(tick.sol_amount * tick.creator_fee_bps, 10_000)
                )
                if fee_ok:
                    stats["ok fees"] += 1
                else:
                    failures.append(f"{entry['signature'][:16]} {kind} fee {tick.protocol_fee}/{tick.creator_fee} bps {tick.protocol_fee_bps}/{tick.creator_fee_bps}")
                if tick.after.is_mayhem_mode:
                    stats["mayhem trades"] += 1

    print("Results:")
    for key, count in sorted(stats.items()):
        print(f"  {key}: {count}")
    if failures:
        print(f"MISMATCHES ({len(failures)}):")
        for line in failures[:25]:
            print("  " + line)
        return 1
    checked = sum(v for k, v in stats.items() if k.startswith("ok ") and k != "ok fees")
    if checked == 0:
        print("No SOL-paired trades sampled; rerun with a larger --txs.")
        return 2
    print(f"PASS: {checked} real trades reproduced exactly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
