"""Online read-only check: build a real v3 buy and simulate it against live mainnet.

Run:  .venv\\Scripts\\python.exe -m tests.sim_checks

* picks a recently traded, SOL-paired, non-mayhem, incomplete bonding curve;
* builds compute budget + idempotent ATA + ``buy_exact_quote_in_v3`` with ``chain.pump_ix``;
* calls ``simulateTransaction`` with ``sigVerify=false, replaceRecentBlockhash=true`` and a funded
  *borrowed* fee payer (no key is used, nothing is signed or sent - simulation only);
* decodes the simulated ``TradeEvent`` and checks it against the local quote engine.

This validates the IDL-driven account list, PDAs, Token-2022 ATA handling and the buy math
before any paper wallet key exists. (Paper mode itself signs with the real burner and uses
``sigVerify=true`` - see ``execution/parity_executor.py``.)
"""

from __future__ import annotations

import base64
import sys
import time

import httpx
from solders.hash import Hash
from solders.message import MessageV0
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.transaction import VersionedTransaction

from chain.constants import FEE_CONFIG_PDA, GLOBAL_PDA, PUMP_PROGRAM_ID, bonding_curve_pda
from chain.pump_ix import TradeTarget, buy_exact_sol_in_v3
from chain.pump_state import BondingCurveAccount, FeeSchedule, GlobalState, TradeTick, pump_codec
from chain.token_accounts import compute_budget
from config import get_settings
from math_engine.bonding_curve import progress_pct, quote_buy_exact_sol_in, state_before_trade

SPEND_LAMPORTS = 50_000_000  # 0.05 SOL


def _rpc(client: httpx.Client, url: str, method: str, params: list) -> dict:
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


def _find_target(client: httpx.Client, url: str) -> tuple[Pubkey, BondingCurveAccount, list[Pubkey]]:
    """A tradeable SOL-paired curve, plus recent traders' wallets to borrow as a simulation fee payer."""
    codec = pump_codec()
    sigs = _rpc(client, url, "getSignaturesForAddress", [str(PUMP_PROGRAM_ID), {"limit": 60}])
    traders: list[Pubkey] = []
    found: tuple[Pubkey, BondingCurveAccount] | None = None
    for entry in sigs:
        if entry.get("err"):
            continue
        tx = _rpc(client, url, "getTransaction", [entry["signature"], {"encoding": "json", "maxSupportedTransactionVersion": 1}])
        if not tx:
            continue
        for name, event in codec.decode_log_events(tx["meta"].get("logMessages") or []):
            if name != "TradeEvent":
                continue
            tick = TradeTick.from_event(event)
            traders.append(tick.user)
            if found or not tick.is_sol_paired or tick.mayhem_mode or tick.after.real_token_reserves == 0:
                continue
            curve_addr = bonding_curve_pda(tick.mint)
            acc = _rpc(client, url, "getAccountInfo", [str(curve_addr), {"encoding": "base64", "commitment": "processed"}])
            if not acc["value"]:
                continue
            curve = BondingCurveAccount.decode(curve_addr, base64.b64decode(acc["value"]["data"][0]))
            if curve.is_sol_paired and curve.curve.tradeable and not curve.curve.is_mayhem_mode and not curve.is_cashback_coin:
                found = (tick.mint, curve)
        if found and len(traders) >= 12:
            return found[0], found[1], traders
    if found:
        return found[0], found[1], traders
    raise RuntimeError("no suitable SOL-paired curve found in recent transactions")


def _borrow_payer(client: httpx.Client, url: str, candidates: list[Pubkey], need_lamports: int) -> Pubkey:
    """First candidate that is a plain system-owned wallet holding enough SOL (simulation fee payer only)."""
    for wallet in dict.fromkeys(candidates):
        info = _rpc(client, url, "getAccountInfo", [str(wallet), {"encoding": "base64"}])["value"]
        if info and info["owner"] == "11111111111111111111111111111111" and int(info["lamports"]) >= need_lamports:
            return wallet
    raise RuntimeError("no funded system wallet found to borrow for simulation")


def main() -> int:
    url = get_settings().rpc_url
    with httpx.Client(timeout=20) as client:
        global_state = GlobalState.decode(base64.b64decode(_rpc(client, url, "getAccountInfo", [str(GLOBAL_PDA), {"encoding": "base64"}])["value"]["data"][0]))
        schedule = FeeSchedule.decode(base64.b64decode(_rpc(client, url, "getAccountInfo", [str(FEE_CONFIG_PDA), {"encoding": "base64"}])["value"]["data"][0]))
        buyback = global_state.buyback_fee_recipients[1]
        mint, curve, traders = _find_target(client, url)
        payer = _borrow_payer(client, url, traders, SPEND_LAMPORTS + 20_000_000)
        print(f"borrowed simulation fee payer {payer} (read-only simulation, nothing signed)")
        mint_info = _rpc(client, url, "getAccountInfo", [str(mint), {"encoding": "base64"}])
        token_program = Pubkey.from_string(mint_info["value"]["owner"])
        fees = schedule.for_curve(curve.curve)
        quote = quote_buy_exact_sol_in(curve.curve, SPEND_LAMPORTS, fees)
        print(f"target {mint} token_program {token_program} progress {progress_pct(curve.curve):.2f}% fees {fees}")
        print(f"local quote: {quote.tokens_out} tokens for {quote.total_cost} lamports (impact {quote.price_impact_pct:.3f}%)")

        target = TradeTarget(mint=mint, base_token_program=token_program)
        ixs = [
            *compute_budget(250_000, 100_000),
            *buy_exact_sol_in_v3(target, payer, spendable_lamports=SPEND_LAMPORTS, min_tokens_out=1, buyback_recipient=buyback),
        ]
        message = MessageV0.try_compile(payer, ixs, [], Hash.default())
        tx = VersionedTransaction.populate(message, [Signature.default()])
        result = _rpc(client, url, "simulateTransaction", [
            base64.b64encode(bytes(tx)).decode(),
            {"encoding": "base64", "sigVerify": False, "replaceRecentBlockhash": True, "commitment": "processed", "innerInstructions": True},
        ])["value"]
        print(f"simulate: err={result.get('err')} unitsConsumed={result.get('unitsConsumed')}")
        logs = result.get("logs") or []
        if result.get("err"):
            for line in logs[-15:]:
                print("   ", line)
            return 1
        trades = [TradeTick.from_event(e) for n, e in pump_codec().decode_log_events(logs) if n == "TradeEvent"]
        if not trades:
            print("no TradeEvent in simulation logs")
            return 1
        sim = trades[0]
        before = state_before_trade(sim.after, is_buy=True, sol_amount=sim.sol_amount, token_amount=sim.token_amount)
        replay = quote_buy_exact_sol_in(before, SPEND_LAMPORTS, fees)
        print(f"simulated fill: {sim.token_amount} tokens, sol_into_curve {sim.sol_amount}, fees {sim.protocol_fee}+{sim.creator_fee}, ix {sim.ix_name}")
        print(f"replayed quote: {replay.tokens_out} tokens, sol_into_curve {replay.sol_into_curve}, fees {replay.protocol_fee}+{replay.creator_fee}")
        exact = (replay.tokens_out, replay.sol_into_curve, replay.protocol_fee, replay.creator_fee) == (
            sim.token_amount, sim.sol_amount, sim.protocol_fee, sim.creator_fee)
        print("PASS: mainnet simulation matches the local quote exactly" if exact else "MISMATCH between simulation and local quote")
        return 0 if exact else 1


if __name__ == "__main__":
    sys.exit(main())
