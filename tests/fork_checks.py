"""Online read-only check: paper sell on a LiteSVM fork of live mainnet must equal the local quote.

Run:  .venv\\Scripts\\python.exe -m tests.fork_checks

Downloads the live pump program bytecode (cached under data/programs/), clones the accounts a
``sell_v3`` touches, gives a throw-away keypair a synthetic token balance, runs the real program,
and compares the decoded ``TradeEvent`` with ``math_engine.bonding_curve.quote_sell``.
"""

from __future__ import annotations

import base64
import sys
import time

import httpx
from solders.account import Account
from solders.keypair import Keypair
from solders.pubkey import Pubkey

from chain.constants import FEE_CONFIG_PDA, GLOBAL_PDA, PUMP_FEES_PROGRAM_ID, PUMP_PROGRAM_ID, SENDER_TIP_ACCOUNTS
from chain.pump_ix import TradeTarget
from chain.pump_state import BondingCurveAccount, FeeSchedule, GlobalState
from config import DATA_DIR, get_settings
from execution.litesvm_sim import CurveForkSimulator, ForkSnapshot, elf_from_programdata, programdata_address, sell_fork_addresses
from math_engine.bonding_curve import min_out_with_slippage, quote_buy_exact_sol_in, quote_sell
from tests.sim_checks import _find_target, _rpc


def _account(value: dict | None) -> Account | None:
    if value is None:
        return None
    return Account(int(value["lamports"]), base64.b64decode(value["data"][0]), Pubkey.from_string(value["owner"]), bool(value["executable"]), 0)


def _program_elf(client: httpx.Client, url: str, program_id: Pubkey) -> bytes:
    cache = DATA_DIR / "programs" / f"{program_id}.so"
    if cache.exists() and time.time() - cache.stat().st_mtime < 6 * 3600:
        return cache.read_bytes()
    program = _rpc(client, url, "getAccountInfo", [str(program_id), {"encoding": "base64"}])["value"]
    pd_addr = programdata_address(base64.b64decode(program["data"][0]))
    programdata = _rpc(client, url, "getAccountInfo", [str(pd_addr), {"encoding": "base64"}])["value"]
    elf = elf_from_programdata(base64.b64decode(programdata["data"][0]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(elf)
    return elf


def main() -> int:
    url = get_settings().rpc_url
    with httpx.Client(timeout=30) as client:
        elfs = {pid: _program_elf(client, url, pid) for pid in (PUMP_PROGRAM_ID, PUMP_FEES_PROGRAM_ID)}
        print("program bytecode:", {str(k)[:6]: f"{len(v) / 1024:.0f} KiB" for k, v in elfs.items()})
        global_state = GlobalState.decode(base64.b64decode(_rpc(client, url, "getAccountInfo", [str(GLOBAL_PDA), {"encoding": "base64"}])["value"]["data"][0]))
        mint, _, _ = _find_target(client, url)
        token_program = Pubkey.from_string(_rpc(client, url, "getAccountInfo", [str(mint), {"encoding": "base64"}])["value"]["owner"])
        target = TradeTarget(mint=mint, base_token_program=token_program)
        wallet = Keypair()
        buyback = global_state.buyback_fee_recipients[0]
        addresses = sell_fork_addresses(target, wallet.pubkey(), buyback)
        res = _rpc(client, url, "getMultipleAccounts", [[str(a) for a in addresses], {"encoding": "base64", "commitment": "processed"}])
        slot = int(res["context"]["slot"])
        accounts = {addr: _account(v) for addr, v in zip(addresses, res["value"], strict=True)}

    curve = BondingCurveAccount.decode(target.bonding_curve, accounts[target.bonding_curve].data)  # type: ignore[union-attr]
    fees = FeeSchedule.decode(accounts[FEE_CONFIG_PDA].data).for_curve(curve.curve)  # type: ignore[union-attr]
    held = quote_buy_exact_sol_in(curve.curve, 50_000_000, fees).tokens_out  # a 0.05 SOL paper position
    expected = quote_sell(curve.curve, held, fees)
    print(f"target {mint}, paper position {held} tokens, local quote net {expected.net_sol} lamports")

    sim = CurveForkSimulator(elfs)
    result = sim.simulate_sell(
        ForkSnapshot(accounts=accounts, slot=slot),
        target=target, wallet=wallet, token_amount=held,
        min_sol_output=min_out_with_slippage(expected.net_sol, 500), buyback_recipient=buyback,
        close_account_after=True, tip_account=SENDER_TIP_ACCOUNTS[0], tip_lamports=10_000,
    )
    print(f"fork sell: ok={result.ok} err={result.error} CU={result.units_consumed} wallet_delta={result.wallet_delta_lamports}")
    if not result.ok or result.trade is None:
        for line in result.logs[-12:]:
            print("   ", line)
        return 1
    t = result.trade
    net = t.sol_amount - t.protocol_fee - t.creator_fee
    print(f"fork TradeEvent: gross {t.sol_amount} fees {t.protocol_fee}+{t.creator_fee} net {net}")
    print(f"local quote:     gross {expected.gross_sol} fees {expected.protocol_fee}+{expected.creator_fee} net {expected.net_sol}")
    exact = (t.sol_amount, t.protocol_fee, t.creator_fee) == (expected.gross_sol, expected.protocol_fee, expected.creator_fee)
    print("PASS: real pump bytecode on the fork matches the local sell quote exactly" if exact else "MISMATCH")
    return 0 if exact else 1


if __name__ == "__main__":
    sys.exit(main())
