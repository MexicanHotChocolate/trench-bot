"""Live check: sell a graduated coin on PumpSwap inside a LiteSVM fork of mainnet (paper parity for exits).

Picks recently graduated coins from the ledger, finds each canonical pool, clones the accounts a sell touches,
gives the paper wallet tokens and runs the real PumpSwap program. Prints proceeds and every fee from the
program's own SellEvent, and the wallet's actual SOL change for comparison.

    .venv\\Scripts\\python -m tests.amm_fork_checks
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys

from solders.keypair import Keypair
from solders.pubkey import Pubkey

from config import DATA_DIR, get_settings
from execution.chain_cache import ChainCache
from execution.litesvm_sim import CurveForkSimulator
from rpc.budget import CreditBudget
from rpc.helius_client import SolanaRpc


async def main() -> int:
    settings = get_settings()
    rpc = SolanaRpc(settings.rpc_url, budget=CreditBudget(settings.helius_daily_credit_budget, role="test"), rps=3)
    cache = ChainCache(rpc, DATA_DIR / "programs")
    failures = 0
    try:
        elfs = await cache.load_programs()
        fork = CurveForkSimulator(elfs)
        db = sqlite3.connect(f"file:{settings.db_path}?mode=ro", uri=True)
        mints = [r[0] for r in db.execute("SELECT mint_address FROM token_audit_cache WHERE graduated_to_dex = 1 ORDER BY graduation_ts DESC LIMIT 4")]
        if not mints:
            print("no graduated coins in the ledger yet")
            return 0
        wallet = Keypair()
        for m in mints:
            mint = Pubkey.from_string(m)
            pool = await cache.amm_pool(mint)
            if pool is None:
                print(m[:8], "pool not found (migration pending?)")
                continue
            token_program = await cache.token_program(mint)
            if pool.is_cashback:
                print(m[:8], "cashback coin: needs the v1 sell, skipped")
                continue
            snapshot, recipient = await cache.amm_fork_snapshot(pool, wallet.pubkey(), salt=1)
            tokens = 5_000_000 * 1_000_000  # 5M tokens (6 decimals), a typical paper position on a 0.1 SOL entry
            before = None
            result = await asyncio.to_thread(fork.simulate_amm_sell, snapshot, pool=pool, wallet=wallet, base_token_program=token_program,
                                             buyback_token_account=recipient, token_amount=tokens, min_quote_out=0)
            if not result.ok or result.event is None:
                failures += 1
                print(m[:8], "FAILED", result.error, "\n   ", "\n    ".join(result.logs[-8:]))
                continue
            e = result.event
            print(f"{m[:8]} ok  units={result.units_consumed}  user gets {e['user_quote_amount_out'] / 1e9:.6f} SOL  "
                  f"lp {e['lp_fee'] / 1e9:.6f}  protocol {e['protocol_fee'] / 1e9:.6f}  creator {e['coin_creator_fee'] / 1e9:.6f}  "
                  f"pool quote {e['pool_quote_token_reserves'] / 1e9:.2f} SOL  virtual {e['virtual_quote_reserves'] / 1e9:.2f}")
            del before
        # The engine's own path: SimulatedBackend.sell_amm (quote, landing delay, re-run, worse of the two, fees booked).
        from execution.backends import LandingModel, SimulatedBackend
        from execution.blockhash import BlockhashCache

        await cache.refresh_static(force=True)
        backend = SimulatedBackend(settings, rpc, wallet, cache, BlockhashCache(rpc, max_age_s=60), fork, LandingModel(drop_rate=0.0))
        for m in mints[:2]:
            mint = Pubkey.from_string(m)
            fill = await backend.sell_amm(mint, await cache.token_program(mint), tokens=5_000_000 * 1_000_000, slippage_bps=500,
                                          close_account=True, emergency=False)
            if fill.ok:
                print(f"{m[:8]} backend fill: wallet {fill.wallet_delta / 1e9:+.6f} SOL (fees {(fill.protocol_fee + fill.creator_fee) / 1e9:.6f}, "
                      f"tx {fill.tx_fee / 1e9:.6f}, tip {fill.tip / 1e9:.6f}, rent back {fill.rent / 1e9:.6f}), landed after {fill.landing_ms:.0f} ms")
            elif fill.error in ("cashback_pool_unsupported", "pool_pending"):
                print(m[:8], "skipped:", fill.error)
            elif fill.reverted:  # a real outcome: the pool moved past the slippage limit before landing; the engine retries wider
                print(m[:8], f"reverted at landing, paying the {fill.tx_fee / 1e9:.6f} SOL fee:", fill.error)
            else:
                failures += 1
                print(m[:8], "backend FAILED:", fill.error)
    finally:
        await rpc.aclose()
    print("AMM FORK CHECKS", "PASS" if failures == 0 else f"FAIL ({failures})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
