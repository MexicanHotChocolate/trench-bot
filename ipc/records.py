"""Builders/readers for fixed-size tick records (so producers and consumers agree on meaning)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from solders.pubkey import Pubkey

from ipc.shm_ring import TICK_DTYPE, TICK_IS_BUY, TICK_MAYHEM, TICK_STATE_ONLY
from math_engine.bonding_curve import CurveState

_ZERO32 = bytes(32)


def tick_record(
    *,
    ts_ns: int,
    mint: Pubkey,
    trader: Pubkey | None,
    slot: int,
    state: CurveState,
    sol_amount: int = 0,
    token_amount: int = 0,
    flags: int = 0,
    source: int = 0,
) -> np.void:
    rec = np.zeros((), dtype=TICK_DTYPE)
    rec["ts_ns"] = ts_ns
    rec["slot"] = slot
    rec["mint"] = bytes(mint)
    rec["trader"] = bytes(trader) if trader is not None else _ZERO32
    rec["v_sol"] = state.virtual_sol_reserves
    rec["v_tok"] = state.virtual_token_reserves
    rec["real_sol"] = state.real_sol_reserves
    rec["real_tok"] = state.real_token_reserves
    rec["sol_amount"] = sol_amount
    rec["token_amount"] = token_amount
    rec["flags"] = flags
    rec["source"] = source
    return rec


@dataclass(frozen=True, slots=True)
class Tick:
    ts_ns: int
    slot: int
    mint: bytes
    trader: bytes
    state: CurveState
    sol_amount: int
    token_amount: int
    flags: int
    source: int

    @property
    def is_trade(self) -> bool:
        return not self.flags & TICK_STATE_ONLY and self.token_amount > 0

    @property
    def is_buy(self) -> bool:
        return bool(self.flags & TICK_IS_BUY)


def read_tick(rec: np.void, *, token_total_supply: int = 1_000_000_000_000_000) -> Tick:
    real_tok = int(rec["real_tok"])
    flags = int(rec["flags"])
    return Tick(
        ts_ns=int(rec["ts_ns"]),
        slot=int(rec["slot"]),
        mint=bytes(rec["mint"]),
        trader=bytes(rec["trader"]),
        state=CurveState(
            virtual_token_reserves=int(rec["v_tok"]),
            virtual_sol_reserves=int(rec["v_sol"]),
            real_token_reserves=real_tok,
            real_sol_reserves=int(rec["real_sol"]),
            token_total_supply=token_total_supply,
            complete=real_tok == 0,
            is_mayhem_mode=bool(flags & TICK_MAYHEM),
        ),
        sol_amount=int(rec["sol_amount"]),
        token_amount=int(rec["token_amount"]),
        flags=flags,
        source=int(rec["source"]),
    )
