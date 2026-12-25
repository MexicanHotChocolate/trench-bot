"""Typed views of pump.fun on-chain state, decoded through the vendored IDL.

``Global`` and ``FeeConfig`` change rarely (admin updates); callers refresh them every few minutes.
``BondingCurve`` changes on every trade. ``TradeEvent`` arrives inside transaction logs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from solders.pubkey import Pubkey

from chain.constants import DEFAULT_PUBKEY
from chain.idl_codec import IdlCodec
from config import IDL_DIR
from math_engine.bonding_curve import CurveState, FeeBps, market_cap_lamports


@lru_cache(maxsize=1)
def pump_codec() -> IdlCodec:
    return IdlCodec.from_file(IDL_DIR / "pump.json")


@lru_cache(maxsize=1)
def pump_fees_codec() -> IdlCodec:
    return IdlCodec.from_file(IDL_DIR / "pump_fees.json")


@lru_cache(maxsize=1)
def pump_amm_codec() -> IdlCodec:
    return IdlCodec.from_file(IDL_DIR / "pump_amm.json")


@dataclass(frozen=True, slots=True)
class GlobalState:
    initial_virtual_token_reserves: int
    initial_virtual_sol_reserves: int
    initial_real_token_reserves: int
    token_total_supply: int
    fee_basis_points: int
    creator_fee_basis_points: int
    pool_migration_fee: int
    buyback_basis_points: int
    buyback_fee_recipients: tuple[Pubkey, ...]
    create_v2_enabled: bool
    mayhem_mode_enabled: bool

    @classmethod
    def decode(cls, data: bytes) -> GlobalState:
        g = pump_codec().decode_account("Global", data)
        recipients = tuple(p for p in g["buyback_fee_recipients"] if p != DEFAULT_PUBKEY)
        return cls(
            initial_virtual_token_reserves=int(g["initial_virtual_token_reserves"]),
            initial_virtual_sol_reserves=int(g["initial_virtual_sol_reserves"]),
            initial_real_token_reserves=int(g["initial_real_token_reserves"]),
            token_total_supply=int(g["token_total_supply"]),
            fee_basis_points=int(g["fee_basis_points"]),
            creator_fee_basis_points=int(g["creator_fee_basis_points"]),
            pool_migration_fee=int(g["pool_migration_fee"]),
            buyback_basis_points=int(g["buyback_basis_points"]),
            buyback_fee_recipients=recipients,
            create_v2_enabled=bool(g["create_v2_enabled"]),
            mayhem_mode_enabled=bool(g["mayhem_mode_enabled"]),
        )


@dataclass(frozen=True, slots=True)
class FeeTier:
    market_cap_lamports_threshold: int
    fees: FeeBps


@dataclass(frozen=True, slots=True)
class FeeSchedule:
    """Market-cap-tiered fees from the Pump Fees program's ``FeeConfig`` account."""

    flat: FeeBps
    tiers: tuple[FeeTier, ...]

    @classmethod
    def decode(cls, data: bytes) -> FeeSchedule:
        fc = pump_fees_codec().decode_account("FeeConfig", data)

        def fees(raw: dict[str, Any]) -> FeeBps:
            return FeeBps(protocol=int(raw["protocol_fee_bps"]), creator=int(raw["creator_fee_bps"]), lp=int(raw["lp_fee_bps"]))

        tiers = tuple(
            sorted(
                (FeeTier(int(t["market_cap_lamports_threshold"]), fees(t["fees"])) for t in fc["fee_tiers"]),
                key=lambda tier: tier.market_cap_lamports_threshold,
            )
        )
        return cls(flat=fees(fc["flat_fees"]), tiers=tiers)

    def for_curve(self, state: CurveState) -> FeeBps:
        """Highest tier whose threshold is <= the curve's market cap (falls back to flat fees)."""
        if not self.tiers:
            return self.flat
        cap = market_cap_lamports(state)
        chosen = self.tiers[0].fees
        for tier in self.tiers:
            if tier.market_cap_lamports_threshold <= cap:
                chosen = tier.fees
            else:
                break
        # Bonding curves carry no LP fee; the curve pays protocol + creator only.
        return FeeBps(protocol=chosen.protocol, creator=chosen.creator, lp=0)


def curve_data_with(data: bytes, state: CurveState) -> bytes:
    """The bytes of a curve account with other reserves (the four numbers after the 8-byte account tag)."""
    numbers = (state.virtual_token_reserves, state.virtual_sol_reserves, state.real_token_reserves, state.real_sol_reserves)
    return data[:8] + b"".join(int(n).to_bytes(8, "little") for n in numbers) + data[40:]


@dataclass(frozen=True, slots=True)
class BondingCurveAccount:
    address: Pubkey
    curve: CurveState
    creator: Pubkey
    quote_mint: Pubkey
    is_cashback_coin: bool
    is_holder_reward: bool
    creator_fee_bps: int
    depth: int
    data_len: int

    @property
    def is_sol_paired(self) -> bool:
        return self.quote_mint == DEFAULT_PUBKEY

    @classmethod
    def decode(cls, address: Pubkey, data: bytes) -> BondingCurveAccount:
        b = pump_codec().decode_account("BondingCurve", data, allow_short=True)
        return cls(
            address=address,
            curve=CurveState(
                virtual_token_reserves=int(b["virtual_token_reserves"]),
                virtual_sol_reserves=int(b["virtual_quote_reserves"]),
                real_token_reserves=int(b["real_token_reserves"]),
                real_sol_reserves=int(b["real_quote_reserves"]),
                token_total_supply=int(b["token_total_supply"]),
                complete=bool(b["complete"]),
                is_mayhem_mode=bool(b["is_mayhem_mode"]),
            ),
            creator=b["creator"],
            quote_mint=b["quote_mint"],
            is_cashback_coin=bool(b["is_cashback_coin"]),
            is_holder_reward=bool(b["is_holder_reward"]),
            creator_fee_bps=int(b["creator_fee_bps"]),
            depth=int(b["depth"]),
            data_len=len(data),
        )


@dataclass(frozen=True, slots=True)
class TradeTick:
    """One decoded pump ``TradeEvent`` (SOL-paired coins carry amounts in ``sol_amount``)."""

    mint: Pubkey
    user: Pubkey
    is_buy: bool
    sol_amount: int
    token_amount: int
    timestamp: int
    after: CurveState
    protocol_fee: int
    creator_fee: int
    protocol_fee_bps: int
    creator_fee_bps: int
    ix_name: str
    quote_mint: Pubkey
    mayhem_mode: bool
    creator: Pubkey | None = None  # the coin's creator, not the trader
    app: int = 0  # the program it was traded through (radar/events.py), 0 = unknown

    @property
    def is_sol_paired(self) -> bool:
        return self.quote_mint == DEFAULT_PUBKEY

    @classmethod
    def from_event(cls, ev: dict[str, Any], *, token_total_supply: int = 1_000_000_000_000_000, app: int = 0) -> TradeTick:
        quote_mint = ev.get("quote_mint", DEFAULT_PUBKEY)
        sol_paired = quote_mint == DEFAULT_PUBKEY
        return cls(
            mint=ev["mint"],
            user=ev["user"],
            is_buy=bool(ev["is_buy"]),
            sol_amount=int(ev["sol_amount"] if sol_paired else ev.get("quote_amount", 0)),
            token_amount=int(ev["token_amount"]),
            timestamp=int(ev["timestamp"]),
            after=CurveState(
                virtual_token_reserves=int(ev["virtual_token_reserves"]),
                virtual_sol_reserves=int(ev["virtual_sol_reserves"] if sol_paired else ev.get("virtual_quote_reserves", 0)),
                real_token_reserves=int(ev["real_token_reserves"]),
                real_sol_reserves=int(ev["real_sol_reserves"] if sol_paired else ev.get("real_quote_reserves", 0)),
                token_total_supply=token_total_supply,
                complete=int(ev["real_token_reserves"]) == 0,
                is_mayhem_mode=bool(ev.get("mayhem_mode", False)),
            ),
            protocol_fee=int(ev["fee"]),
            creator_fee=int(ev["creator_fee"]),
            protocol_fee_bps=int(ev["fee_basis_points"]),
            creator_fee_bps=int(ev["creator_fee_basis_points"]),
            ix_name=str(ev.get("ix_name", "")),
            quote_mint=quote_mint,
            mayhem_mode=bool(ev.get("mayhem_mode", False)),
            creator=ev.get("creator"),
            app=app,
        )
