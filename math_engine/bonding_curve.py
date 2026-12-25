"""Exact pump.fun bonding-curve quote engine (integer lamport / base-unit math).

Mirrors the on-chain arithmetic of the pump program (v3 trades, Nov 2026):

* buy cost for ``n`` tokens:   ``sol = floor(n * Vs / (Vt - n)) + 1``
* exact-SOL buy:               ``net = floor(spend * 10_000 / (10_000 + fee_bps))``
                               ``out = floor((net - 1) * Vt / (Vs + net - 1))``
* sell proceeds (gross):       ``sol = floor(n * Vs / (Vt + n))``
* every fee leg:               ``ceil(sol * bps / 10_000)`` (protocol and creator separately)

These formulas come from the IDL docs of ``buy_exact_sol_in`` / ``buy_exact_quote_in_v3`` and the
official SDK, and ``tests/offline_checks.py`` replays real mainnet ``TradeEvent``s through them.

Curve parameters are NOT assumed constant: standard SOL coins start at 30 SOL / 1.073B virtual
tokens, but mayhem-mode coins start with more real tokens. Progress is therefore measured as
SOL raised / (SOL raised + SOL still needed to complete), computed from live reserves.

Everything here works on SOL-paired coins (``quote_mint == default``); the caller filters others.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

BPS = 10_000
LAMPORTS_PER_SOL = 1_000_000_000
TOKEN_UNIT = 1_000_000  # 6 decimals


def ceil_div(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


@dataclass(frozen=True, slots=True)
class FeeBps:
    """Fee schedule applied to one trade (read from the on-chain FeeConfig tier for the curve's market cap)."""

    protocol: int
    creator: int
    lp: int = 0

    @property
    def total(self) -> int:
        return self.protocol + self.creator + self.lp

    def fee_legs(self, sol_amount: int) -> tuple[int, int]:
        """(protocol_fee, creator_fee) lamports charged on ``sol_amount`` - each rounded up separately."""
        return ceil_div(sol_amount * self.protocol, BPS), ceil_div(sol_amount * self.creator, BPS)


@dataclass(frozen=True, slots=True)
class CurveState:
    """The subset of the on-chain ``BondingCurve`` the math needs (all integers, raw units)."""

    virtual_token_reserves: int
    virtual_sol_reserves: int
    real_token_reserves: int
    real_sol_reserves: int
    token_total_supply: int
    complete: bool = False
    is_mayhem_mode: bool = False

    @property
    def tradeable(self) -> bool:
        return (not self.complete) and self.real_token_reserves > 0 and self.virtual_token_reserves > self.real_token_reserves >= 0


@dataclass(frozen=True, slots=True)
class BuyQuote:
    tokens_out: int
    sol_into_curve: int
    protocol_fee: int
    creator_fee: int
    total_cost: int  # lamports leaving the wallet for the trade itself (curve + fees), excl. tx fees/rent
    unspent: int  # part of the spend budget the program does not take
    price_impact_pct: float
    after: CurveState
    hit_completion: bool  # the buy would empty the curve (synthetic-migration territory on v3)


@dataclass(frozen=True, slots=True)
class SellQuote:
    gross_sol: int
    protocol_fee: int
    creator_fee: int
    net_sol: int
    price_impact_pct: float
    after: CurveState


# --------------------------------------------------------------------------- spot metrics


def spot_price_lamports_per_token(state: CurveState) -> float:
    """Marginal price in lamports per whole token (10**6 base units)."""
    if state.virtual_token_reserves <= 0:
        return 0.0
    return state.virtual_sol_reserves * TOKEN_UNIT / state.virtual_token_reserves


def market_cap_lamports(state: CurveState) -> int:
    """Market cap as the fee program computes it: ``Vs * supply / Vt`` (integer)."""
    if state.virtual_token_reserves <= 0:
        return 0
    return state.virtual_sol_reserves * state.token_total_supply // state.virtual_token_reserves


def buy_cost_for_tokens(state: CurveState, amount: int) -> int:
    """Lamports into the curve (before fees) to buy exactly ``amount`` base units."""
    if amount <= 0:
        return 0
    if amount >= state.virtual_token_reserves:
        raise ValueError("amount exceeds virtual token reserves")
    return amount * state.virtual_sol_reserves // (state.virtual_token_reserves - amount) + 1


def sol_to_complete(state: CurveState) -> int:
    """Lamports (pre-fee) that still have to flow into the curve to buy every remaining real token."""
    if not state.tradeable:
        return 0
    return buy_cost_for_tokens(state, state.real_token_reserves)


def progress_pct(state: CurveState) -> float:
    """Bonding-curve completion in percent, valid for standard and mayhem curves alike."""
    if state.complete or state.real_token_reserves == 0:
        return 100.0
    remaining = sol_to_complete(state)
    raised = state.real_sol_reserves
    total = raised + remaining
    return 100.0 * raised / total if total > 0 else 0.0


def graduation_target_sol(state: CurveState) -> float:
    """Real SOL the curve will hold at completion (85.005 SOL for a standard coin)."""
    return (state.real_sol_reserves + sol_to_complete(state)) / LAMPORTS_PER_SOL


# --------------------------------------------------------------------------- quotes


def quote_buy_exact_sol_in(state: CurveState, spendable_lamports: int, fees: FeeBps) -> BuyQuote:
    """Quote ``buy_exact_quote_in_v3`` / ``buy_exact_sol_in``: spend at most ``spendable_lamports`` incl. fees.

    A budget that would empty the curve is capped at the remaining real tokens (``hit_completion``).
    On v3 the program would continue into the synthetic-migration pool part; strategies never
    enter that close to completion, so the conservative cap is used for paper accounting.
    """
    if spendable_lamports <= 0 or not state.tradeable:
        return BuyQuote(0, 0, 0, 0, 0, spendable_lamports, 0.0, state, False)
    net = spendable_lamports * BPS // (BPS + fees.total)
    # Verified against mainnet TradeEvents: an exact-quote buy puts the WHOLE net budget into the
    # curve (sol_amount == net) and receives floor((net - 1) * Vt / (Vs + net - 1)) tokens.
    while net > 1:
        protocol_fee, creator_fee = fees.fee_legs(net)
        if net + protocol_fee + creator_fee <= spendable_lamports:
            break
        net -= 1  # ceil-rounded fee legs can overshoot the budget by a lamport or two
    if net <= 1:
        return BuyQuote(0, 0, 0, 0, 0, spendable_lamports, 0.0, state, False)
    tokens_out = (net - 1) * state.virtual_token_reserves // (state.virtual_sol_reserves + net - 1)
    sol_in = net
    hit_completion = tokens_out >= state.real_token_reserves
    if hit_completion:  # legacy behaviour: stop at what the curve has left, pay only for that
        tokens_out = state.real_token_reserves
        sol_in = buy_cost_for_tokens(state, tokens_out)
    if tokens_out <= 0:
        return BuyQuote(0, 0, 0, 0, 0, spendable_lamports, 0.0, state, False)
    protocol_fee, creator_fee = fees.fee_legs(sol_in)
    total = sol_in + protocol_fee + creator_fee
    after = _after_buy(state, tokens_out, sol_in)
    return BuyQuote(
        tokens_out=tokens_out,
        sol_into_curve=sol_in,
        protocol_fee=protocol_fee,
        creator_fee=creator_fee,
        total_cost=total,
        unspent=spendable_lamports - total,
        price_impact_pct=_impact(state, after),
        after=after,
        hit_completion=hit_completion,
    )


def quote_buy_exact_tokens(state: CurveState, amount: int, fees: FeeBps) -> BuyQuote:
    """Quote ``buy_v3`` for exactly ``amount`` base units (capped at remaining real tokens)."""
    if amount <= 0 or not state.tradeable:
        return BuyQuote(0, 0, 0, 0, 0, 0, 0.0, state, False)
    hit_completion = amount >= state.real_token_reserves
    amount = min(amount, state.real_token_reserves)
    sol_in = buy_cost_for_tokens(state, amount)
    protocol_fee, creator_fee = fees.fee_legs(sol_in)
    after = _after_buy(state, amount, sol_in)
    return BuyQuote(amount, sol_in, protocol_fee, creator_fee, sol_in + protocol_fee + creator_fee, 0, _impact(state, after), after, hit_completion)


def quote_sell(state: CurveState, token_amount: int, fees: FeeBps) -> SellQuote:
    """Quote ``sell_v3``: lamports received for ``token_amount`` base units after both fee legs."""
    if token_amount <= 0 or state.complete:
        return SellQuote(0, 0, 0, 0, 0.0, state)
    gross = token_amount * state.virtual_sol_reserves // (state.virtual_token_reserves + token_amount)
    gross = min(gross, state.real_sol_reserves)
    protocol_fee, creator_fee = fees.fee_legs(gross)
    net = max(0, gross - protocol_fee - creator_fee)
    after = replace(
        state,
        virtual_token_reserves=state.virtual_token_reserves + token_amount,
        virtual_sol_reserves=state.virtual_sol_reserves - gross,
        real_token_reserves=state.real_token_reserves + token_amount,
        real_sol_reserves=state.real_sol_reserves - gross,
    )
    return SellQuote(gross, protocol_fee, creator_fee, net, _impact(state, after), after)


def with_held(state: CurveState, tokens: int) -> CurveState:
    """The curve as it would be if a paper position of ``tokens`` had really been bought: they are out of it and what they cost is in it.

    Matters when everybody else has left. The real curve is empty then and a paper sale would get nothing for tokens that, in reality, could still
    be sold for about what the coin cost at its launch."""
    left = state.virtual_token_reserves - tokens
    if tokens <= 0 or state.complete or left <= 0:
        return state
    paid_in = state.virtual_token_reserves * state.virtual_sol_reserves // left - state.virtual_sol_reserves
    return replace(
        state,
        virtual_token_reserves=left,
        virtual_sol_reserves=state.virtual_sol_reserves + paid_in,
        real_token_reserves=max(0, state.real_token_reserves - tokens),
        real_sol_reserves=state.real_sol_reserves + paid_in,
    )


def min_out_with_slippage(expected: int, slippage_bps: int) -> int:
    """Lower bound passed on-chain (``min_tokens_out`` / ``min_sol_output``)."""
    return expected * (BPS - slippage_bps) // BPS


# --------------------------------------------------------------------------- event replay


def state_before_trade(after: CurveState, *, is_buy: bool, sol_amount: int, token_amount: int) -> CurveState:
    """Reconstruct the pre-trade curve from a ``TradeEvent``'s post-trade reserves and amounts."""
    if is_buy:
        return replace(
            after,
            virtual_token_reserves=after.virtual_token_reserves + token_amount,
            virtual_sol_reserves=after.virtual_sol_reserves - sol_amount,
            real_token_reserves=after.real_token_reserves + token_amount,
            real_sol_reserves=after.real_sol_reserves - sol_amount,
            complete=False,
        )
    return replace(
        after,
        virtual_token_reserves=after.virtual_token_reserves - token_amount,
        virtual_sol_reserves=after.virtual_sol_reserves + sol_amount,
        real_token_reserves=after.real_token_reserves - token_amount,
        real_sol_reserves=after.real_sol_reserves + sol_amount,
    )


# --------------------------------------------------------------------------- internals


def _after_buy(state: CurveState, tokens_out: int, sol_in: int) -> CurveState:
    real_left = state.real_token_reserves - tokens_out
    return replace(
        state,
        virtual_token_reserves=state.virtual_token_reserves - tokens_out,
        virtual_sol_reserves=state.virtual_sol_reserves + sol_in,
        real_token_reserves=real_left,
        real_sol_reserves=state.real_sol_reserves + sol_in,
        complete=real_left == 0,
    )


def _impact(before: CurveState, after: CurveState) -> float:
    p0 = spot_price_lamports_per_token(before)
    p1 = spot_price_lamports_per_token(after)
    return 0.0 if p0 <= 0 else (p1 - p0) / p0 * 100.0
