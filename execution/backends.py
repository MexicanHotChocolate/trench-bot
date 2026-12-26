"""The execution backend: what happens to a trade after the engine decides on it.

It builds the same transaction a real trade would use (compute budget, idempotent ATA, pump v3
instruction with a slippage bound, tip), signs it with a throwaway key, then simulates it:

* :class:`SimulatedBackend` (paper / training)
  - buy: ``simulateTransaction`` on live mainnet with ``sigVerify=true`` (falls back to a LiteSVM
    fork of live state while the paper wallet key is unfunded);
  - sell: LiteSVM fork of live state with the paper position's balance (mainnet cannot simulate
    selling tokens the wallet does not hold);
  - then waits a landing delay and re-prices the trade on the curve
    state at landing time: if the slippage bound would fail, the trade is booked as reverted and
    pays the transaction fee; otherwise the fill is the *worse* of simulation-time and landing-time.
  - a configurable share of transactions is dropped in transit (no fill, no fee), as live ones are.

Exact integer quote math (``math_engine.bonding_curve``, verified against mainnet) is used to
derive fills for every bot in a group from one anchor simulation, so 20 genomes cost one
simulation per signal rather than twenty.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from solders.account import Account
from solders.keypair import Keypair
from solders.message import MessageV0
from solders.pubkey import Pubkey
from solders.transaction import VersionedTransaction

from chain.constants import DEFAULT_PUBKEY, SENDER_TIP_ACCOUNTS
from chain.pump_ix import TradeTarget, buy_exact_sol_in_v3, sell_v3
from chain.pump_state import TradeTick, curve_data_with, pump_codec
from chain.token_accounts import compute_budget, priority_fee_lamports, tip
from config import Settings
from execution.blockhash import BlockhashCache
from execution.chain_cache import ChainCache, ata_rent_lamports
from execution.litesvm_sim import CurveForkSimulator, ForkSnapshot
from math_engine.bonding_curve import CurveState, FeeBps, min_out_with_slippage, quote_buy_exact_sol_in, quote_sell, state_before_trade, with_held
from net.retry import RetriesExhausted
from rpc.budget import BudgetExceeded
from rpc.helius_client import RpcError, SolanaRpc

logger = logging.getLogger("trench.backend")

BASE_FEE_LAMPORTS = 5_000
SLOT_S = 0.4


@dataclass(frozen=True, slots=True)
class SeenState:
    """A curve state and the slot it is from, so two sources can be compared."""

    state: CurveState
    slot: int


StateProvider = Callable[[], SeenState | None]  # the newest state the trade stream has shown the engine


def newest(seen: SeenState | None, chain: SeenState) -> CurveState:
    """What the curve looks like now: the stream's last trade, unless the chain was read after it. On a quiet coin, or after a dropped
    connection, that last trade can be minutes old, and pricing a landing with it made good orders fail again and again."""
    return seen.state if seen is not None and seen.slot >= chain.slot else chain.state


@dataclass(frozen=True, slots=True)
class Fill:
    ok: bool
    reverted: bool
    dropped: bool
    error: str | None
    mode: str
    side: str  # "BUY" | "SELL"
    tokens: int = 0
    sol_curve: int = 0  # lamports into (buy) / out of (sell) the curve, before fees
    protocol_fee: int = 0
    creator_fee: int = 0
    tx_fee: int = 0
    tip: int = 0
    rent: int = 0  # buy: deposit paid for the token account; sell: refund when the account is closed
    units: int = 0
    rtt_ms: float = 0.0
    landing_ms: float = 0.0
    slot: int = 0
    signature: str = ""
    sim_tokens: int = 0
    landing_tokens: int = 0
    chain: SeenState | None = None  # the curve as read from the chain for this trade: the engine learns it from here

    @property
    def wallet_delta(self) -> int:
        """Signed SOL change of the wallet caused by this transaction."""
        if not self.ok:
            return -self.tx_fee if self.reverted else 0
        if self.side == "BUY":
            return -(self.sol_curve + self.protocol_fee + self.creator_fee + self.tx_fee + self.tip + self.rent)
        return self.sol_curve - self.protocol_fee - self.creator_fee - self.tx_fee - self.tip + self.rent


@dataclass(frozen=True, slots=True)
class BuyRequest:
    key: str  # caller's id (bot id)
    spend_lamports: int
    slippage_bps: int
    fresh_quote: bool = False  # set the limit from the price just read from the chain, not from the one that made the bot buy


@dataclass(slots=True)
class LandingModel:
    """Delay between deciding and landing; calibrated from live sends when they exist."""

    slots: int = 1
    jitter_slots: float = 0.5
    drop_rate: float = 0.02
    samples_ms: list[float] = field(default_factory=list)

    def sample_s(self, rng: random.Random) -> float:
        if len(self.samples_ms) >= 20:
            return rng.choice(self.samples_ms) / 1000.0
        return max(0.05, (self.slots + rng.uniform(0.0, self.jitter_slots)) * SLOT_S)

    def dropped(self, rng: random.Random) -> bool:
        return rng.random() < self.drop_rate


NEWBORN_TRIES = 5
DRIFT_WINDOW_S = 3600.0  # safe mode needs 3 quote/program mismatches within this window


def curve_fees(fees: FeeBps, account: Any) -> FeeBps:
    """Fees a curve trade really pays: no creator fee on cashback coins or on curves without a creator (the program
    charges the creator fee only when the curve names one; seen on 2026-11-19: two drifts, both on creator-less curves)."""
    if account is not None and (getattr(account, "is_cashback_coin", False) or getattr(account, "creator", None) == DEFAULT_PUBKEY):
        return FeeBps(protocol=fees.protocol, creator=0, lp=fees.lp)
    return fees


def _custom_error(err: object) -> int | None:
    match = re.search(r"Custom\D*(\d+)", str(err))
    return int(match.group(1)) if match else None


def _error_name(err: object) -> str:
    code = _custom_error(err)
    return f"{err} [{pump_codec().error_name(code)}]" if code is not None else str(err)


def _first_trade(logs: Sequence[str]) -> TradeTick | None:
    return next((TradeTick.from_event(e) for name, e in pump_codec().decode_log_events(logs) if name == "TradeEvent"), None)


def _fork_with(snapshot: ForkSnapshot, curve: Pubkey, state: CurveState, *, paid_in: int) -> ForkSnapshot:
    """The same moment on the chain, with a paper position's money and tokens in the coin's curve."""
    account = snapshot.accounts.get(curve)
    if account is None or paid_in <= 0:
        return snapshot
    changed = Account(account.lamports + paid_in, curve_data_with(bytes(account.data), state), account.owner, account.executable, account.rent_epoch)
    return ForkSnapshot({**snapshot.accounts, curve: changed}, snapshot.slot, snapshot.unix_timestamp)


class _TxBuilder:
    """Builds the identical signed transaction for paper and live."""

    def __init__(self, settings: Settings, wallet: Keypair, cache: ChainCache, blockhash: BlockhashCache) -> None:
        self.settings = settings
        self.wallet = wallet
        self.cache = cache
        self.blockhash = blockhash
        self.cu_ema: dict[str, float] = {"buy": 110_000.0, "sell": 75_000.0}
        self._rng = random.Random()

    def cu_limit(self, side: str, emergency: bool = False) -> int:
        limit = int(min(250_000, max(100_000 if side == "buy" else 80_000, self.cu_ema[side] * 1.15)))
        return int(limit * 1.2) if emergency else limit

    def cu_price(self, emergency: bool = False) -> int:
        return self.settings.priority_fee_microlamports * (3 if emergency else 1)

    def learn_units(self, side: str, units: int) -> None:
        if units > 0:
            self.cu_ema[side] = 0.8 * self.cu_ema[side] + 0.2 * units

    def tip_account(self) -> Pubkey:
        return self._rng.choice(SENDER_TIP_ACCOUNTS)

    def tx_fee(self, cu_limit: int, cu_price: int) -> int:
        return BASE_FEE_LAMPORTS + priority_fee_lamports(cu_limit, cu_price)

    async def build_buy(self, target: TradeTarget, spend: int, min_out: int, buyback: Pubkey) -> tuple[bytes, int, int]:
        cu_limit, cu_price = self.cu_limit("buy"), self.cu_price()
        user = self.wallet.pubkey()
        ixs = [
            *compute_budget(cu_limit, cu_price),
            *buy_exact_sol_in_v3(target, user, spendable_lamports=spend, min_tokens_out=min_out, buyback_recipient=buyback),
            tip(user, self.tip_account(), self.settings.sender_tip_lamports),
        ]
        message = MessageV0.try_compile(user, ixs, [], await self.blockhash.get())
        return bytes(VersionedTransaction(message, [self.wallet])), cu_limit, cu_price

    async def build_sell(self, target: TradeTarget, tokens: int, min_out: int, buyback: Pubkey, close: bool, emergency: bool) -> tuple[bytes, int, int]:
        cu_limit, cu_price = self.cu_limit("sell", emergency), self.cu_price(emergency)
        user = self.wallet.pubkey()
        ixs = [
            *compute_budget(cu_limit, cu_price),
            *sell_v3(target, user, token_amount=tokens, min_sol_output=min_out, buyback_recipient=buyback, close_account_after=close),
            tip(user, self.tip_account(), self.settings.sender_tip_lamports),
        ]
        message = MessageV0.try_compile(user, ixs, [], await self.blockhash.get())
        return bytes(VersionedTransaction(message, [self.wallet])), cu_limit, cu_price


class SimulatedBackend:
    mode = "PAPER_SIMULATE_TX"

    def __init__(
        self,
        settings: Settings,
        rpc: SolanaRpc,
        wallet: Keypair,
        cache: ChainCache,
        blockhash: BlockhashCache,
        fork: CurveForkSimulator,
        landing: LandingModel,
    ) -> None:
        self.settings = settings
        self.rpc = rpc
        self.wallet = wallet
        self.cache = cache
        self.blockhash = blockhash
        self.fork = fork
        self.landing = landing
        self.builder = _TxBuilder(settings, wallet, cache, blockhash)
        # Paper trading costs nothing: by default buys run on a LiteSVM fork of live state (real pump
        # program, real accounts). PAPER_BUY_SIM=mainnet opts into signed mainnet simulation instead,
        # which needs a funded wallet (never spent) and is only useful as a final check.
        self.mainnet_buys = settings.paper_buy_sim == "mainnet"
        self._rng = random.Random()
        self._funding_warned = False
        self.drift_events = 0
        self.drift_checks = 0
        self.last_drift = ""
        self.drift_times: list[float] = []  # recent mismatches: safe mode needs several close together, not stray one-offs over days

    def _check_drift(self, kind: str, mint: Pubkey, expected: tuple[int, ...], actual: tuple[int, ...]) -> None:
        """The real program and the local quote engine must agree to the lamport on identical state.

        A mismatch means pump.fun changed its math, fees or accounts; the engine stops opening trades
        after repeated mismatches so training never runs on wrong numbers.
        """
        self.drift_checks += 1
        if expected == actual:
            return
        self.drift_events += 1
        now = time.time()
        self.drift_times = [t for t in self.drift_times if now - t < DRIFT_WINDOW_S] + [now]
        self.last_drift = f"{kind} {mint}: expected {expected}, program gave {actual}"
        logger.error("DRIFT %s", self.last_drift)

    def recent_drifts(self) -> int:
        """Mismatches within the last DRIFT_WINDOW_S: a real change in pump.fun's math shows up on trade after trade."""
        now = time.time()
        return sum(1 for t in self.drift_times if now - t < DRIFT_WINDOW_S)

    # ------------------------------------------------------------------ buys

    async def buy_group(self, mint: Pubkey, token_program: Pubkey, requests: Sequence[BuyRequest], state_now: StateProvider) -> dict[str, Fill]:
        await self.cache.refresh_static()
        target = TradeTarget(mint=mint, base_token_program=token_program)
        seen = state_now()
        if seen is not None:
            state0 = seen.state
        else:
            _, curve = await self.cache.curve(mint)
            if curve is None:
                return {r.key: Fill(False, False, False, "curve_missing", self.mode, "BUY") for r in requests}
            state0 = curve.curve
        fees0 = self.cache.fees_for(state0)
        anchor = max(requests, key=lambda r: r.spend_lamports)
        min_outs = {r.key: min_out_with_slippage(quote_buy_exact_sol_in(state0, r.spend_lamports, fees0).tokens_out, r.slippage_bps) for r in requests}

        def requote(curve: CurveState) -> int:
            """A coin in its first second: snipers moved the price far past the launch before anybody could have sent an order."""
            for r in requests:
                if r.fresh_quote and not curve.complete:
                    min_outs[r.key] = min_out_with_slippage(quote_buy_exact_sol_in(curve, r.spend_lamports, self.cache.fees_for(curve)).tokens_out, r.slippage_bps)
            return min_outs[anchor.key]

        buyback = self.cache.buyback_recipient(int(time.time()))
        started = time.perf_counter()
        try:
            outcome = await self._anchor_buy(target, anchor.spend_lamports, min_outs[anchor.key], buyback, requote)
        except (RpcError, RetriesExhausted, BudgetExceeded, RuntimeError) as exc:
            return {r.key: Fill(False, False, False, f"infra: {exc}", self.mode, "BUY") for r in requests}
        rtt_ms = (time.perf_counter() - started) * 1000.0
        sim_mode, err, units, trade, cu_limit, cu_price, slot = outcome
        tx_fee = self.builder.tx_fee(cu_limit, cu_price)
        if err is not None:
            if _custom_error(err) is None and "insufficient" not in str(err).lower():
                return {r.key: Fill(False, False, False, f"infra: {err}", sim_mode, "BUY") for r in requests}
            return {r.key: Fill(False, True, False, _error_name(err), sim_mode, "BUY", tx_fee=tx_fee, units=units, rtt_ms=rtt_ms, slot=slot) for r in requests}
        if trade is None:
            return {r.key: Fill(False, False, False, "no TradeEvent in simulation", sim_mode, "BUY") for r in requests}
        self.builder.learn_units("buy", units)
        pre_sim = state_before_trade(trade.after, is_buy=True, sol_amount=trade.sol_amount, token_amount=trade.token_amount)
        delay = self.landing.sample_s(self._rng)
        await asyncio.sleep(delay)
        state1 = newest(state_now(), SeenState(pre_sim, slot))
        fees1 = self.cache.fees_for(state1)
        rent = ata_rent_lamports(token_program)
        fills: dict[str, Fill] = {}
        for request in requests:
            common = {"mode": sim_mode, "side": "BUY", "units": units, "rtt_ms": rtt_ms, "landing_ms": delay * 1000.0, "slot": slot}
            if self.landing.dropped(self._rng):
                fills[request.key] = Fill(False, False, True, "dropped_in_transit", **common)
                continue
            at_sim = quote_buy_exact_sol_in(pre_sim, request.spend_lamports, fees0)
            at_landing = quote_buy_exact_sol_in(state1, request.spend_lamports, fees1)
            if state1.complete or at_landing.tokens_out < min_outs[request.key] or at_sim.tokens_out < min_outs[request.key]:
                fills[request.key] = Fill(False, True, False, "slippage_at_landing", tx_fee=tx_fee, **common)
                continue
            chosen = at_sim if at_sim.tokens_out <= at_landing.tokens_out else at_landing
            fills[request.key] = Fill(
                True, False, False, None,
                tokens=chosen.tokens_out, sol_curve=chosen.sol_into_curve, protocol_fee=chosen.protocol_fee, creator_fee=chosen.creator_fee,
                tx_fee=tx_fee, tip=self.settings.sender_tip_lamports, rent=rent,
                sim_tokens=at_sim.tokens_out, landing_tokens=at_landing.tokens_out, **common,
            )
        return fills

    async def _anchor_buy(self, target: TradeTarget, spend: int, min_out: int, buyback: Pubkey, requote: Callable[[CurveState], int]) -> tuple[str, object, int, TradeTick | None, int, int, int]:
        """(mode, err, units, trade, cu_limit, cu_price, slot) for the anchor (largest) buy."""
        if self.mainnet_buys:
            raw, cu_limit, cu_price = await self.builder.build_buy(target, spend, min_out, buyback)
            sim = await self.rpc.simulate(raw, sig_verify=True, replace_blockhash=False, commitment="processed")
            if sim.err is not None and "BlockhashNotFound" in str(sim.err):
                self.blockhash.invalidate()
                raw, cu_limit, cu_price = await self.builder.build_buy(target, spend, min_out, buyback)
                sim = await self.rpc.simulate(raw, sig_verify=True, replace_blockhash=False, commitment="processed")
            unfunded = sim.err is not None and any(s in str(sim.err) for s in ("AccountNotFound", "InsufficientFundsForFee", "InsufficientFundsForRent"))
            if sim.err is not None and _custom_error(sim.err) == 1 and any("insufficient lamports" in line for line in sim.logs):
                unfunded = True
            if not unfunded:
                return "mainnet_simulate", sim.err, sim.units_consumed, _first_trade(sim.logs), cu_limit, cu_price, sim.slot
            self.mainnet_buys = False
            if not self._funding_warned:
                self._funding_warned = True
                logger.info(
                    "PAPER_BUY_SIM=mainnet needs a funded wallet (%s); using the no-cost LiteSVM fork for buys instead.",
                    self.wallet.pubkey(),
                )
        if not self.cache.elfs:
            await self.cache.load_programs()
        snapshot, decoded = await self.cache.fork_snapshot(target, self.wallet.pubkey(), buyback)
        for _ in range(NEWBORN_TRIES):
            if decoded is not None:
                break
            await asyncio.sleep(SLOT_S)  # a coin born a second ago: the server we asked may be a block behind the one that told us
            snapshot, decoded = await self.cache.fork_snapshot(target, self.wallet.pubkey(), buyback)
        if decoded is not None:
            min_out = requote(decoded.curve)
        cu_limit, cu_price = self.builder.cu_limit("buy"), self.builder.cu_price()
        result = await asyncio.to_thread(
            self.fork.simulate_buy, snapshot, target=target, wallet=self.wallet, spendable_lamports=spend, min_tokens_out=min_out,
            buyback_recipient=buyback, cu_limit=cu_limit, cu_price_microlamports=cu_price,
            tip_account=self.builder.tip_account(), tip_lamports=self.settings.sender_tip_lamports,
        )
        if result.ok and result.trade is not None and decoded is not None and not decoded.curve.is_mayhem_mode:
            quote = quote_buy_exact_sol_in(decoded.curve, spend, curve_fees(self.cache.fees_for(decoded.curve), decoded))
            self._check_drift("buy", target.mint, (quote.tokens_out, quote.sol_into_curve, quote.protocol_fee, quote.creator_fee),
                              (result.trade.token_amount, result.trade.sol_amount, result.trade.protocol_fee, result.trade.creator_fee))
        return "litesvm_fork", (None if result.ok else result.error), result.units_consumed, result.trade, cu_limit, cu_price, snapshot.slot

    async def recheck_funding(self) -> bool:
        """Only with PAPER_BUY_SIM=mainnet: switch back to mainnet simulation once the burner is funded."""
        if self.settings.paper_buy_sim != "mainnet" or self.mainnet_buys:
            return self.mainnet_buys
        balance = await self.rpc.get_balance(self.wallet.pubkey())
        if balance >= int(self.settings.max_position_sol * 1e9) + 10_000_000:
            self.mainnet_buys = True
            logger.info("Burner funded (%.4f SOL): paper buys use signed mainnet simulation again.", balance / 1e9)
        return self.mainnet_buys

    # ------------------------------------------------------------------ sells

    async def sell(
        self,
        mint: Pubkey,
        token_program: Pubkey,
        *,
        tokens: int,
        slippage_bps: int,
        close_account: bool,
        emergency: bool,
        state_now: StateProvider,
        held: int = 0,
    ) -> Fill:
        """``held``: all tokens of this paper position. The real curve never saw it being bought, so it is put in first (bonding_curve.with_held)."""
        await self.cache.refresh_static()
        if not self.cache.elfs:
            await self.cache.load_programs()
        target = TradeTarget(mint=mint, base_token_program=token_program)
        buyback = self.cache.buyback_recipient(int(time.time()))
        started = time.perf_counter()
        try:
            snapshot, decoded = await self.cache.fork_snapshot(target, self.wallet.pubkey(), buyback)
        except (RpcError, RetriesExhausted, BudgetExceeded) as exc:
            return Fill(False, False, False, f"infra: {exc}", "litesvm_fork", "SELL")
        if decoded is None:
            return Fill(False, False, False, "curve_missing", "litesvm_fork", "SELL")
        held = max(held, tokens)
        chain = SeenState(decoded.curve, snapshot.slot)
        if decoded.curve.complete:
            return Fill(False, False, False, "curve_complete", "litesvm_fork", "SELL", chain=chain)
        state0 = with_held(decoded.curve, held)
        snapshot = _fork_with(snapshot, target.bonding_curve, state0, paid_in=state0.real_sol_reserves - decoded.curve.real_sol_reserves)
        fees0 = curve_fees(self.cache.fees_for(state0), decoded)
        min_out = min_out_with_slippage(quote_sell(state0, tokens, fees0).net_sol, slippage_bps)
        cu_limit, cu_price = self.builder.cu_limit("sell", emergency), self.builder.cu_price(emergency)
        tx_fee = self.builder.tx_fee(cu_limit, cu_price)
        result = await asyncio.to_thread(
            self.fork.simulate_sell, snapshot, target=target, wallet=self.wallet, token_amount=tokens, min_sol_output=min_out,
            buyback_recipient=buyback, close_account_after=close_account, cu_limit=cu_limit, cu_price_microlamports=cu_price,
            tip_account=self.builder.tip_account(), tip_lamports=self.settings.sender_tip_lamports,
        )
        rtt_ms = (time.perf_counter() - started) * 1000.0
        common = {"mode": "litesvm_fork", "side": "SELL", "units": result.units_consumed, "rtt_ms": rtt_ms, "slot": snapshot.slot, "chain": chain}
        if not result.ok:
            code = _custom_error(result.error)
            if code is not None:
                return Fill(False, True, False, result.error, tx_fee=tx_fee, **common)
            return Fill(False, False, False, f"infra: {result.error}", **common)
        trade = result.trade
        if trade is None:
            return Fill(False, False, False, "no TradeEvent in fork", **common)
        if not state0.is_mayhem_mode:
            expected = quote_sell(state0, tokens, fees0)
            self._check_drift("sell", mint, (expected.gross_sol, expected.protocol_fee, expected.creator_fee),
                              (trade.sol_amount, trade.protocol_fee, trade.creator_fee))
        self.builder.learn_units("sell", result.units_consumed)
        pre_fork = state_before_trade(trade.after, is_buy=False, sol_amount=trade.sol_amount, token_amount=trade.token_amount)
        delay = self.landing.sample_s(self._rng)
        await asyncio.sleep(delay)
        common["landing_ms"] = delay * 1000.0
        if self.landing.dropped(self._rng):
            return Fill(False, False, True, "dropped_in_transit", **common)
        seen = state_now()
        state1 = with_held(seen.state, held) if seen is not None and seen.slot >= snapshot.slot else pre_fork
        if state1.complete:
            return Fill(False, True, False, "curve_completed_before_landing", tx_fee=tx_fee, **common)
        at_fork = quote_sell(pre_fork, tokens, fees0)
        at_landing = quote_sell(state1, tokens, self.cache.fees_for(state1))
        if at_landing.net_sol < min_out:
            return Fill(False, True, False, "slippage_at_landing", tx_fee=tx_fee, **common)
        chosen = at_fork if at_fork.net_sol <= at_landing.net_sol else at_landing
        return Fill(
            True, False, False, None,
            tokens=tokens, sol_curve=chosen.gross_sol, protocol_fee=chosen.protocol_fee, creator_fee=chosen.creator_fee,
            tx_fee=tx_fee, tip=self.settings.sender_tip_lamports, rent=ata_rent_lamports(token_program) if close_account else 0,
            sim_tokens=at_fork.net_sol, landing_tokens=at_landing.net_sol, **common,
        )


    async def sell_amm(self, mint: Pubkey, token_program: Pubkey, *, tokens: int, slippage_bps: int, close_account: bool, emergency: bool) -> Fill:
        """Sell a graduated coin on PumpSwap (``sell_v2``) on a fork of the live pool, with the same landing realism as curve sells:
        quote on the fork, wait the sampled landing delay, re-run against fresh pool state, book the worse of the two, and
        revert (paying the fee) when the landing price misses the slippage limit."""
        if not self.cache.elfs:
            await self.cache.load_programs()
        try:
            pool = await self.cache.amm_pool(mint)
        except (RpcError, RetriesExhausted, BudgetExceeded) as exc:
            return Fill(False, False, False, f"infra: {exc}", "litesvm_fork", "SELL")
        if pool is None:
            return Fill(False, False, False, "pool_pending", "litesvm_fork", "SELL")  # migration not landed yet: retry shortly
        if pool.is_cashback:
            return Fill(False, False, False, "cashback_pool_unsupported", "litesvm_fork", "SELL")
        salt = int(time.time())
        cu_limit, cu_price = 200_000, self.builder.cu_price(emergency)
        tx_fee = self.builder.tx_fee(cu_limit, cu_price)
        started = time.perf_counter()

        async def run(min_out: int) -> tuple[object, int]:
            snapshot, buyback = await self.cache.amm_fork_snapshot(pool, self.wallet.pubkey(), salt)
            result = await asyncio.to_thread(
                self.fork.simulate_amm_sell, snapshot, pool=pool, wallet=self.wallet, base_token_program=token_program,
                buyback_token_account=buyback, token_amount=tokens, min_quote_out=min_out, close_base_after=close_account,
                cu_limit=cu_limit, cu_price_microlamports=cu_price, tip_account=self.builder.tip_account(), tip_lamports=self.settings.sender_tip_lamports,
            )
            return result, snapshot.slot

        try:
            first, slot = await run(0)
        except (RpcError, RetriesExhausted, BudgetExceeded, RuntimeError) as exc:
            return Fill(False, False, False, f"infra: {exc}", "litesvm_fork", "SELL")
        common = {"mode": "litesvm_fork", "side": "SELL", "units": first.units_consumed, "rtt_ms": (time.perf_counter() - started) * 1000.0, "slot": slot}
        if not first.ok or first.event is None:
            return Fill(False, False, False, f"infra: {first.error}", **common)
        min_out = min_out_with_slippage(int(first.event["user_quote_amount_out"]), slippage_bps)
        delay = self.landing.sample_s(self._rng)
        await asyncio.sleep(delay)
        common["landing_ms"] = delay * 1000.0
        if self.landing.dropped(self._rng):
            return Fill(False, False, True, "dropped_in_transit", **common)
        try:
            landed, slot = await run(min_out)
        except (RpcError, RetriesExhausted, BudgetExceeded, RuntimeError) as exc:
            return Fill(False, False, False, f"infra: {exc}", **common)
        common["slot"] = slot
        if not landed.ok:
            if landed.error and "Custom(" in landed.error:
                return Fill(False, True, False, f"amm: {landed.error}", tx_fee=tx_fee, **common)  # e.g. ExceededSlippage at landing
            return Fill(False, False, False, f"infra: {landed.error}", **common)
        a, b = first.event, landed.event or first.event
        e = a if int(a["user_quote_amount_out"]) <= int(b["user_quote_amount_out"]) else b  # the worse of quote time and landing time
        protocol = int(e["protocol_fee"]) + int(e["lp_fee"]) + int(e.get("buyback_fee") or 0) + int(e.get("holder_rewards") or 0)
        creator = int(e["coin_creator_fee"])
        received = int(e["user_quote_amount_out"])
        return Fill(
            True, False, False, None, tokens=tokens, sol_curve=received + protocol + creator, protocol_fee=protocol, creator_fee=creator,
            tx_fee=tx_fee, tip=self.settings.sender_tip_lamports, rent=ata_rent_lamports(token_program) if close_account else 0,
            sim_tokens=int(a["user_quote_amount_out"]), landing_tokens=int(b["user_quote_amount_out"]), **common,
        )


__all__ = ["BuyRequest", "Fill", "ForkSnapshot", "LandingModel", "SeenState", "SimulatedBackend"]
