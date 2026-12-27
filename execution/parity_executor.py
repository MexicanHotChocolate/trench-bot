"""The trading engine. Everything it does is paper trading.

Signal -> risk & sizing -> build/sign -> simulate on a fork of live chain state -> settle -> ledger.
The transaction is the real one; it is never sent.

Responsibilities:
* entries: group the genomes of a signal, size each from its own (virtual) equity, execute;
* exits: per position, evaluate the strategy's exit rules on every update and execute;
* reflex: on every trade tick of a held coin, dump/dev-sell detection triggers emergency exits;
* bookkeeping: positions & fills go to the trainer (single DB writer) via the ``fills`` ring;
  open positions are restored from the database after a restart.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import orjson
from solders.pubkey import Pubkey

from chain.constants import associated_token_address, bonding_curve_pda
from chain.pump_state import BondingCurveAccount
from config import DATA_DIR, Settings
from db.filters import not_arena, only_arena
from db.schema import open_reader
from execution.backends import BuyRequest, Fill, LandingModel, SeenState, SimulatedBackend
from execution.blockhash import BlockhashCache
from execution.chain_cache import ChainCache, ata_rent_lamports
from execution.litesvm_sim import CurveForkSimulator
from execution.wallet import load_or_create_burner
from filters.anti_rug_ml import GateResult
from filters.holder_groups import HolderRead, price_drop_pct, read_holders
from ipc import quick_settings as quick
from ipc.bus import Bus, Cursor, MsgKind, MultiCursor, publish
from ipc.records import read_tick
from ipc.shm_ring import TICK_HISTORY, TICK_IS_BUY, TICK_MIGRATION, TICK_STATE_ONLY, TICK_TRACKED_WALLET
from ipc.shm_counters import utc_day
from trainer.paper_ledger import UNPROVEN_SHARE, read_paper_ledger
from ipc.status_file import PAUSE_FLAG, read_json, write_status
from math_engine.bonding_curve import CurveState, progress_pct, quote_sell, with_held
from math_engine.features import TokenFeatures
from rpc.helius_client import SolanaRpc
from strategies.base import TESTED_SALE_WAIT_S, ExitDecision, PositionView, TokenContext, panic_reason
from strategies.registry import strategy as strategy_for

logger = logging.getLogger("trench.engine")
ARENA_MATCH = DATA_DIR / "arena" / "match.json"  # compete mode (trainer/arena.py): who races, stakes, refills
RESTORED_MIGRATED_AT = 1.0  # a restored graduated position: its hold window is long past, sell at once (and never call it a hold)
GRADUATED_ESTIMATE_AFTER_S = 1800.0  # paper: an unsellable graduated position is booked at an estimate after 30 min
GRADUATED_ESTIMATE_HAIRCUT = 0.92  # a little below what prompt graduation sales get (~0.93-0.95 net of rent, trainer/replay.py): it books a sale we could not simulate

ROLE = "engine"
MIN_POSITION_LAMPORTS = 10_000_000  # 0.01 SOL
EMERGENCY_SLIPPAGE_BPS = 2_500
# Exits that protect the trade: they accept a falling price at once and try again without a break. A stop loss used to insist on the
# price it saw (3% slippage) and wait 1 s, then 2 s after each failed try, while the coin kept falling.
URGENT_EXITS = frozenset({"stop_loss", "trailing_stop", "progress_stop", "user_stop", "bot_retired", "ride_over"})
# In and out within a minute. One rides a crash crew on purpose (strategies/launch_ride.py), the other asks an AI that knows more than the guards
# (strategies/pilot.py): what protects the other bots from crews does not apply to them
RIDES = frozenset({"launch_ride", "pilot"})
URGENT_AT_ONCE = 5  # this often without a break; then something is wrong with the coin, and every try costs a network fee
URGENT_WAIT_MAX_S = 4.0  # between tries when the chain could not be read; other exits wait up to 30 s
HELD_REFRESH_S = 5.0  # how often coins we hold are looked at...
HELD_STALE_S = 10.0  # ...and read from the chain when the streams have been silent on them this long
_NO_GATE = GateResult(passed=True, p_rug=0.0, reasons=(), risks={})


def _read_bot_controls() -> set[str]:
    """Bots you paused from the app (data/bot_controls.json); they keep managing open positions."""
    try:
        data = orjson.loads((DATA_DIR / "bot_controls.json").read_bytes())
        return {bot for bot, conf in data.items() if isinstance(conf, dict) and conf.get("paused")}
    except (OSError, ValueError):
        return set()


@dataclass(slots=True)
class BotAccount:
    bot_id: str
    strategy: str
    params: dict[str, Any]
    equity_lamports: int
    day: int = 0
    day_pnl: int = 0
    open_positions: set[str] = field(default_factory=set)
    start_equity: int = 0
    loss_streak: int = 0
    cooloff_until: float = 0.0
    portion_realized: int = 0  # net result since this bot's portion was last reset (paper)
    training: bool = False  # portion used up: no new entries until the trainer has retrained it and reset the portion
    portion_sol: float | None = None  # this bot's share of the paper wallet by its tier (None = the default)
    benched: bool = False  # sitting out: its rules lose on the newest coins (trainer/training.py); no new entries until cleared
    tier: str = "normal"  # star | normal | weak | drainer: its live record since its last rule change (trainer stake review)
    proven: bool = False  # its record is a profit that luck would hardly explain (trainer/paper_ledger.py proof): only then it bets the normal size

    def star_pass(self, qs: dict[str, Any]) -> bool:
        """A paper star goes first among twins and is not paused by a losing streak, the daily loss limit or a wallet-wide retrain
        (2026-11-20: Bot_06_g3's signals skipped by its cool-off replayed +12% a trade and by the 07:12 wallet retrain +52%; across
        all bots, cool-off and daily-limit skips did better than the trades that went through)."""
        return bool(qs.get("stars_first")) and self.tier == "star"


TIER_RANK = {"star": 0, "normal": 1, "weak": 2, "drainer": 3}
# Rug guard (2026-11-20): every pump.fun coin mints one billion tokens (6 decimals). On normal final-stretch coins no single wallet holds
# more than ~4% of the supply; rug setups showed one wallet with 42-64% (bundle wallets consolidate into it by transfer, which curve trades
# never show), and that wallet dumps the curve in one sell. Read the holders on-chain before buying and while holding.
PUMP_SUPPLY = 1_000_000_000 * 10**6
HOLDER_ALARM_EVERY_S = 90.0  # how often an open position's coin is re-checked while it is on the curve
HOLDER_POLL_FLOOR = 1500.0  # holder checks stop when fewer poll credits than this are left today (the curve poller comes first)
START_RETRY_S = 5.0  # the first wait when the chain cannot be reached at the start
HOLDER_REFUSED_AFTER = 2  # holder reads refused in a row before the engine stops asking...
HOLDER_REFUSED_S = 600.0  # ...for this long: the free public server never answers this request, and asking cost up to 2 s before every buy


def top_holder_pct(largest: list[dict[str, Any]], exclude: set[str], supply: int = PUMP_SUPPLY) -> float:
    """The biggest single token account's share of the supply (%), leaving out ``exclude`` (the bonding curve's own account, which holds
    the unsold supply). ``largest`` is getTokenLargestAccounts' value list."""
    return read_holders(largest, exclude, supply).top_pct


def twin_order(candidates: list[Any], bots: dict[str, BotAccount], stars_first: bool) -> list[Any]:
    """The order in which the bots of one signal get their pick (only the first that may trade takes the coin): random, so each
    gets its turn; with ``stars_first`` a paper star picks first and a weak bot last (still random within a tier)."""
    out = list(candidates)
    random.shuffle(out)
    if stars_first:
        out.sort(key=lambda e: TIER_RANK.get(getattr(bots.get(str(e[0])), "tier", "normal"), 1))
    return out


@dataclass(slots=True)
class Position:
    position_id: str
    bot_id: str
    mint: str
    mint_key: Pubkey
    strategy: str
    venue: str
    mode: str
    token_program: Pubkey
    signal_ts_ms: int
    opened_ts: float
    entry_progress: float
    cost_lamports: int
    rent_lamports: int
    tokens_initial: int
    tokens_remaining: int
    realized_lamports: int = 0
    high_water_lamports: int = 0
    mark_lamports: int = 0
    partial_done: int = 0
    status: str = "OPEN"
    entry_dev_sold_pct: float = 0.0
    trigger_wallets: tuple[str, ...] = ()
    ref_low: float = 0.0
    ref_high: float = 0.0
    migrated: bool = False
    migrated_at: float = 0.0  # when the exit loop first saw it graduated (the post-graduation hold counts from here)
    orphan: bool = False  # its bot was replaced by evolution while it held the coin: sold at once (bot_retired)
    exiting: bool = False
    exit_attempts: int = 0
    next_exit_try: float = 0.0
    entry_fill: dict[str, Any] = field(default_factory=dict)
    exit_totals: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    exit_reason: str = ""
    exit_signal_ts_ms: int = 0


class TradingEngine:
    _holder_refusals = 0  # holder reads the server refused in a row
    _holder_ask_after = 0.0  # do not ask it again before this

    def __init__(self, settings: Settings, bus: Bus, rpc: SolanaRpc) -> None:
        self.settings = settings
        self.bus = bus
        self.rpc = rpc
        self._holder_cache: dict[str, tuple[float, HolderRead]] = {}  # mint -> (checked at, what its big holders have)
        self.crowds: dict[str, dict[str, Any]] = {}  # mint -> who is behind it, counted from its trades (streams/crowd.py)
        self.wallet, created = load_or_create_burner(settings.burner_keypair_path)
        if created:
            logger.info("Created paper wallet key %s (keys/burner.json). It signs paper transactions and needs no SOL for paper trading.", self.wallet.pubkey())
        self.cache = ChainCache(rpc, DATA_DIR / "programs")
        self.blockhash = BlockhashCache(rpc, max_age_s=settings.blockhash_refresh_s)
        self.landing = LandingModel(slots=settings.landing_delay_slots)
        self.paper: SimulatedBackend | None = None
        self.bots: dict[str, BotAccount] = {}
        self.positions: dict[str, Position] = {}
        self.by_mint: dict[str, set[str]] = defaultdict(set)
        self.curve_states: dict[str, tuple[CurveState, float, int]] = {}  # mint -> (state, seen at, slot)
        self.features: dict[str, TokenFeatures] = {}
        self.creators: dict[str, bytes] = {}
        self.dex: dict[str, dict[str, Any]] = {}
        self.dex_history: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=720))
        self.tracked_sells: dict[str, deque[tuple[str, float]]] = defaultdict(lambda: deque(maxlen=64))
        self.tested_sales: dict[str, deque[tuple[float, bytes, float]]] = defaultdict(lambda: deque(maxlen=64))  # mint -> (when, wallet, % of supply)
        self.paused = PAUSE_FLAG.exists()  # the pause survives restarts until you resume
        self.safe_mode = False
        self.safe_reason = ""
        self.upgrades_seen = 0
        self.last_signal_ts = 0.0
        self._tick_last = bus.ticks.head
        self._signals = MultiCursor(bus.signals)
        self._events = Cursor(bus.events, from_start=True)
        self._commands = MultiCursor(bus.commands.values())
        self.paused_bots: set[str] = _read_bot_controls()
        self.pool_realized = 0  # net result of every closed paper trade this wallet epoch
        self.wallet_epoch: dict[str, Any] = {"epoch": 1, "since_ms": 0, "start_sol": settings.paper_pool_sol}
        self.wallet_training = False
        self.match: dict[str, Any] | None = None  # compete mode (trainer/arena.py), loaded with the portions
        self._tasks: set[asyncio.Task[None]] = set()
        self.stats: dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------ startup

    async def start(self) -> None:
        self.bus.counters.claim(ROLE)
        fork = CurveForkSimulator(await self._first_contact())
        self.paper = SimulatedBackend(self.settings, self.rpc, self.wallet, self.cache, self.blockhash, fork, self.landing)
        self._load_bots()
        self._restore_positions()
        self._load_landing_samples()
        self._load_pool()
        if self.settings.paper_buy_sim == "mainnet":
            try:
                balance = await self.rpc.get_balance(self.wallet.pubkey())
                if balance < int(self.settings.max_position_sol * 1e9) + 10_000_000:
                    self.paper.mainnet_buys = False
                    logger.info("PAPER_BUY_SIM=mainnet but the burner holds %.4f SOL: using the no-cost fork until it is funded.", balance / 1e9)
            except Exception as exc:  # balance check is advisory
                logger.warning("Could not read burner balance: %s", exc)
        logger.info("Engine ready: %d bots, %d open positions restored, paper buys via %s, burner %s",
                    len(self.bots), len(self.positions),
                    "signed mainnet simulation" if self.paper.mainnet_buys else "LiteSVM fork (no SOL needed)", self.wallet.pubkey())

    async def _first_contact(self) -> dict[Pubkey, bytes]:
        """Fees and program code from the chain, some 40 MB on the very first start. Without internet, or with a very slow one, this used to crash the
        engine again and again until the supervisor gave up on it for half an hour. Now it waits and says so."""
        async def alive() -> None:
            while True:  # a slow download is not a hung process
                self.bus.counters.heartbeat(ROLE)
                await asyncio.sleep(5.0)

        beating, wait = asyncio.create_task(alive()), START_RETRY_S
        try:
            while True:
                try:
                    await self.cache.refresh_static(force=True)
                    return await self.cache.load_programs()
                except Exception as exc:
                    logger.warning("The Solana server does not answer (%s). No trades until it does; trying again in %.0f s.", type(exc).__name__, wait)
                    await asyncio.sleep(wait)
                    wait = min(60.0, wait * 2)
        finally:
            beating.cancel()

    def _db_rows(self, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
        if not self.settings.db_path.exists():
            return []
        conn = open_reader(self.settings.db_path)
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def _load_bots(self) -> None:
        bankroll = int(self.settings.bankroll_sol * 1e9)
        rows = self._db_rows("SELECT bot_id, strategy_type, params_json, net_pnl_lamports FROM bot_genomes WHERE is_alive = 1")
        ledger_bots = read_paper_ledger()["bots"]  # each bot's bench flag and stake survive a genome reload (they used to reset to defaults)
        fresh: dict[str, BotAccount] = {}
        for row in rows:
            existing = self.bots.get(row["bot_id"])
            entry = ledger_bots.get(row["bot_id"]) or {}
            stake = entry.get("portion_sol")
            fresh[row["bot_id"]] = BotAccount(
                bot_id=row["bot_id"],
                strategy=row["strategy_type"],
                params=orjson.loads(row["params_json"]),
                equity_lamports=bankroll + int(row["net_pnl_lamports"] or 0),
                day=existing.day if existing else utc_day(),
                day_pnl=existing.day_pnl if existing else 0,
                open_positions=existing.open_positions if existing else set(),
                start_equity=bankroll,
                loss_streak=existing.loss_streak if existing else 0,
                cooloff_until=existing.cooloff_until if existing else 0.0,
                portion_realized=existing.portion_realized if existing else 0,
                training=existing.training if existing else bool(entry.get("training")),
                benched=bool(entry.get("benched")),
                portion_sol=float(stake) if isinstance(stake, (int, float)) and stake > 0 else None,
                tier=str(entry.get("tier") or "normal"),
                proven=bool(entry.get("proven")),
            )
        self.bots = fresh

    def _restore_positions(self) -> None:
        rows = self._db_rows("SELECT * FROM positions_ledger WHERE status IN ('OPEN', 'PARTIAL', 'AWAITING_PUMPSWAP')")
        # Coins that graduated before or while the engine was down have no curve left to read: without this a restored
        # position waits for a migration message that never comes (2026-11-19: two positions sold 18 minutes late).
        mints = sorted({row["mint_or_symbol"] for row in rows})
        graduated = {r[0] for r in self._db_rows(
            f"SELECT mint_address FROM token_audit_cache WHERE graduated_to_dex = 1 AND mint_address IN ({','.join('?' * len(mints))})", tuple(mints))} if mints else set()
        for row in rows:
            bot = self.bots.get(row["bot_id"])
            if row["venue"] != "PUMPFUN":
                continue
            mint = row["mint_or_symbol"]
            pos = Position(
                position_id=row["position_id"], bot_id=row["bot_id"], mint=mint, mint_key=Pubkey.from_string(mint),
                strategy=row["strategy_type"], venue=row["venue"], mode=row["execution_mode"],
                token_program=Pubkey.from_string(row["token_program"]) if "token_program" in row.keys() and row["token_program"] else Pubkey.default(),
                signal_ts_ms=int(row["entry_signal_ts_ms"]), opened_ts=int(row["entry_signal_ts_ms"]) / 1000.0,
                entry_progress=float(row["entry_progress"] or 0.0) if "entry_progress" in row.keys() else 0.0,
                cost_lamports=int(row["entry_spend_lamports"]), rent_lamports=int(row["entry_rent_lamports"]),
                tokens_initial=int(row["entry_tokens"]), tokens_remaining=int(row["tokens_remaining"]),
                realized_lamports=int(row["realized_lamports"] or 0), high_water_lamports=int(row["high_water_mark_lamports"] or 0),
                status=row["status"],
            )
            if pos.token_program == Pubkey.default():
                continue  # cannot rebuild the trade accounts without the token program
            if pos.status == "AWAITING_PUMPSWAP" or mint in graduated:
                pos.migrated = True  # graduated while held: the exit loop sells it on PumpSwap
                pos.migrated_at = RESTORED_MIGRATED_AT  # the post-graduation window is over or unknown: sell at once
            self.positions[pos.position_id] = pos
            self.by_mint[mint].add(pos.position_id)
            if bot is not None:
                bot.open_positions.add(pos.position_id)
            self._command(MsgKind.WATCH, {"mint": mint, "reason": f"pos:{pos.position_id}"})
        self._mark_orphans()

    def _mark_orphans(self) -> None:
        """A paper position whose bot is gone (evolution replaced the bot while it held the coin) has nobody to manage it: the exit loop
        sells it at once (2026-11-29: Bot_16_g2's position from 11-22 sat open for a week after the bot was replaced)."""
        for pos in self.positions.values():
            if pos.bot_id not in self.bots and not pos.orphan:
                pos.orphan = True
                logger.warning("%s's position in %s has no bot any more (replaced by evolution): selling it", pos.bot_id, pos.mint[:8])

    def _load_pool(self) -> None:
        """Wallet epoch and per-bot portions from data/paper_ledger.json (the trainer owns it), results from the ledger."""
        ledger = read_paper_ledger()
        self.wallet_epoch = ledger["wallet"]
        since = int(self.wallet_epoch.get("since_ms", 0))
        # compete-match trades have their own stakes: they never drain the training wallet or a bot's portion (db/filters.py)
        rows = self._db_rows("SELECT COALESCE(SUM(net_realized_pnl_lamports), 0) AS net FROM positions_ledger "
                             f"WHERE execution_mode = 'PAPER_SIMULATE_TX' AND closed_ts_ms IS NOT NULL AND closed_ts_ms >= ? AND {not_arena()}", (since,))
        self.pool_realized = int(rows[0]["net"] or 0) if rows else 0
        rows = self._db_rows("SELECT bot_id, closed_ts_ms, net_realized_pnl_lamports FROM positions_ledger WHERE execution_mode = 'PAPER_SIMULATE_TX' "
                             f"AND closed_ts_ms IS NOT NULL AND closed_ts_ms >= ? AND {not_arena()}", (since,))
        match_rows = self._db_rows("SELECT bot_id, closed_ts_ms, net_realized_pnl_lamports FROM positions_ledger WHERE execution_mode = 'PAPER_SIMULATE_TX' "
                                   f"AND closed_ts_ms IS NOT NULL AND {only_arena()}") if self._load_match() or self.match else []
        self._load_match()
        for bot in self.bots.values():
            bot_since = max(since, int((ledger["bots"].get(bot.bot_id) or {}).get("since_ms", 0)))
            source = rows
            if self._in_match(bot.bot_id):  # in a match the portion is the match stake: count only this match's trades against it
                bot_since = int(((self.match or {}).get("bots") or {}).get(bot.bot_id, {}).get("since_ms", bot_since))
                source = match_rows
            bot.portion_realized = sum(int(r["net_realized_pnl_lamports"] or 0) for r in source if r["bot_id"] == bot.bot_id and int(r["closed_ts_ms"]) >= bot_since)
            bot.training = bool((ledger["bots"].get(bot.bot_id) or {}).get("training"))
            bot.benched = bool((ledger["bots"].get(bot.bot_id) or {}).get("benched"))
            stake = (ledger["bots"].get(bot.bot_id) or {}).get("portion_sol")  # money follows results (trainer/paper_ledger.py tiers)
            bot.portion_sol = float(stake) if isinstance(stake, (int, float)) and stake > 0 else None
            bot.proven = bool((ledger["bots"].get(bot.bot_id) or {}).get("proven"))
        self.wallet_training = bool(self.wallet_epoch.get("training"))

    def pool(self) -> dict[str, int]:
        """The shared paper wallet: epoch start + results since, what open trades hold, what is free to deploy."""
        start = int(float(self.wallet_epoch.get("start_sol", self.settings.paper_pool_sol)) * 1e9)
        equity = start + self.pool_realized
        committed = sum(p.cost_lamports for p in self.positions.values())
        return {"start": start, "equity": equity, "committed": committed, "available": equity - committed,
                "cap": int(max(equity, 0) * self.settings.pool_max_exposure_pct / 100.0), "epoch": int(self.wallet_epoch.get("epoch", 1))}

    def _load_match(self) -> bool:
        """Compete mode: True when the match state changed (the trainer writes data/arena/match.json)."""
        data = read_json(ARENA_MATCH) or {}
        match = data if data.get("active") else None
        before = getattr(self, "match", None)
        self.match = match
        return (before or {}).get("bots") != (match or {}).get("bots") or bool(before) != bool(match)

    def _in_match(self, bot_id: str) -> bool:
        return bool(getattr(self, "match", None)) and bot_id in (self.match or {}).get("bots", {})

    def portion(self, bot: BotAccount) -> dict[str, int]:
        """One bot's portion of the paper wallet: what it may still put at risk before it must stop and train.
        In a compete match a competitor's portion is its match stake instead (refilled by the arena after a bust)."""
        size = int((bot.portion_sol or self.settings.bot_portion_sol) * 1e9)
        if self._in_match(bot.bot_id):
            size = int(float((self.match or {}).get("stake_sol", 0.5)) * 1e9)
        committed = sum(self.positions[p].cost_lamports for p in bot.open_positions if p in self.positions)
        balance = size + bot.portion_realized
        return {"size": size, "balance": balance, "committed": committed, "free": balance - committed}

    def _request_training(self, scope: str, bot: BotAccount | None, reason: str) -> None:
        body = {"action": "train_bot" if bot else "train_all", "bot_id": bot.bot_id if bot else None, "reason": reason, "ts": time.time()}
        publish(self.bus.commands["engine"], MsgKind.ACTION, body)
        self._decide("", bot.bot_id if bot else None, "training", {"scope": scope, "reason": reason}, kind="training")
        logger.warning("TRAINING requested for %s: %s", bot.bot_id if bot else "the whole wallet", reason)

    def _load_landing_samples(self) -> None:
        rows = self._db_rows("SELECT delay_ms FROM landing_delay_samples WHERE landed = 1 ORDER BY ts_ms DESC LIMIT 500")
        self.landing.samples_ms = [float(r["delay_ms"]) for r in rows if r["delay_ms"]]

    # ------------------------------------------------------------------ main loops

    async def run(self) -> None:
        await self.start()
        loops = [self._input_loop(), self._exit_loop(), self._housekeeping_loop(), self._holder_alarm_loop(), self._held_refresh_loop()]
        if self.settings.paper_buy_sim == "mainnet":
            # only signed transactions need a real recent blockhash; LiteSVM fork fills use the fork's own,
            # and keeping one warm in fork mode burned the blockhash credit quota for nothing
            loops.append(self.blockhash.keep_warm(self._active))
        await asyncio.gather(*loops)

    def _active(self) -> bool:
        return bool(self.positions) or time.time() - self.last_signal_ts < 120

    async def _input_loop(self) -> None:
        while True:
            now = time.time()
            for kind, _ts, body in self._signals.poll():
                if kind == MsgKind.SIGNAL:
                    self.last_signal_ts = now
                    self._spawn(self._on_signal(body))
            self._consume_ticks(now)
            self._consume_events(now)
            for kind, _ts, body in self._commands.poll():
                if kind == MsgKind.GENOMES_UPDATED:
                    self._load_bots()
                    self._mark_orphans()
                elif kind == MsgKind.PAUSE:
                    self.paused = True
                elif kind == MsgKind.RESUME:
                    self.paused = False
                elif kind == MsgKind.ACTION and body.get("action") in ("bot_pause", "bot_resume"):
                    self.paused_bots = _read_bot_controls()  # the app wrote the file before sending this
                elif kind == MsgKind.ACTION and body.get("action") == "arena_reload":
                    self._load_pool()  # reloads the match too: stakes and refills
                    logger.info("Arena: %s", f"match {self.match.get('match_id')} with {', '.join(self.match.get('bots', {}))}" if self.match else "no match")
                elif kind == MsgKind.ACTION and body.get("action") == "close_all_then_stop":
                    self._spawn(self._close_all_then_stop())
                elif kind == MsgKind.ACTION and body.get("action") == "arena_buy":
                    self._spawn(self._arena_buy(body))
                elif kind == MsgKind.ACTION and body.get("action") == "arena_sell":
                    self._arena_sell(body)
                elif kind == MsgKind.ACTION and body.get("action") == "portions_reload":
                    self._load_pool()  # the trainer finished a training session and reset portions / the wallet epoch
                    logger.info("Portions reloaded: wallet epoch %s, %s", self.wallet_epoch.get("epoch"),
                                ", ".join(f"{b.bot_id} {'training' if b.training else 'ready'}" for b in self.bots.values() if b.training) or "all bots ready")
            await asyncio.sleep(0.002)

    async def _exit_loop(self) -> None:
        last_status = 0.0
        while True:
            now = time.time()
            for pos in list(self.positions.values()):
                if pos.exiting or now < pos.next_exit_try:
                    continue
                decision = self._exit_decision(pos, now)
                if decision is not None:
                    pos.exiting = True
                    self._spawn(self._exit(pos, decision))
            if self.paper is not None and self.paper.recent_drifts() >= 3 and not self.safe_mode:
                self._enter_safe_mode(f"quote/program drift: {self.paper.last_drift}")
            if now - last_status >= 3.0:
                last_status = now
                self._write_status(now)
                if self._load_match():  # a match started, ended or refilled a stake (arena_reload normally gets here first)
                    self._load_pool()
            self.bus.counters.heartbeat(ROLE)
            await asyncio.sleep(0.25)

    def _enter_safe_mode(self, reason: str) -> None:
        """Stop opening trades (exits keep running) until the cause is fixed and the engine restarts."""
        self.safe_mode, self.safe_reason = True, reason
        logger.critical("SAFE MODE: no new entries. %s", reason)
        publish(self.bus.commands["engine"], MsgKind.ALERT, {"title": "Safe mode: new entries stopped", "reason": reason[:300], "ts": time.time()})

    def _write_status(self, now: float) -> None:
        paper = self.paper
        write_status("engine", {
            "paused": self.paused, "safe_mode": self.safe_mode, "safe_reason": self.safe_reason,
            "paper_buys": "mainnet simulation" if paper is not None and paper.mainnet_buys else "LiteSVM fork",
            "drift_checks": paper.drift_checks if paper else 0, "drift_events": paper.drift_events if paper else 0,
            "last_drift": paper.last_drift if paper else "", "upgrades_seen": self.upgrades_seen,
            "open_positions": len(self.positions), "bots": len(self.bots), "burner": str(self.wallet.pubkey()),
            "rpc_failovers": self.rpc.failovers, "blockhash_age_s": None if self.blockhash.age_s == float("inf") else round(self.blockhash.age_s, 1),
            "stats": dict(self.stats), "landing_samples": len(self.landing.samples_ms), "last_signal_ts": self.last_signal_ts,
            "pool": self.pool(), "wallet_training": self.wallet_training,
            "portions": {b.bot_id: {**self.portion(b), "training": b.training, "benched": b.benched} for b in self.bots.values()},
            "positions": [{"id": p.position_id, "bot": p.bot_id, "mint": p.mint, "cost": p.cost_lamports, "mark": p.mark_lamports,
                           "realized": p.realized_lamports, "high_water": p.high_water_lamports, "tokens": p.tokens_remaining,
                           "tokens_initial": p.tokens_initial, "opened": p.opened_ts, "entry_progress": p.entry_progress, "status": p.status,
                           "migrated": p.migrated, "partial_done": p.partial_done, "mode": p.mode} for p in self.positions.values()],
        })

    async def _close_all_then_stop(self) -> None:
        """The app's Stop button: sell every open paper position, then raise the stop flags. Nobody manages a position while the bot is
        off (2026-11-27: two positions left open overnight sold at -90% the next morning). Live positions are never touched here."""
        if getattr(self, "_stopping", False):
            return
        self._stopping = True
        self.paused = True  # no new entries while selling
        for pos in list(self.positions.values()):
            if not pos.exiting:
                pos.exiting = True
                self._spawn(self._exit(pos, ExitDecision(1.0, "user_stop", emergency=True)))
        deadline = time.time() + 45.0
        while time.time() < deadline and self.positions:
            await asyncio.sleep(0.5)
        left = len(self.positions)
        logger.warning("Stop from the app: open paper positions sold%s; stopping", f" ({left} could not be sold in 45 s)" if left else "")
        (DATA_DIR / "stopped_by_user.flag").touch()
        (DATA_DIR / "stop.flag").touch()

    async def _holders(self, mint: str, mint_key: Pubkey, token_program: Pubkey, *, max_age_s: float) -> HolderRead | None:
        """What the coin's biggest holders have, alone and together, read on-chain (the curve's unsold supply left out). When the server does not
        answer (the free one refuses this request) or today's poll credits are low, the bot's own count of the coin's trades stands in for it.
        None only for a coin nobody counted from birth: the guard then has nothing to judge by."""
        cached = self._holder_cache.get(mint)
        now = time.time()
        if cached is not None and now - cached[0] < max_age_s:
            return cached[1]
        if not getattr(self.settings, "has_helius", True) or now < self._holder_ask_after or not self.rpc.budget.allowed("poll", HOLDER_POLL_FLOOR):
            return self._holders_from_trades(mint)
        try:
            curve_account = str(associated_token_address(bonding_curve_pda(mint_key), mint_key, token_program))
            largest = await asyncio.wait_for(self.rpc.token_largest_accounts(mint_key, subsystem="poll"), timeout=2.0)
        except Exception as exc:
            logger.debug("holder read %s failed: %s", mint[:8], exc)
            self._holder_refusals += 1
            if self._holder_refusals >= HOLDER_REFUSED_AFTER:
                self._holder_refusals, self._holder_ask_after = 0, now + HOLDER_REFUSED_S
                logger.warning("The server does not list holders (%s). For the next %.0f minutes the rug guard counts them from the trades.",
                               type(exc).__name__, HOLDER_REFUSED_S / 60)
            return self._holders_from_trades(mint)
        self._holder_refusals = 0
        state = self._state_now(mint)
        read = read_holders(largest, {curve_account}, PUMP_SUPPLY, state.virtual_token_reserves if state is not None else None)
        self._holder_cache[mint] = (now, read)
        if len(self._holder_cache) > 5000:
            for key in [k for k, (t, _p) in self._holder_cache.items() if now - t > 600]:
                self._holder_cache.pop(key, None)
        return read

    def _holders_from_trades(self, mint: str) -> HolderRead | None:
        """The same reading from the coin's trades since birth. Tokens moved between wallets without a trade stay with the buyer here."""
        crowd = self.crowds.get(mint)
        if not crowd or not crowd.get("born"):
            return None
        state, big = self._state_now(mint), float(crowd.get("big_pct") or 0.0)
        drop = price_drop_pct(big / 100.0 * PUMP_SUPPLY, state.virtual_token_reserves) if state is not None else None
        self.stats["holders_from_trades"] += 1
        return HolderRead(float(crowd.get("top_pct") or 0.0), big, int(crowd.get("big_wallets") or 0), drop)

    async def _holder_alarm_loop(self) -> None:
        """While a paper position's coin is still on the curve, re-read its holders every HOLDER_ALARM_EVERY_S: if one wallet has gathered
        the limit's share of the supply (bundle wallets consolidating into one dump wallet), sell at once."""
        while True:
            await asyncio.sleep(15.0)
            try:
                limit = float(quick.load().get("max_holder_pct", 100) or 100)
                if limit >= 100:
                    continue
                by_mint: dict[str, list[Position]] = defaultdict(list)
                for pos in list(self.positions.values()):
                    if pos.exiting or pos.migrated or pos.strategy in RIDES or self._in_match(pos.bot_id):
                        continue
                    by_mint[pos.mint].append(pos)
                for mint, held in by_mint.items():
                    first = held[0]
                    read = await self._holders(mint, first.mint_key, first.token_program, max_age_s=HOLDER_ALARM_EVERY_S)
                    if read is None or read.top_pct < limit:
                        continue
                    top = read.top_pct
                    for pos in held:
                        if pos.exiting:
                            continue
                        pos.exiting = True
                        self.stats["holder_alarm"] += 1
                        logger.warning("RUG GUARD %s %s: one wallet now holds %.1f%% of the supply, selling", pos.bot_id, mint[:8], top)
                        self._spawn(self._exit(pos, ExitDecision(1.0, f"reflex_holder_{top:.0f}pct", emergency=True)))
            except Exception:
                logger.exception("holder alarm check failed")

    async def _housekeeping_loop(self) -> None:
        while True:
            await asyncio.sleep(600)
            try:
                await self.cache.refresh_static()
                if self.paper is not None:
                    await self.paper.recheck_funding()
                    redeployed = await self.cache.check_program_upgrades()
                    if redeployed:
                        # Self-heal: forks must run the program that is live on mainnet right now.
                        self.paper.fork = CurveForkSimulator(self.cache.elfs)
                        self.paper.drift_events = 0
                        self.paper.drift_times.clear()
                        self.upgrades_seen += 1
                        publish(self.bus.commands["engine"], MsgKind.ALERT,
                                {"title": "pump.fun program redeployed", "reason": f"reloaded {', '.join(str(p)[:6] for p in redeployed)}", "ts": time.time()})
                self._load_landing_samples()
            except Exception as exc:
                logger.warning("Housekeeping failed: %s", exc)
            self._prune(time.time())

    def _prune(self, now: float) -> None:
        """Keep long (multi-week) runs bounded: forget market state of coins we do not hold."""
        held = set(self.by_mint)
        self.curve_states = {m: v for m, v in self.curve_states.items() if m in held or now - v[1] < 1800}
        for store in (self.tracked_sells, self.dex, self.dex_history):
            for mint in [m for m in store if m not in held]:
                del store[mint]
        for mint in [m for m, tests in self.tested_sales.items() if now - tests[-1][0] >= TESTED_SALE_WAIT_S]:
            del self.tested_sales[mint]
        self.crowds = {m: c for m, c in self.crowds.items() if m in held or now - float(c.get("ts") or 0.0) < 1800}
        if len(self.creators) > 50_000:
            self.creators = {m: c for m, c in self.creators.items() if m in held}
        if len(self.cache.token_programs) > 50_000:
            self.cache.token_programs = {k: v for k, v in self.cache.token_programs.items() if str(k) in held}

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error("Engine task failed", exc_info=task.exception())
            self.bus.counters.add(ROLE, "errors", 1)

    # ------------------------------------------------------------------ inputs

    def _consume_ticks(self, now: float) -> None:
        self._tick_last, records, _lost = self.bus.ticks.read_since(self._tick_last, max_records=8192)
        for rec in records:
            tick = read_tick(rec)
            if tick.flags & TICK_HISTORY:
                continue
            mint = str(Pubkey.from_bytes(tick.mint))
            if tick.slot >= self._slot_seen(mint):  # a slower source never overwrites a newer state
                self.curve_states[mint] = (tick.state, now, tick.slot)
            held = mint in self.by_mint and self.by_mint[mint]
            if not held:
                continue
            features = self.features.setdefault(mint, TokenFeatures(creator=self.creators.get(mint, b"")))
            t = tick.ts_ns / 1e9
            if tick.flags & TICK_MIGRATION or tick.state.complete:
                for pid in self.by_mint[mint]:
                    self.positions[pid].migrated = True
            state = self.curve_states[mint][0]  # the newest one known, even when this tick arrived late
            if tick.flags & TICK_STATE_ONLY or tick.token_amount == 0:
                features.on_state(t, state)
                continue
            features.on_trade(t, tick.trader, tick.is_buy, tick.sol_amount, tick.token_amount, state, tracked=bool(tick.flags & TICK_TRACKED_WALLET))
            if tick.flags & TICK_TRACKED_WALLET and not tick.flags & TICK_IS_BUY:
                self.tracked_sells[mint].append((str(Pubkey.from_bytes(tick.trader)), t))
            if not tick.is_buy:
                self._reflex(mint, tick.trader, 100.0 * tick.token_amount / max(1, tick.state.token_total_supply))

    def _reflex(self, mint: str, trader: bytes, pct: float, *, tested: bool = False) -> None:
        """Tick-level anti-rug reflex: decide within microseconds of the processed-slot sell of ``pct`` % of the supply. ``tested``: the
        sale was only tried out so far, and the real one may be seconds away."""
        dev = self.creators.get(mint)
        for pid in list(self.by_mint.get(mint, ())):
            pos = self.positions[pid]
            if pos.exiting:
                continue
            if self._in_match(pos.bot_id):
                continue  # compete mode is self-discovery: no automatic panic sells, the competitor decides
            params = self.bots[pos.bot_id].params if pos.bot_id in self.bots else {}
            reason = panic_reason(params, bool(dev) and trader == dev, pct)
            if reason:
                reason = "reflex_tested_sale" if tested else reason
                pos.exiting = True
                self.stats["reflex"] += 1
                logger.warning("REFLEX %s %s %s", pos.bot_id, mint[:8], reason)
                self._spawn(self._exit(pos, ExitDecision(1.0, reason, emergency=True)))

    def _consume_events(self, now: float) -> None:
        for kind, _ts, body in self._events.poll(1024):
            mint = body.get("mint")
            if not mint:
                continue
            if kind in (MsgKind.NEW_TOKEN, MsgKind.TIER) and body.get("creator"):
                self.creators.setdefault(mint, bytes(Pubkey.from_string(body["creator"])))
                if body.get("token_program") and float(body.get("launch_sol") or 0.0) >= 10.0:  # a launch ride may want it any moment
                    self.cache.note_token_program(Pubkey.from_string(mint), Pubkey.from_string(body["token_program"]))
            elif kind == MsgKind.AUDIT:
                if body.get("token_program"):
                    self.cache.note_token_program(Pubkey.from_string(mint), Pubkey.from_string(body["token_program"]))
                if body.get("creator"):
                    self.creators.setdefault(mint, bytes(Pubkey.from_string(body["creator"])))
            elif kind == MsgKind.MIGRATION:
                for pid in self.by_mint.get(mint, ()):
                    self.positions[pid].migrated = True
            elif kind == MsgKind.DEX_SNAPSHOT and mint in self.by_mint:
                sol_usd = float(body.get("sol_usd") or 0.0)
                if sol_usd > 0:
                    point = {"t": now, "mcap_sol": float(body.get("mcap_usd", 0.0)) / sol_usd, "b5": int(body.get("b5", 0)), "s5": int(body.get("s5", 0))}
                    self.dex[mint] = {**body, "mcap_sol": point["mcap_sol"]}
                    self.dex_history[mint].append(point)
            elif kind == MsgKind.WALLET_TRADE and body.get("side") == "sell":
                self.tracked_sells[mint].append((str(body.get("wallet", "")), float(body.get("ts") or now)))
            elif kind == MsgKind.CROWD:
                if mint not in self.crowds:
                    self._spawn(self._get_ready(mint))
                self.crowds[mint] = body
            elif kind == MsgKind.TESTED_SALE and now - float(body["ts"]) < TESTED_SALE_WAIT_S and quick.load()["act_on_tested_sales"]:
                wallet, pct = bytes(Pubkey.from_string(body["wallet"])), float(body["pct"])
                self.tested_sales[mint].append((float(body["ts"]), wallet, pct))
                self._reflex(mint, wallet, pct, tested=True)

    async def _get_ready(self, mint: str) -> None:
        """A coin is taking off: look up what a buy will need now, not when every tenth of a second counts."""
        with contextlib.suppress(Exception):  # the buy looks it up again if this fails
            await self.cache.token_program(Pubkey.from_string(mint))

    def _estimated_graduation_sale(self, pos: Position, tokens: int, close: bool) -> Fill | None:
        """Paper only: when a graduated coin's pool cannot be simulated (cashback pools) the position must not sit forever and lock
        its bot's share. Book the sale at the replay's calibrated haircut of the last curve price (the real sales right after
        graduation got 95-99%), with the usual network fee, tip and rent refund."""
        state = self._state_now(pos.mint)
        if state is None or state.virtual_token_reserves <= 0:
            return None
        price = state.virtual_sol_reserves / state.virtual_token_reserves  # lamports per base unit at the last curve state
        gross = int(tokens * price * GRADUATED_ESTIMATE_HAIRCUT)
        return Fill(True, False, False, None, "graduation_estimate", "SELL", tokens=tokens, sol_curve=gross, tx_fee=20_000,
                    tip=self.settings.sender_tip_lamports, rent=ata_rent_lamports(pos.token_program) if close else 0)

    def _state_now(self, mint: str) -> CurveState | None:
        entry = self.curve_states.get(mint)
        return entry[0] if entry is not None else None

    def _slot_seen(self, mint: str) -> int:
        entry = self.curve_states.get(mint)
        return entry[2] if entry is not None else 0

    def _seen(self, mint: str) -> SeenState | None:
        entry = self.curve_states.get(mint)
        return SeenState(entry[0], entry[2]) if entry is not None else None

    def _learn(self, mint: str, chain: SeenState) -> None:
        """A curve state read from the chain: newer than the streams' last word, it becomes what the exit rules see."""
        if chain.slot < self._slot_seen(mint):
            return
        now = time.time()
        self.curve_states[mint] = (chain.state, now, chain.slot)
        if mint in self.features:
            self.features[mint].on_state(now, chain.state)
        if chain.state.complete:
            for pid in self.by_mint.get(mint, ()):
                self.positions[pid].migrated = True

    async def _held_refresh_loop(self) -> None:
        """Coins we hold are never left on an old price: when no stream has said anything about one for HELD_STALE_S, read its curve. The free
        public server cuts every connection about once a minute, and whatever happened in between never arrives."""
        while True:
            await asyncio.sleep(HELD_REFRESH_S)
            try:
                await self._refresh_held(time.time())
            except Exception as exc:  # the next round tries again
                logger.debug("held coins could not be refreshed: %s", exc)

    async def _refresh_held(self, now: float) -> int:
        """Read the curves of held coins the streams are silent on (one request for all of them). Returns how many were read."""
        stale = {}
        for pos in self.positions.values():
            entry = self.curve_states.get(pos.mint)
            if not pos.migrated and (entry is None or now - entry[1] >= HELD_STALE_S):
                stale[pos.mint] = bonding_curve_pda(pos.mint_key)
        if not stale or not self.rpc.budget.allowed("poll", 5):
            return 0
        slot, accounts = await asyncio.wait_for(self.rpc.get_multiple_accounts(list(stale.values()), subsystem="poll"), timeout=4.0)
        for (mint, address), account in zip(stale.items(), accounts, strict=True):
            if account is not None:
                self._learn(mint, SeenState(BondingCurveAccount.decode(address, account.data).curve, slot))
        return len(stale)

    # ------------------------------------------------------------------ entries

    async def _on_signal(self, signal: dict[str, Any]) -> None:
        mint = str(signal["mint"])
        bots_in_signal = [str(b[0]) for b in signal.get("bots", [])]
        if self.paused or self.safe_mode or self.paper is None:
            key = "skip_paused" if self.paused else "skip_safe_mode" if self.safe_mode else "skip_starting"
            self.stats[key] += 1
            self._decide(mint, None, key, {"bots": bots_in_signal, "reason": self.safe_reason if self.safe_mode else ""})
            return
        arena = bool(signal.get("arena"))
        if getattr(self, "match", None) and not arena:
            self.stats["skip_match"] += 1
            self._decide(mint, None, "skip_match", {"bots": bots_in_signal})
            return  # compete mode: training bots sit out, competitors trade only what their AI decides
        if signal.get("venue", "PUMPFUN") != "PUMPFUN":
            self.stats["skip_venue"] += 1
            self._decide(mint, None, "skip_venue", {"bots": bots_in_signal, "venue": signal.get("venue")})
            return  # PumpSwap execution is not enabled yet; never book a fill we cannot execute
        today = utc_day()
        paper_requests: list[BuyRequest] = []
        # Bots of one strategy that fire on the same coin at the same moment are near-twins: only one of them (picked at random,
        # so each gets its turn) takes the trade. Two twins in one coin doubled every loss (one dump cost two bots 77% each).
        qs = quick.load()  # the app's quick settings (data/quick_settings.json)
        candidates = twin_order(signal.get("bots", []), self.bots, bool(qs["stars_first"]))
        dev, taken_by = self.creators.get(mint), ""
        tests = [(bool(dev) and wallet == dev, pct) for ts, wallet, pct in self.tested_sales.get(mint, ()) if time.time() - ts < TESTED_SALE_WAIT_S]
        for entry in candidates:  # [bot_id, size %, slippage bps] (+ "ovr:<rule>" when the bot bent one rule; recorded with the signal)
            bot_id, size_pct, slippage = entry[0], entry[1], entry[2]
            bot = self.bots.get(bot_id)
            if bot is None or bot.strategy != signal.get("strategy"):
                continue
            if taken_by and qs["one_bot_per_signal"] and bot.strategy not in RIDES:  # the riders test different ideas: each needs its own full record
                self.stats["skip_twin"] += 1
                self._decide(mint, bot_id, "skip_twin", {"taken_by": taken_by})
                continue
            if bot.day != today:
                bot.day, bot.day_pnl = today, 0
            if any(self.positions[p].mint == mint for p in bot.open_positions if p in self.positions):
                self._decide(mint, bot_id, "skip_holding", {})
                continue
            # Riders and pilots that still have to prove themselves bet a fifth and each needs its own full record, so they neither count nor get counted
            holders = sum(not self._on_trial(b) for b in [*(self.positions[p].bot_id for p in self.by_mint.get(mint, ()) if p in self.positions), *(r.key for r in paper_requests)])
            if holders >= qs["max_bots_per_coin"] and not self._on_trial(bot_id):
                self.stats["skip_coin_crowded"] += 1
                self._decide(mint, bot_id, "skip_coin_crowded", {"bots_in": holders, "max": qs["max_bots_per_coin"]})
                continue
            if bot_id in self.paused_bots:
                self._decide(mint, bot_id, "skip_bot_paused", {})
                continue
            if bot.benched and qs["bench_enabled"] and not arena:
                self.stats["skip_benched"] += 1
                self._decide(mint, bot_id, "skip_benched", {})
                continue
            if ((self.wallet_training and not bot.star_pass(qs)) or bot.training) and not arena:  # a star trades through a wallet retrain
                self.stats["skip_training"] += 1
                self._decide(mint, bot_id, "skip_training", {"scope": "wallet" if self.wallet_training else "bot"})
                continue
            if qs["cooloff_enabled"] and time.time() < bot.cooloff_until and not arena and not bot.star_pass(qs):
                self.stats["skip_cooloff"] += 1
                self._decide(mint, bot_id, "skip_cooloff", {"minutes_left": round((bot.cooloff_until - time.time()) / 60, 1)})
                continue
            if len(bot.open_positions) >= qs["max_open_per_bot"]:
                self.stats["skip_concurrency"] += 1
                self._decide(mint, bot_id, "skip_concurrency", {"open": len(bot.open_positions), "max": qs["max_open_per_bot"]})
                continue
            if qs["daily_loss_limit_enabled"] and bot.day_pnl <= -int(qs["daily_loss_limit_sol"] * 1e9) and not arena and not bot.star_pass(qs):
                self.stats["skip_daily_loss"] += 1
                self._decide(mint, bot_id, "skip_daily_loss", {"day_pnl": bot.day_pnl / 1e9, "limit": qs["daily_loss_limit_sol"]})
                continue
            scary = [pct for by_creator, pct in tests if panic_reason(bot.params, by_creator, pct)]
            if scary and qs["act_on_tested_sales"] and not arena:
                self.stats["skip_tested_sale"] += 1
                self._decide(mint, bot_id, "skip_tested_sale", {"tested_pct": max(scary)})
                continue
            wallet = self.pool()
            share = self.portion(bot)
            min_size = int(self.settings.min_position_sol * 1e9)
            # trade size comes from the epoch's starting balance, so a losing streak never shrinks bets below a real trenching size
            size = int(min(max(wallet["start"] * float(size_pct) / 100.0, min_size), self.settings.max_position_sol * 1e9))
            if arena:  # the competitor chose its size; the match caps every trade
                cap = float((self.match or {}).get("max_trade_sol", 0.1)) * 1e9
                size = int(min(max(float(signal.get("size_sol") or 0.0) * 1e9, min_size), cap))
            elif qs["prove_first"] and not bot.proven:
                size, min_size = (max(MIN_POSITION_LAMPORTS, int(x * UNPROVEN_SHARE)) for x in (size, min_size))
            pending = sum(r.spend_lamports for r in paper_requests)
            if share["free"] < min_size:
                self.stats["skip_portion_spent"] += 1
                self._decide(mint, bot_id, "skip_portion_spent", {"free": round(share["free"] / 1e9, 4), "portion": round(share["size"] / 1e9, 4)})
                if not bot.training and not bot.open_positions and not self._in_match(bot_id):
                    bot.training = True
                    self._request_training("bot", bot, f"used up its {share['size'] / 1e9:.2f} SOL portion")
                continue
            else:
                size = min(size, share["free"])
                if not arena and (wallet["committed"] + pending + size > max(wallet["cap"], min_size) or size > wallet["available"] - pending):
                    self.stats["skip_pool_full"] += 1
                    self._decide(mint, bot_id, "skip_pool_full", {"committed": round(wallet["committed"] / 1e9, 4), "cap": round(wallet["cap"] / 1e9, 4)})
                    continue
            if size < MIN_POSITION_LAMPORTS:
                self.stats["skip_size"] += 1
                self._decide(mint, bot_id, "skip_size", {"size": size / 1e9, "portion_free": share["free"] / 1e9})
                continue
            request = BuyRequest(bot_id, size, int(slippage), fresh_quote=bot.strategy in RIDES)
            paper_requests.append(request)
            taken_by = bot_id
        if not paper_requests:
            return
        mint_key = Pubkey.from_string(mint)
        try:
            token_program = await self.cache.token_program(mint_key)
        except Exception as exc:
            logger.warning("Token program lookup failed for %s: %s", mint[:8], exc)
            return
        limit = float(qs.get("max_holder_pct", 100) or 100)
        group_limit = float(qs.get("max_group_drop_pct", 100) or 100)
        read: HolderRead | None = None
        if (limit < 100 or group_limit < 100) and not arena and signal.get("strategy") not in RIDES:
            read = await self._holders(mint, mint_key, token_program, max_age_s=10.0)
            if read is not None and limit < 100 and read.top_pct >= limit:
                for request in paper_requests:
                    self.stats["skip_whale_holder"] += 1
                    self._decide(mint, request.key, "skip_whale_holder", {"top_holder_pct": round(read.top_pct, 1), "limit": limit})
                logger.warning("RUG GUARD %s: one wallet holds %.1f%% of the supply (limit %.0f%%), no buy", mint[:8], read.top_pct, limit)
                return
            if read is not None and group_limit < 100 and read.group_drop_pct is not None and read.group_drop_pct >= group_limit:
                for request in paper_requests:
                    self.stats["skip_holder_group"] += 1
                    self._decide(mint, request.key, "skip_holder_group", {**read.as_detail(), "limit": group_limit})
                logger.warning("RUG GUARD %s: %d wallets hold %.1f%% of the supply, selling together would drop the price %.0f%% (limit %.0f%%), no buy",
                               mint[:8], read.wallets, read.group_pct, read.group_drop_pct, group_limit)
                return
        signal_ts_ms = int(float(signal.get("ts", time.time())) * 1000)
        results = await self.paper.buy_group(mint_key, token_program, paper_requests, lambda: self._seen(mint))
        for request in paper_requests:
            fill = results.get(request.key)
            if fill is not None:
                self._book_entry(signal, request, fill, mint, mint_key, token_program, signal_ts_ms, read)

    def _book_entry(self, signal: dict[str, Any], request: BuyRequest, fill: Fill, mint: str, mint_key: Pubkey, token_program: Pubkey, signal_ts_ms: int,
                    read: HolderRead | None = None) -> None:
        bot = self.bots[request.key]
        position_id = uuid.uuid4().hex[:16]
        self._publish_fill(position_id, "BUY", fill, reason=str(signal.get("reason", ""))[:80], mint=mint)
        if fill.dropped or (not fill.ok and not fill.reverted):
            self.stats["entry_failed" if not fill.dropped else "entry_dropped"] += 1
            return  # nothing landed: no position, no cost
        cost = -fill.wallet_delta - (fill.rent if fill.ok else 0)
        state = self._state_now(mint)
        progress = float(signal.get("progress", 0.0))
        pos = Position(
            position_id=position_id, bot_id=bot.bot_id, mint=mint, mint_key=mint_key, strategy=bot.strategy, venue="PUMPFUN",
            mode="PAPER_SIMULATE_TX", token_program=token_program, signal_ts_ms=signal_ts_ms, opened_ts=time.time(), entry_progress=progress,
            cost_lamports=cost, rent_lamports=fill.rent if fill.ok else 0, tokens_initial=fill.tokens, tokens_remaining=fill.tokens,
            entry_dev_sold_pct=float(signal.get("dev_sold_pct", 0.0)), trigger_wallets=tuple(signal.get("trigger_wallets", ())),
            ref_low=float(signal.get("ref_low", 0.0)), ref_high=float(signal.get("ref_high", 0.0)),
            entry_fill={"rtt_ms": fill.rtt_ms, "units": fill.units, "err": fill.error, "landing_ms": fill.landing_ms,
                        "landing_tokens": fill.landing_tokens, "protocol_fee": fill.protocol_fee, "creator_fee": fill.creator_fee,
                        "tx_fee": fill.tx_fee, "tip": fill.tip, "sim_mode": fill.mode, "holders": self._who_holds(mint, read, signal.get("detail") or {})},
        )
        if not fill.ok:  # reverted on landing: the transaction fee is the whole (real) cost
            pos.status, pos.exit_reason, pos.tokens_remaining = "REVERTED_ENTRY", fill.error or "reverted", 0
            self._settle(pos, bot)
            self.stats["entry_reverted"] += 1
            return
        pos.high_water_lamports = pos.cost_lamports
        features = self.features.setdefault(mint, TokenFeatures(creator=self.creators.get(mint, b"")))
        if state is not None:
            pos.mark_lamports = self._mark(pos, state)
            if features.state is None:
                features.on_state(time.time(), state)  # exit rules need a real progress value from the first check
        self.positions[position_id] = pos
        self.by_mint[mint].add(position_id)
        bot.open_positions.add(position_id)
        self._command(MsgKind.WATCH, {"mint": mint, "reason": f"pos:{position_id}"})
        self._publish_position(pos)
        self.stats["entries"] += 1
        logger.info("ENTRY %s %s %s spend=%.4f tokens=%d mode=%s", bot.bot_id, bot.strategy, mint[:8], request.spend_lamports / 1e9, fill.tokens, fill.mode)

    def _on_trial(self, bot_id: str) -> bool:
        bot = self.bots.get(bot_id)
        return bot is not None and bot.strategy in RIDES and not bot.proven and bool(quick.load()["prove_first"])

    def _who_holds(self, mint: str, read: HolderRead | None, decided: Mapping[str, Any]) -> dict[str, Any] | None:
        """For the trade's record: its big holders, and how much of its crowd had ever sold when the bot bought. What the pilot said is taken from the
        signal (``decided``): the order needs a second, and by then the pilot may think something else."""
        crowd = self.crowds.get(mint) or {}
        known = {"sellers_pct": crowd.get("sellers_pct"), "traders": crowd.get("traders"), "crew_pct": crowd.get("crew_pct"), "radar_pct": crowd.get("radar_pct"),
                 "radar_top_pct": crowd.get("radar_top_pct")} if crowd.get("born") else {}
        known |= {k: decided[k] for k in ("edge", "promise") if decided.get(k) is not None}
        return {**(read.as_detail() if read is not None else {}), **known} or None

    # ------------------------------------------------------------------ exits

    def _mark(self, pos: Position, state: CurveState) -> int:
        if pos.tokens_remaining <= 0 or state.complete or self.cache.fee_schedule is None:
            return 0
        quote = quote_sell(with_held(state, pos.tokens_remaining), pos.tokens_remaining, self.cache.fees_for(state))
        exit_costs = 5_000 + self.settings.sender_tip_lamports + self.settings.priority_fee_microlamports * 80_000 // 1_000_000
        return max(0, quote.net_sol - exit_costs)

    def _context(self, pos: Position, now: float) -> TokenContext:
        features = self.features.get(pos.mint) or TokenFeatures()
        return TokenContext(
            mint=pos.mint, now=now, snap=features.snapshot(now), audit=None, gate=_NO_GATE,
            migrated=pos.migrated, dex=self.dex.get(pos.mint), dex_history=tuple(self.dex_history.get(pos.mint, ())),
            tracked_sells=tuple(self.tracked_sells.get(pos.mint, ())),
        )

    def _exit_decision(self, pos: Position, now: float) -> ExitDecision | None:
        bot = self.bots.get(pos.bot_id)
        impl = strategy_for(pos.strategy)
        if bot is None:
            return ExitDecision(1.0, "bot_retired") if pos.orphan else None
        if impl is None:
            return None
        if pos.migrated and pos.strategy != "second_leg":
            # Graduated: there is no curve left to read; sell it on PumpSwap. A Final Stretch bot may first ride the buying
            # that follows graduation for ``post_grad_hold_s`` (recorded pools: about x1.4 on average 3 min after graduation,
            # median x1.06, then the price collapses: median x0.35 after 30 min).
            pos.migrated_at = pos.migrated_at or now
            hold = (float(bot.params.get("post_grad_hold_s", 0) or 0)
                    if pos.strategy == "final_stretch" and quick.load()["post_grad_hold_enabled"] else 0.0)
            if hold > 0 and now - pos.migrated_at < hold:
                return None
            held = hold > 0 and pos.migrated_at != RESTORED_MIGRATED_AT  # a restored position never served the hold
            return ExitDecision(1.0, "migrated_hold" if held else "migrated")
        state = self._state_now(pos.mint)
        features = self.features.setdefault(pos.mint, TokenFeatures(creator=self.creators.get(pos.mint, b"")))
        if features.state is None:
            if state is None:
                return None  # no market data yet: never decide on a zero progress reading
            features.on_state(now, state)
        if state is not None and not state.complete:
            pos.mark_lamports = self._mark(pos, state)
            pos.high_water_lamports = max(pos.high_water_lamports, pos.realized_lamports + pos.mark_lamports)
        view = PositionView(
            bot_id=pos.bot_id, mint=pos.mint, strategy=pos.strategy, opened_ts=pos.opened_ts, entry_progress=pos.entry_progress,
            cost_lamports=pos.cost_lamports, tokens_remaining=pos.tokens_remaining, tokens_initial=pos.tokens_initial,
            realized_lamports=pos.realized_lamports, mark_value_lamports=pos.mark_lamports, high_water_lamports=pos.high_water_lamports,
            partial_done=pos.partial_done, migrated=pos.migrated, entry_dev_sold_pct=pos.entry_dev_sold_pct,
            trigger_wallets=pos.trigger_wallets, ref_low=pos.ref_low, ref_high=pos.ref_high,
        )
        if self._in_match(pos.bot_id):
            return None  # compete mode is self-discovery: no stop loss or any other automatic exit; the competitor's AI sells
        return impl.exit(view, self._context(pos, now), bot.params)

    async def _exit(self, pos: Position, decision: ExitDecision) -> None:
        try:
            await self._exit_inner(pos, decision)
        finally:
            pos.exiting = False

    async def _exit_inner(self, pos: Position, decision: ExitDecision) -> None:
        if self.paper is None or pos.position_id not in self.positions:
            return
        bot = self.bots.get(pos.bot_id)
        params = bot.params if bot else {}
        tokens = pos.tokens_remaining if decision.fraction >= 0.999 else int(pos.tokens_remaining * decision.fraction)
        if tokens <= 0:
            return
        close = tokens >= pos.tokens_remaining
        slippage = int(params.get("slippage_bps", 300))
        urgent = decision.emergency or decision.reason in URGENT_EXITS
        if urgent or pos.exit_attempts >= 2:
            slippage = max(slippage, EMERGENCY_SLIPPAGE_BPS * (2 if urgent and pos.exit_attempts else 1))
        backend = self.paper
        pos.exit_signal_ts_ms = pos.exit_signal_ts_ms or int(time.time() * 1000)
        if pos.migrated:  # graduated: the tokens now trade on PumpSwap
            fill = await self.paper.sell_amm(pos.mint_key, pos.token_program, tokens=tokens, slippage_bps=slippage, close_account=close,
                                             emergency=decision.emergency)
            if fill.error in ("pool_pending", "cashback_pool_unsupported"):
                waiting_since = float(pos.entry_fill.setdefault("awaiting_since", time.time()))
                estimate = None
                if time.time() - waiting_since > GRADUATED_ESTIMATE_AFTER_S:
                    estimate = self._estimated_graduation_sale(pos, tokens, close)
                if estimate is None:
                    pos.status = "AWAITING_PUMPSWAP"
                    pos.next_exit_try = time.time() + (15 if fill.error == "pool_pending" else 600)
                    self._publish_position(pos)
                    return
                logger.warning("No paper PumpSwap sale possible for %s %s after %.0f min (%s): booked an estimate at %.0f%% of the last curve price",
                               pos.bot_id, pos.mint[:8], (time.time() - waiting_since) / 60, fill.error, 100 * GRADUATED_ESTIMATE_HAIRCUT)
                fill = estimate
        else:
            fill = await backend.sell(
                pos.mint_key, pos.token_program, tokens=tokens, slippage_bps=slippage, close_account=close,
                emergency=decision.emergency, state_now=lambda: self._seen(pos.mint), held=pos.tokens_remaining,
            )
            if fill.chain is not None:
                self._learn(pos.mint, fill.chain)
        self._publish_fill(pos.position_id, "SELL", fill, reason=decision.reason, mint=pos.mint)
        if fill.ok:
            pos.tokens_remaining -= fill.tokens
            proceeds = fill.wallet_delta - fill.rent  # rent refund is the deposit coming back, not profit
            pos.realized_lamports += proceeds
            for key in ("protocol_fee", "creator_fee", "tx_fee", "tip", "rent"):
                pos.exit_totals[key] += int(getattr(fill, key))
            pos.exit_attempts = 0
            if pos.tokens_remaining <= 0:
                pos.status = _closed_status(decision.reason)
                pos.exit_reason = decision.reason
                self._settle(pos, bot)
            else:
                pos.partial_done += 1
                pos.status = "PARTIAL"
                self._publish_position(pos)
            return
        if fill.reverted:
            pos.realized_lamports -= fill.tx_fee  # a failed transaction still pays its fee
            pos.exit_totals["tx_fee"] += fill.tx_fee
        if fill.error in ("curve_complete", "curve_completed_before_landing"):
            pos.migrated = True  # next attempt sells on PumpSwap
        pos.exit_attempts += 1
        if not (urgent and (fill.reverted or fill.dropped) and pos.exit_attempts <= URGENT_AT_ONCE):  # an urgent sale that did not land goes out again at once
            pos.next_exit_try = time.time() + min(URGENT_WAIT_MAX_S if urgent else 30.0, 0.5 * 2 ** pos.exit_attempts)
        self._publish_position(pos)

    async def _arena_buy(self, body: dict[str, Any]) -> None:
        """A competitor's AI decided to buy (trainer/arena.py): the usual simulated fill, sized by the AI, capped by the match."""
        bot_id, mint = str(body.get("bot_id") or ""), str(body.get("mint") or "")
        bot = self.bots.get(bot_id)
        if bot is None or not mint or not self._in_match(bot_id):
            return
        progress, dev_sold = 0.0, 0.0
        with contextlib.suppress(Exception):
            key = bytes(Pubkey.from_string(mint))
            rec = next((r for r in self.bus.table.iter_live() if bytes(r["mint"]) == key), None)
            if rec is not None:
                progress, dev_sold = float(rec["progress_pct"]), float(rec["dev_sold_pct"])
        if progress <= 0.0:
            state = self._state_now(mint)
            if state is not None:
                progress = progress_pct(state)
        await self._on_signal({"mint": mint, "strategy": bot.strategy, "ts": time.time(), "venue": "PUMPFUN", "arena": True,
                               "bots": [[bot_id, 0.0, int(bot.params.get("slippage_bps", 300))]], "size_sol": float(body.get("size_sol") or 0.0),
                               "progress": progress, "dev_sold_pct": dev_sold, "reason": str(body.get("reason") or "arena")[:160]})

    def _arena_sell(self, body: dict[str, Any]) -> None:
        """A competitor's AI decided to sell (all or part) of a coin it holds."""
        bot_id, mint = str(body.get("bot_id") or ""), str(body.get("mint") or "")
        try:
            fraction = min(max(float(body.get("fraction") or 1.0), 0.1), 1.0)
        except (TypeError, ValueError):
            fraction = 1.0
        for pid in list(self.by_mint.get(mint, ())):
            pos = self.positions.get(pid)
            if pos is not None and pos.bot_id == bot_id and not pos.exiting:
                pos.exiting = True
                self._spawn(self._exit(pos, ExitDecision(fraction, "arena_sell")))

    def _settle(self, pos: Position, bot: BotAccount | None) -> None:
        net = pos.realized_lamports - pos.cost_lamports
        if pos.tokens_remaining > 0:
            net -= pos.rent_lamports  # account never closed: the rent deposit is lost
        pos.entry_fill["net_pnl"] = net
        self.pool_realized += net
        if bot is not None:
            bot.equity_lamports += net
            bot.day_pnl += net
            bot.open_positions.discard(pos.position_id)
            bot.portion_realized += net
            share = self.portion(bot)
            if share["balance"] < int(self.settings.min_position_sol * 1e9) and not bot.training and not self._in_match(bot.bot_id):
                bot.training = True
                self._request_training("bot", bot, f"used up its {share['size'] / 1e9:.2f} SOL portion ({share['balance'] / 1e9:+.3f} SOL left)")
            wallet = self.pool()
            if (wallet["equity"] < wallet["start"] * self.settings.wallet_reset_below_pct / 100.0 and not self.wallet_training
                    and not getattr(self, "match", None)):
                self.wallet_training = True
                self._request_training("wallet", None, f"wallet down to {wallet['equity'] / 1e9:.3f} of {wallet['start'] / 1e9:.2f} SOL")
            if net < 0:
                bot.loss_streak += 1
                qs = quick.load()
                if (qs["cooloff_enabled"] and bot.loss_streak >= qs["cooloff_after_losses"] and not self._in_match(bot.bot_id)
                        and not bot.star_pass(qs) and pos.strategy not in RIDES):  # six of ten rides lose: a losing streak says nothing there
                    minutes = int(qs["cooloff_minutes"])
                    bot.cooloff_until, bot.loss_streak = time.time() + minutes * 60, 0
                    self._decide(pos.mint, bot.bot_id, "cooloff", {"minutes": minutes, "equity": round(bot.equity_lamports / 1e9, 4),
                                                                  "start": round(bot.start_equity / 1e9, 4)}, kind="cooloff")
            else:
                bot.loss_streak = 0
        self.positions.pop(pos.position_id, None)
        self.by_mint.get(pos.mint, set()).discard(pos.position_id)
        if not self.by_mint.get(pos.mint):
            self.by_mint.pop(pos.mint, None)
            self.features.pop(pos.mint, None)
        self._command(MsgKind.UNWATCH, {"mint": pos.mint, "reason": f"pos:{pos.position_id}"})
        self._publish_position(pos, closed=True, net=net)
        logger.info("CLOSE %s %s %s %s pnl=%+.5f SOL", pos.bot_id, pos.mint[:8], pos.status, pos.exit_reason, net / 1e9)

    # ------------------------------------------------------------------ ledger messages

    def _command(self, kind: MsgKind, body: dict[str, Any]) -> None:
        publish(self.bus.commands["engine"], kind, body)

    def _decide(self, mint: str, bot_id: str | None, key: str, detail: dict[str, Any], *, kind: str = "skip") -> None:
        """Record why a signal did not turn into a trade (the Thinking view); entries and exits are in the ledger."""
        publish(self.bus.fills, MsgKind.DECISION, {"mint": mint, "bot_id": bot_id, "kind": kind, "key": key, "ts": time.time(), **detail})

    def _publish_fill(self, position_id: str, side: str, fill: Fill, *, reason: str, mint: str) -> None:
        publish(self.bus.fills, MsgKind.FILL, {
            "fill_id": uuid.uuid4().hex[:16], "position_id": position_id, "mint": mint, "ts_ms": int(time.time() * 1000), "side": side,
            "tokens": fill.tokens, "lamports": fill.wallet_delta, "reason": reason, "sim_mode": fill.mode, "ok": fill.ok,
            "reverted": fill.reverted, "dropped": fill.dropped, "error": (fill.error or "")[:200], "units": fill.units,
            "rtt_ms": round(fill.rtt_ms, 2), "landing_ms": round(fill.landing_ms, 1), "slot": fill.slot, "sig": fill.signature,
            "sim_q": fill.sim_tokens, "land_q": fill.landing_tokens,
        })
        self.bus.counters.add(ROLE, "sims", 1)

    def _publish_position(self, pos: Position, *, closed: bool = False, net: int = 0) -> None:
        e = pos.entry_fill
        x = pos.exit_totals
        publish(self.bus.fills, MsgKind.POSITION, {
            "position_id": pos.position_id, "bot_id": pos.bot_id, "mode": pos.mode, "venue": pos.venue, "strategy": pos.strategy,
            "mint": pos.mint, "token_program": str(pos.token_program), "status": pos.status, "signal_ts_ms": pos.signal_ts_ms,
            "opened_ts_ms": int(pos.opened_ts * 1000), "entry_progress": round(pos.entry_progress, 3), "spend": pos.cost_lamports,
            "tokens_initial": pos.tokens_initial, "tokens_remaining": pos.tokens_remaining, "rent": pos.rent_lamports,
            "rtt_ms": e.get("rtt_ms"), "units": e.get("units"), "err": (e.get("err") or "")[:120], "landing_ms": e.get("landing_ms"),
            "landing_tokens": e.get("landing_tokens"), "e_pf": e.get("protocol_fee", 0), "e_cf": e.get("creator_fee", 0),
            "e_tx": e.get("tx_fee", 0), "e_tip": e.get("tip", 0), "hwm": pos.high_water_lamports, "realized": pos.realized_lamports,
            "x_pf": x.get("protocol_fee", 0), "x_cf": x.get("creator_fee", 0), "x_tx": x.get("tx_fee", 0), "x_tip": x.get("tip", 0),
            "x_rent": x.get("rent", 0), "exit_reason": pos.exit_reason, "exit_signal_ts_ms": pos.exit_signal_ts_ms,
            "closed": closed, "net_pnl": net if closed else None, "closed_ts_ms": int(time.time() * 1000) if closed else None,
            "sim_mode": e.get("sim_mode"), "holders": e.get("holders"),
        })


def _closed_status(reason: str) -> str:
    if reason.startswith("reflex") or reason in ("dev_sold", "whale_dump"):
        return "CLOSED_ANTIRUG"
    if reason in ("stop_loss", "progress_stop", "below_pullback_low"):
        return "CLOSED_SL"
    if reason in ("stagnation", "max_hold", "ride_over", "user_stop", "bot_retired"):
        return "CLOSED_TIME"
    if reason == "smart_money_exit":
        return "CLOSED_MIRROR"
    return "CLOSED_TP"
