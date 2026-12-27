"""Market process: the token universe and every data feed, published onto the bus.

Every trade and launch of pump.fun arrives over the free public server, and the ledger of each normal coin is kept from its first second
until the coin has clearly gone nowhere. That is how the bot
knows who is behind it (streams/crowd.py) and why its features and recordings start at birth.

Tiers decide how much (paid) attention a token gets:

    COLD      every young token, scanned for free via DEX Screener (est. progress from market cap)
    WARM      est. progress >= ~30%: exact curve state via getMultipleAccounts (100 curves / credit)
    HOT       exact progress >= ~55%, or pinned by a position/candidate: Helius accountSubscribe +
              logsSubscribe at processed (per-trade TradeEvents), plus a one-off on-chain audit
    MIGRATED  graduated to PumpSwap: scanned for the second-leg strategy for a few hours
    DEAD      dropped

Outputs: tick records (trades + curve states) and events (new token, tier, audit, scan, migration,
wallet trade). Inputs: WATCH / UNWATCH / TRACK_WALLETS / AUDIT_REQUEST commands from other processes.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from enum import IntEnum
from typing import Any

from solders.pubkey import Pubkey

from background import Jobs
from chain.constants import DEFAULT_PUBKEY, bonding_curve_pda
from chain.pump_state import BondingCurveAccount, TradeTick, pump_codec
from config import DATA_DIR, Settings
from db.schema import open_reader
from filters.token_audit import AUDIT_RPC_POLICY, AuditResult, TokenAuditor
from ipc import quick_settings as quick
from ipc.status_file import write_status
from ipc.bus import Bus, MsgKind, MultiCursor, publish
from ipc.records import tick_record
from ipc.shm_ring import (
    SRC_HELIUS_ACCOUNT,
    SRC_HELIUS_LOGS,
    SRC_POLLER,
    SRC_PUMPPORTAL,
    TICK_DEV_WALLET,
    TICK_HISTORY,
    TICK_IS_BUY,
    TICK_MAYHEM,
    TICK_MIGRATION,
    TICK_NEW_MINT,
    TICK_STATE_ONLY,
    TICK_TRACKED_WALLET,
)
from math_engine.bonding_curve import CurveState, progress_pct
from rpc.helius_client import SolanaRpc
from pilot.memory import Memory
from radar.board import Board
from radar.collect import Collector
from radar.watch import HOME as RADAR_HOME
from radar.watch import Watch
from streams.graduates import GraduateWatch, facts
from streams.traders import TraderBook, known_traders
from streams.crowd import CREW_MEMORY_S, MISSED_MAX_PCT, Crews, Crowd
from streams.curve_poller import CurvePoller
from streams.dexscreener_scan import DexScreenerScanner, DexSnapshot
from streams.feed_lag import SLOW_S, FeedLag
from streams.helius_processed_ws import PUBLIC_WS, HeliusStream, SparedStream
from streams.operators import MEMORY_S as RIDES_MEMORY_S, Operators
from streams.pumpportal_ws import PumpPortalStream

logger = logging.getLogger("trench.universe")

ROLE = "market"
TESTED_SALE_MIN_PCT = 0.5  # % of the supply: the lowest panic limit a bot can have
ANOTHER_SERVER_S = 20.0  # while the feed is behind, call the free address again this often: it may answer with a faster server
BIRTH_TXS = 40  # at most this many transactions of a coin's first moment are fetched (most coins have 1 to 20)


_STANDARD_K_SOL_TOKENS = 30.0 * 1_073_000_000.0  # initial virtual SOL x virtual tokens (whole units)
_VIRTUAL_TOKEN_OFFSET = 279_900_000 * 1_000_000  # virtual - real token reserves (same for every curve type)
MEMORY_FILE, MEMORY_EVERY_S = "memory.npz", 600.0  # what the pilot remembers survives a restart
RADAR_LOOKS = frozenset((8, 15, 30, 60, 120, 240, 480, 960))  # trades after which the crash radar looks at every coin
SLEPT_S = 60.0  # dead coins are looked for every second or so: a longer gap means that the whole PC stood still
RADAR_SCREEN_S = 2.0  # how often its screen in the app gets fresh numbers


class _FreeBudget:
    """The public RPC costs no Helius credits: count nothing."""

    def record_ws_bytes(self, size: int) -> None:  # noqa: D102
        return None


class Tier(IntEnum):
    COLD = 0
    WARM = 1
    HOT = 2  # curve account stream only (~0.6 KB per change)
    FOCUS = 3  # account + full logs (~5 KB per trade): entry window and open positions
    MIGRATED = 4
    DEAD = 5


@dataclass(frozen=True, slots=True)
class UniverseConfig:
    cold_max_age_s: float = 3 * 3600
    warm_promote_est_pct: float = 30.0
    warm_promote_buys_m5: int = 25
    warm_demote_pct: float = 18.0
    warm_demote_after_s: float = 600.0
    hot_promote_pct: float = 55.0
    hot_demote_pct: float = 45.0
    hot_demote_after_s: float = 180.0
    focus_promote_pct: float = 68.0
    focus_demote_pct: float = 60.0
    focus_demote_after_s: float = 120.0
    hot_max_age_s: float = 12 * 3600
    max_focus: int = 3  # free Helius plan: ~3 coins with full per-trade logs
    max_hot: int = 12
    ws_pressure_limit: float = 1.15  # shrink tiers when WS credit use runs >15% ahead of the clock
    max_warm: int = 200
    migrated_track_s: float = 3 * 3600
    dead_after_s: float = 24 * 3600
    dead_retention_s: float = 3600.0  # a dead coin is forgotten after this...
    registry_retention_s: float = 48 * 3600  # ...and only its address is kept this long, so it is not taken for a new one
    scanner_max_targets: int = 3000
    track_mayhem: bool = False
    dex_publish_interval_s: float = 30.0
    # When to stop keeping the ledger of a new coin. The trades arrive anyway, this only saves memory, so it is generous.
    follow_grace_s: float = 120.0  # every coin gets this long
    follow_floor_pct: float = 20.0  # after that, one under this progress is dropped...
    follow_quiet_s: float = 300.0  # ...when nobody has traded it for this long...
    follow_slow_after_s: float = 3600.0  # ...or when it is still there after this long
    follow_asleep_s: float = 1800.0  # wherever it stands, a coin nobody has traded for this long is over
    max_followed: int = 1500
    history_from_pct: float = 25.0  # a young coin's trades stay in this process until it gets here, then go out in one piece
    crowd_from_pct: float = 35.0  # readings about who is behind a coin start here
    crowd_every_s: float = 0.5
    pilot_every_s: float = 0.5  # so often the pilot thinks about a coin that is being traded (about 3 ms each time)
    # The crews burn their wallets within minutes, so a fresh start knows nobody. Watching for 15 minutes is as good as it gets: on the recordings
    # the list then flagged 71% of the crashes, after 45 minutes 74% (a wallet is in use for 4 minutes in the typical case, paper/).
    crews_known_after: int = 12  # mass dumps watched...
    crews_known_within_s: float = 900.0  # ...lately
    crews_known_uptime_s: float = 900.0  # or this long without that many: then there are few around


def estimated_progress_from_mcap_sol(mcap_sol: float) -> float:
    """Progress of a *standard* SOL curve from its market cap (inverts x*y=k with 30 SOL / 1.073B start)."""
    if mcap_sol <= 0:
        return 0.0
    v_sol = math.sqrt(_STANDARD_K_SOL_TOKENS * mcap_sol / 1_000_000_000.0)
    return max(0.0, min(100.0, (v_sol - 30.0) / 85.005359 * 100.0))


@dataclass(slots=True)
class TokenRecord:
    mint: Pubkey
    curve: Pubkey
    created_ts: float
    creator: Pubkey | None = None
    name: str = ""
    symbol: str = ""
    uri: str = ""
    dev_initial_tokens: int = 0
    launch_sol: float = 0.0  # what its creator paid for the first buy, in the launch itself (only known from the chain)
    operator: dict[str, Any] | None = None  # how earlier launches with that amount did (streams/operators.py)
    token_program: str = ""
    is_mayhem: bool = False
    sol_paired: bool = True
    tier: Tier = Tier.COLD
    tier_since: float = 0.0
    below_since: float | None = None
    state: CurveState | None = None
    state_exact: bool = False  # True once the state came from chain (Helius / poller), not PumpPortal floats
    state_slot: int = 0
    state_ts: float = 0.0
    progress: float = 0.0
    est_progress: float = 0.0
    dex: dict[str, Any] | None = None
    dex_ts: float = 0.0
    dex_published_ts: float = 0.0
    sticky: set[str] = field(default_factory=set)
    lead_until: float = 0.0  # a social lead keeps the coin at least HOT (free public logs) until then
    audit_requested: bool = False
    audited: bool = False
    migrated_ts: float | None = None
    radar_highest: float | None = None  # the most the crash radar had said when it graduated
    last_trade_ts: float = 0.0
    following: bool = False  # its ledger is kept since birth
    born_sig: str = ""  # the transaction that launched it, when the chain itself told us
    first_sig: str = ""  # the first one after that we saw: what came before it is fetched later
    birth_asked: bool = False
    birth_known: bool = False  # ...and has been
    crowd: Crowd | None = None  # every wallet that traded it
    radar: Watch | None = None  # the crash radar's view of it, only when every trade since the launch was heard
    asked: float = 0.0  # when the pilot last thought about it...
    edge: float | None = None  # ...and what it said: above zero, buying pays (pilot/)
    wanted: bool = False  # it did say so once: from then on the bots hear every trade of this coin
    crowd_sent: float = 0.0
    crowd_changed: bool = False
    backlog: list[tuple[int, dict[str, Any]]] | None = None  # (arrival, trade) kept back while the coin is still tiny
    pre_audited: bool = False

    def best_progress(self, now: float) -> float:
        """Exact on-chain progress while fresh; otherwise the better of stale state and the DEX estimate."""
        if self.state is not None and self.state_exact and now - self.state_ts < 300:
            return self.progress
        return max(self.progress, self.est_progress)

    def identity(self) -> dict[str, Any]:
        return {
            "mint": str(self.mint),
            "curve": str(self.curve),
            "creator": str(self.creator) if self.creator else "",
            "created_ts": self.created_ts,
            "name": self.name[:40],
            "symbol": self.symbol[:16],
            "dev_buy": self.dev_initial_tokens,
            "launch_sol": round(self.launch_sol, 4),
            "token_program": self.token_program,
            "mayhem": self.is_mayhem,
        }


class MarketService:
    board = Board()  # the crash radar's screen in the app (there is one market process, so one board)
    traders: TraderBook | None = None  # what every trader made in every coin (tools/trader_report.py)

    def __init__(self, settings: Settings, bus: Bus, rpc: SolanaRpc, *, config: UniverseConfig | None = None) -> None:
        self.jobs = Jobs(logger)
        self.settings = settings
        self.bus = bus
        self.rpc = rpc
        self.cfg = config or UniverseConfig()
        self.records: dict[Pubkey, TokenRecord] = {}
        self.forgotten: dict[Pubkey, float] = {}  # dead coins: address -> when it was forgotten
        self.creator_launches: dict[Pubkey, deque[float]] = defaultdict(deque)
        self.tracked_wallets: set[Pubkey] = set()
        self.image_owners: dict[str, set[str]] = defaultdict(set)
        self.handle_owners: dict[str, set[str]] = defaultdict(set)
        self.slot = 0
        # Graduated coins' pools (GRAD_SAMPLE -> grad_samples): the price path the replay needs to value a post-graduation hold coin by coin.
        # Dexscreener lists a new pool a median 3.7 min late, after the hold is over.
        self.graduates = GraduateWatch(rpc, lambda body: self._event(MsgKind.GRAD_SAMPLE, body))
        self.pumpportal = PumpPortalStream(
            settings.pumpportal_ws_url,
            has_api_key=bool(settings.pumpportal_api_key.get_secret_value()),
            daily_sol_cap=settings.pumpportal_daily_sol_cap,
            counters=bus.counters,
            role=ROLE,
            on_new_token=self._on_new_token,
            on_migration=self._on_migration,
            on_trade=self._on_pumpportal_trade,
        )
        self.helius = HeliusStream(settings.ws_url, rpc.budget, name="market", on_curve=self._on_curve_ws, on_trades=self._on_trades, on_slot=self._on_slot,
                                    on_tested=self._on_tested_trades)
        self.poller = CurvePoller(rpc, on_curve=self._on_curve_polled, on_missing=self._on_missing)
        self.scanner = DexScreenerScanner(on_snapshot=self._on_snapshot)
        # Every trade of every coin from the public RPC, free (with a key, Helius keeps the top FOCUS coins as a second, faster
        # source). Trades seen on both feeds are dropped by signature.
        self.public_logs = SparedStream(PUBLIC_WS, _FreeBudget(), name="public-logs", on_curve=self._on_curve_ws, on_trades=self._on_trades,
                                        on_slot=self._on_slot, on_tested=self._on_tested_trades, on_launch=self._on_launch)
        self._seen_sigs: OrderedDict[str, None] = OrderedDict()
        self._followed: set[Pubkey] = set()
        self.crews = Crews()
        self.operators = Operators()
        self.collector = Collector(RADAR_HOME)  # examples for the crash radar
        self.memory = self._remember()  # how everybody did in the coins before, for the pilot
        self._memory_saved = time.time()
        self.traders = TraderBook(DATA_DIR / "traders.sqlite3")
        self.collector.same = self.traders.teams.same
        self.collector.known = lambda: frozenset(bytes(Pubkey.from_string(a)) for a in known_traders(DATA_DIR, Path(settings.db_path)))
        self.lag = FeedLag()
        self._hung_up = 0.0  # when we last looked for a faster server
        self._dump_times: deque[float] = deque(maxlen=200)
        self._watching_since = time.time()
        self._tier_wake = asyncio.Event()  # a coin just took off: do not wait for the next round of tiers
        self.discovered = 0  # coins from before the bot started, found by their trades
        self.auditor = TokenAuditor(rpc)
        self._audit_queue: asyncio.Queue[Pubkey] = asyncio.Queue()
        self._commands = MultiCursor(bus.commands.values())

    # ------------------------------------------------------------------ lifecycle

    def restore_registry(self) -> int:
        """Re-learn recent coins and creator launch history from the ledger after a restart.

        Without this, a restarted market process would only ever see coins launched after the
        restart, silently losing hours of the coins most likely to reach the final stretch.
        """
        if not self.settings.db_path.exists():
            return 0
        now = time.time()
        conn = open_reader(self.settings.db_path)
        try:
            rows = conn.execute(
                "SELECT mint_address, creator_address, creation_ts, symbol, name, metadata_uri, dev_initial_buy_tokens, is_mayhem "
                "FROM token_audit_cache WHERE creation_ts >= ? AND graduated_to_dex = 0",
                (int(now - self.cfg.cold_max_age_s),),
            ).fetchall()
            launches = conn.execute(
                "SELECT creator_address, creation_ts FROM token_audit_cache WHERE creation_ts >= ? AND creator_address IS NOT NULL ORDER BY creation_ts",
                (int(now - 72 * 3600),),
            ).fetchall()
            crews = conn.execute("SELECT wallets, part, ts FROM mass_dumps WHERE ts >= ? ORDER BY ts", (now - CREW_MEMORY_S,)).fetchall() if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'mass_dumps'").fetchone() else []
            rides = conn.execute("SELECT sol, pct, ts FROM launch_rides WHERE ts >= ? ORDER BY ts", (now - RIDES_MEMORY_S,)).fetchall() if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'launch_rides'").fetchone() else []
        finally:
            conn.close()
        logger.info("Remembered %d wallets from earlier mass dumps", self.crews.restore(r[0] for r in crews))
        self._dump_times.extend(float(r[2]) for r in crews if r[1] == 0)
        logger.info("Remembered what %d earlier launches made", self.operators.restore((r[0], r[1], r[2]) for r in rides))
        restored = 0
        for row in rows:
            try:
                mint = Pubkey.from_string(row["mint_address"])
                creator = Pubkey.from_string(row["creator_address"]) if row["creator_address"] else None
            except ValueError:
                continue
            if mint in self.records:
                continue
            mayhem = bool(row["is_mayhem"])
            self.records[mint] = TokenRecord(
                mint=mint, curve=bonding_curve_pda(mint), created_ts=float(row["creation_ts"]), creator=creator,
                name=row["name"] or "", symbol=row["symbol"] or "", uri=row["metadata_uri"] or "",
                dev_initial_tokens=int(row["dev_initial_buy_tokens"] or 0), is_mayhem=mayhem,
                tier=Tier.DEAD if mayhem and not self.cfg.track_mayhem else Tier.COLD, tier_since=now,
            )
            restored += 1
        for row in launches:
            try:
                self.creator_launches[Pubkey.from_string(row["creator_address"])].append(float(row["creation_ts"]))
            except ValueError:
                continue
        logger.info("Restored %d recent coins and %d creators from the ledger", restored, len(self.creator_launches))
        return restored

    async def run(self) -> None:
        self.bus.counters.claim(ROLE)
        self.board = Board(kept=RADAR_HOME / "alarm.json")
        self.restore_registry()
        await self.helius.watch_slots()  # only runs with a key: the free server allows few connections, and the whole market feed needs two
        await self.public_logs.watch_slots()  # keeps the public socket's stall detector fed
        await self.public_logs.watch_launches()
        await self.public_logs.watch_market()
        await asyncio.gather(
            self.public_logs.run(),
            self.pumpportal.run(),
            *([self.helius.run()] if self.settings.has_helius else []),
            self.poller.run(),
            self.scanner.run(),
            self._tier_loop(),
            self._command_loop(),
            self._audit_loop(),
            self._heartbeat_loop(),
            self._radar_loop(),
        )

    async def aclose(self) -> None:
        await self.pumpportal.close()
        await self.helius.close()
        await self.public_logs.close()
        await self.scanner.aclose()
        await self.auditor.aclose()

    # ------------------------------------------------------------------ publishing helpers

    def _event(self, kind: MsgKind, payload: dict[str, Any]) -> None:
        publish(self.bus.events, kind, payload)
        self.bus.counters.add(ROLE, "events", 1)

    def _tick(self, rec: TokenRecord, *, slot: int, state: CurveState, trader: Pubkey | None = None, sol: int = 0, tokens: int = 0, flags: int = 0, source: int = 0,
              ts_ns: int | None = None) -> None:
        if rec.is_mayhem:
            flags |= TICK_MAYHEM
        self.bus.ticks.publish(
            tick_record(ts_ns=ts_ns or time.time_ns(), mint=rec.mint, trader=trader, slot=slot, state=state, sol_amount=sol, token_amount=tokens, flags=flags, source=source)
        )

    # ------------------------------------------------------------------ new coins: from the chain, and from PumpPortal (both free)

    async def _on_launch(self, body: dict[str, Any], ticks: list[TradeTick], slot: int, signature: str) -> None:
        """A launch straight from the chain. PumpPortal announced only 562 of the 1,420 coins created in half an hour (2026-12-23), so the bot
        never heard of most coins, nor of the crews that crashed them."""
        mint, creator = body["mint"], body["user"]
        ticks = [t for t in ticks if t.mint == mint]
        owner = body.get("creator") or creator  # a launch paid by somebody else says nothing about its creator
        paid = sum(t.sol_amount for t in ticks if t.is_buy and t.is_sol_paired and t.user == owner) / 1e9
        rec, now = self.records.get(mint), time.time()
        if rec is None:
            mayhem, sol_paired = bool(body.get("is_mayhem_mode")), body.get("quote_mint", DEFAULT_PUBKEY) == DEFAULT_PUBKEY
            rec = TokenRecord(mint=mint, curve=body["bonding_curve"], created_ts=now, creator=creator, name=str(body.get("name", "")), symbol=str(body.get("symbol", "")),
                              uri=str(body.get("uri", "")), dev_initial_tokens=sum(t.token_amount for t in ticks if t.is_buy and t.user == creator),
                              launch_sol=paid, operator=self.operators.record(paid, now), token_program=str(body.get("token_program") or ""), is_mayhem=mayhem, sol_paired=sol_paired, tier_since=now, born_sig=signature)
            supply, tokens = int(body["token_total_supply"]), int(body["virtual_token_reserves"])
            state = ticks[-1].after if ticks else CurveState(tokens, int(body["virtual_sol_reserves"]), int(body["real_token_reserves"]), 0, supply, False, mayhem)
            await self._register(rec, state, signature, slot=slot, source=SRC_HELIUS_LOGS, announced=0)
        elif rec.born_sig or not rec.following or rec.birth_known or rec.crowd is None:
            return  # the other connection was faster, or nobody follows it
        else:  # PumpPortal was faster: its word about the creator's buy makes way for the trade itself
            rec.born_sig, rec.launch_sol, rec.token_program = signature, paid, str(body.get("token_program") or "")
            rec.operator = self.operators.record(paid, now)
            rec.crowd.complete_birth()
            if paid > 0:
                self._event(MsgKind.NEW_TOKEN, {**rec.identity(), "uri": rec.uri[:200], "sig": signature[:90], "operator": rec.operator})
        if rec.following:
            rec.crowd.born_slot = slot
            self.memory.launched(bytes(mint), bytes(owner), now)
            if rec.radar is not None:
                rec.radar.creator = bytes(owner)  # the radar learned with the creator named in the coin, not with whoever paid for the launch
            if ticks:
                after = ticks[-1].after
                if not after.complete:
                    self.operators.launched(mint, paid, slot, after.virtual_sol_reserves / max(1, after.virtual_token_reserves), now)
                await self._on_trades(ticks, slot, signature, "")

    async def _register(self, rec: TokenRecord, state: CurveState | None, signature: str, *, slot: int, source: int, announced: int) -> None:
        """A coin nobody here knew: keep it, tell everybody, and follow it if it is a normal one. ``announced``: tokens its creator is said to have."""
        if state is not None:
            rec.state, rec.state_ts, rec.progress = state, rec.created_ts, (0.0 if rec.is_mayhem else progress_pct(state))
            self._tick(rec, slot=slot, state=state, trader=rec.creator, flags=TICK_NEW_MINT | TICK_STATE_ONLY, source=source)
        if rec.is_mayhem and not self.cfg.track_mayhem:
            rec.tier = Tier.DEAD
        self.records[rec.mint] = rec
        if rec.creator is not None:
            launches = self.creator_launches[rec.creator]
            launches.append(rec.created_ts)
            while launches and rec.created_ts - launches[0] > 72 * 3600:
                launches.popleft()
        self._event(MsgKind.NEW_TOKEN, {**rec.identity(), "uri": rec.uri[:200], "sig": signature[:90], "operator": rec.operator,
                                        "creator_launches_72h": len(self.creator_launches[rec.creator]) if rec.creator else 0})
        if rec.tier != Tier.DEAD and rec.sol_paired:
            await self._follow(rec, announced)

    async def _on_new_token(self, msg: dict[str, Any]) -> None:
        mint = Pubkey.from_string(msg["mint"])
        if mint in self.records:
            return
        curve = Pubkey.from_string(msg["bondingCurveKey"]) if msg.get("bondingCurveKey") else bonding_curve_pda(mint)
        creator = Pubkey.from_string(msg["traderPublicKey"]) if msg.get("traderPublicKey") else None
        now = time.time()
        rec = TokenRecord(
            mint=mint,
            curve=curve,
            created_ts=now,
            creator=creator,
            name=str(msg.get("name", "")),
            symbol=str(msg.get("symbol", "")),
            uri=str(msg.get("uri", "")),
            dev_initial_tokens=int(round(float(msg.get("initialBuy") or 0) * 1_000_000)),
            is_mayhem=bool(msg.get("is_mayhem_mode", False)),
            tier_since=now,
        )
        v_sol = int(round(float(msg.get("vSolInBondingCurve") or 0) * 1_000_000_000))
        v_tok = int(round(float(msg.get("vTokensInBondingCurve") or 0) * 1_000_000))
        state = None
        if v_sol > 0 and v_tok > _VIRTUAL_TOKEN_OFFSET:
            state = CurveState(v_tok, v_sol, v_tok - _VIRTUAL_TOKEN_OFFSET, 0 if rec.is_mayhem else max(0, v_sol - 30_000_000_000), 1_000_000_000_000_000, False, rec.is_mayhem)
        await self._register(rec, state, str(msg.get("signature", "")), slot=self.slot, source=SRC_PUMPPORTAL, announced=rec.dev_initial_tokens)

    # ------------------------------------------------------------------ following coins from birth (free)

    async def _follow(self, rec: TokenRecord, announced: int) -> None:
        """Keep a coin's ledger from its first second. Its trades wait here until it has come some way (``history_from_pct``), then all of them
        go out at once: the bots' features and the replay know the coin since birth, and dead coins cost nothing."""
        rec.following, rec.backlog = True, []
        rec.crowd = Crowd(from_birth=True)
        rec.crowd.created(bytes(rec.creator) if rec.creator is not None else b"", announced)
        rec.radar = Watch(rec.crowd.creator)
        self.memory.launched(bytes(rec.mint), rec.crowd.creator, time.time())
        self._followed.add(rec.mint)

    async def _unfollow(self, rec: TokenRecord, awake: bool = True) -> None:
        if rec.crowd is not None and rec.crowd.block_sellers and (dump := rec.crowd.close_block()):
            self._mass_dump(rec, dump, rec.crowd.block)  # the last thing that was heard of it
        # While the big feed rests or the PC sleeps, a crash would look like silence
        heard = awake and (self.public_logs.hears_market or rec.mint in self.public_logs.coins)
        self.board.gone(rec, heard)
        if rec.born_sig and heard:
            self._last_look(rec)
            self.collector.over(rec.radar)
            if self.traders is not None:
                self.traders.over(rec.radar)
        self.memory.over(bytes(rec.mint))
        rec.following, rec.backlog, rec.crowd, rec.radar = False, None, None, None
        self._followed.discard(rec.mint)
        if rec.tier not in (Tier.HOT, Tier.FOCUS):
            await self.public_logs.unwatch_coin(rec.mint)

    def _gone_nowhere(self, rec: TokenRecord, now: float) -> bool:
        cfg, age = self.cfg, now - rec.created_ts
        if rec.tier in (Tier.HOT, Tier.FOCUS) or rec.sticky or rec.lead_until > now:
            return False
        if rec.tier in (Tier.MIGRATED, Tier.DEAD) or not rec.sol_paired:
            return True
        silent = now - max(rec.last_trade_ts, rec.created_ts)
        stuck = rec.progress < cfg.follow_floor_pct and (silent > cfg.follow_quiet_s or age > cfg.follow_slow_after_s)
        return silent > cfg.follow_asleep_s or (age > cfg.follow_grace_s and stuck)

    _looked_at = 0.0  # when dead coins were last dropped

    async def _drop_dead_coins(self, now: float) -> None:
        awake, self._looked_at = now - self._looked_at < SLEPT_S or not self._looked_at, now
        followed = [self.records[m] for m in self._followed if m in self.records]
        done = [r for r in followed if self._gone_nowhere(r, now)]
        extra = len(followed) - len(done) - self.cfg.max_followed
        if extra > 0:  # a flood of launches: the oldest coins that got least far go first
            rest = [r for r in followed if r not in done and r.tier not in (Tier.HOT, Tier.FOCUS) and not r.sticky and now - r.created_ts > 10.0]
            done += sorted(rest, key=lambda r: (r.progress, r.created_ts))[:extra]
        for rec in done:
            await self._unfollow(rec, awake)
        if now - self._memory_saved > MEMORY_EVERY_S:
            self._memory_saved = now
            self.memory.tidy()
            self.jobs.start(asyncio.to_thread(self.memory.save, RADAR_HOME / MEMORY_FILE))

    def _hand_over(self, rec: TokenRecord, trade: dict[str, Any]) -> None:
        """One live trade goes to the bots, or waits while its coin is still tiny."""
        if rec.backlog is not None:
            if rec.progress < self.cfg.history_from_pct and rec.tier < Tier.HOT and not rec.sticky and not rec.wanted:
                rec.backlog.append((time.time_ns(), trade))
                return
            waiting, rec.backlog = rec.backlog, None
            for ts_ns, old in waiting:
                self._tick(rec, ts_ns=ts_ns, **old)
        self._tick(rec, **trade)

    async def _complete_birth(self, rec: TokenRecord) -> None:
        """Fetch the trades of the coin's first block, which were over before we could listen: who the insiders are, and the start of the recording.
        If the server does not answer, the ledger stays as it is: right about everybody who came later."""
        if not rec.first_sig or not self.rpc.budget.allowed("history", 5):
            return
        try:
            page = await self.rpc.signatures_for_address(rec.curve, limit=1000, before=rec.first_sig, subsystem="history", policy=AUDIT_RPC_POLICY)
            wanted = [e["signature"] for e in reversed(page) if not e.get("err") and e["signature"] != rec.born_sig][:BIRTH_TXS]
            gate = asyncio.Semaphore(4)

            async def fetch(signature: str) -> tuple[int, list[TradeTick]]:
                async with gate:
                    tx = await self.rpc.get_transaction(signature, subsystem="history", policy=AUDIT_RPC_POLICY) or {}
                events = pump_codec().decode_log_events((tx.get("meta") or {}).get("logMessages") or [])
                ticks = [TradeTick.from_event(body) for name, body in events if name == "TradeEvent"]
                return int(tx.get("slot") or 0), [t for t in ticks if t.mint == rec.mint]

            found = await asyncio.wait_for(asyncio.gather(*(fetch(s) for s in wanted)), timeout=20.0)
        except Exception as exc:
            logger.debug("first trades of %s not fetched: %s", str(rec.mint)[:8], exc)
            return
        early = [(slot, t) for slot, ticks in found for t in ticks]
        rec.birth_known = True
        if rec.crowd is None or not early:
            return
        rec.crowd.complete_birth(((bytes(t.user), t.is_buy, t.token_amount) for _slot, t in early), self.crews)
        rec.radar = None  # the launch came too late for the crash radar, which needs the trades in order
        rec.crowd_changed = True
        for slot, t in early:
            self._tick(rec, slot=slot, state=t.after, trader=t.user, sol=t.sol_amount, tokens=t.token_amount, source=SRC_HELIUS_LOGS,
                       flags=TICK_HISTORY | (TICK_IS_BUY if t.is_buy else 0), ts_ns=t.timestamp * 1_000_000_000)

    @staticmethod
    def _remember() -> Memory:
        try:
            return Memory.load(RADAR_HOME / MEMORY_FILE)
        except Exception as exc:  # a file cut off by a power failure raises almost anything
            logger.warning("the pilot's memory could not be read, it starts again: %s", exc)
            return Memory()

    def _crews_known(self, now: float) -> bool:
        """Has the bot watched enough crashes lately to say that a coin is free of known crews?"""
        cfg = self.cfg
        recent = sum(1 for t in self._dump_times if now - t < cfg.crews_known_within_s)
        return recent >= cfg.crews_known_after or now - self._watching_since >= cfg.crews_known_uptime_s

    def _mass_dump(self, rec: TokenRecord, wallets: frozenset[bytes], block: int) -> None:
        """One person just crashed a coin with these wallets. Remember them: the next coin they buy is known within seconds."""
        self.crews.dumped(wallets)
        if rec.born_sig:
            self._last_look(rec)
            self.collector.over(rec.radar, block)
        self.board.crashed(rec, wallets, block)
        self.memory.crashed(bytes(rec.mint))
        self._dump_times.append(time.time())
        parts = self.crews.pack(wallets)
        for n, part in enumerate(parts):
            self._event(MsgKind.MASS_DUMP, {"mint": str(rec.mint), "part": n, "ts": round(time.time(), 3), "slot": block,
                                            "progress": round(rec.progress, 2), "wallets": part})
        logger.info("MASS DUMP %s: %d wallets sold in one block; %d such wallets known now", str(rec.mint)[:8], len(wallets), len(self.crews))

    def _ride_over(self, mint: Pubkey, sol: float, pct: float) -> None:
        self._event(MsgKind.LAUNCH_RIDE, {"mint": str(mint), "ts": round(time.time(), 1), "sol": round(sol, 2), "pct": pct})

    @staticmethod
    def _last_look(rec: TokenRecord) -> None:
        """Were all trades heard, up to now? A coin with a hole is no example to learn from."""
        if rec.radar is not None and rec.crowd is not None:
            rec.radar.whole = rec.crowd.missed_pct() <= MISSED_MAX_PCT

    @staticmethod
    def _show_radar(radar: Watch, crowd: Crowd, tick: TradeTick, slot: int) -> None:
        """One more trade for the crash radar. It says something about small coins only now and then: most of them are dead in a minute."""
        radar.creator = radar.creator or crowd.creator
        radar.last_slot = radar.last_slot or crowd.born_slot
        radar.trade(bytes(tick.user), tick.is_buy, tick.sol_amount / 1e9, tick.token_amount, slot, progress_pct(tick.after), tick.app)
        if len(radar.rows) in RADAR_LOOKS:
            radar.whole = crowd.missed_pct() <= MISSED_MAX_PCT
            radar.chance()

    def _ask_pilot(self, rec: TokenRecord, now: float) -> None:
        """Would buying this coin right now pay? It is asked about every coin on pump.fun from its 8th trade on, long before the other bots look."""
        if rec.radar is None or rec.crowd is None or not rec.born_sig or not rec.following or rec.migrated_ts is not None or now - rec.asked < self.cfg.pilot_every_s:
            return
        rec.asked, rec.radar.whole = now, rec.crowd.missed_pct() <= MISSED_MAX_PCT
        try:
            rec.edge = rec.radar.worth(self.memory.about(bytes(rec.mint), now))
        except Exception:  # an opinion must never cost a trade
            logger.exception("the pilot stumbled over %s", rec.mint)
            rec.edge = None
        rec.wanted |= rec.edge is not None and rec.edge > 0

    def _send_crowd(self, rec: TokenRecord, now: float) -> None:
        if rec.crowd is None or not rec.crowd_changed:
            return
        buy = rec.edge is not None and rec.edge > 0 and rec.asked == now  # that can't wait
        if not buy and (rec.progress < self.cfg.crowd_from_pct or now - rec.crowd_sent < self.cfg.crowd_every_s):
            return
        rec.crowd_sent, rec.crowd_changed = now, False
        read = rec.crowd.read()
        if rec.edge is not None:
            read["edge"], read["edge_ts"], read["promise"] = round(rec.edge, 3), round(rec.asked, 3), round(rec.radar.promise or 0.0, 3) if rec.radar is not None else None
        # (without the launch itself on record the creator's own purchase may be missing, and nothing says more about a coin)
        if rec.radar is not None and rec.born_sig and read["born"] and (chance := rec.radar.chance()) is not None:
            read["radar_pct"], read["radar_top_pct"] = round(100.0 * chance, 1), round(100.0 * rec.radar.highest, 1)
        self._event(MsgKind.CROWD, {"mint": str(rec.mint), **read, "crews_known": self._crews_known(now), "ts": round(now, 3)})
        if rec.crowd.from_birth and not rec.pre_audited and not rec.audited:
            # The on-chain audit takes seconds (it even waits for the coin's picture page), and a good coin needs half a minute from birth to
            # 50%. What it looks up about holders is already in the ledger, so the bots get that at once; the audit replaces it when it arrives.
            rec.pre_audited = True
            self._event(MsgKind.AUDIT, {
                "mint": str(rec.mint), "ts": round(now, 3), "preliminary": True, "creator": str(rec.creator) if rec.creator else "",
                "authorities_revoked": True, "critical_extensions": [], "suspicious_extensions": [],  # the pump program launches every coin this way
                "top10_pct": read["top10_pct"], "dev_pct": read["creator_pct"], "bundler_pct": read["early_pct"], "image_reuse": 0, "handle_reuse": 0,
                "creator_launches_72h": len(self.creator_launches.get(rec.creator, ())) if rec.creator else 0, "dev_buy": rec.dev_initial_tokens})

    async def _on_migration(self, msg: dict[str, Any]) -> None:
        mint_str = msg.get("mint")
        if not mint_str:
            return
        mint = Pubkey.from_string(mint_str)
        rec = self.records.get(mint)
        if rec is None:
            rec = TokenRecord(mint=mint, curve=bonding_curve_pda(mint), created_ts=time.time() - 3600, tier_since=time.time())
            self.records[mint] = rec
        await self._set_tier(rec, Tier.MIGRATED)
        rec.migrated_ts = time.time()
        self._event(MsgKind.MIGRATION, {"mint": mint_str, "sig": str(msg.get("signature", ""))[:90], "pool": str(msg.get("pool", ""))[:60]})
        self._start_grad_sampler(mint, rec.migrated_ts)
        if rec.state is not None:
            self._tick(rec, slot=self.slot, state=rec.state, flags=TICK_MIGRATION | TICK_STATE_ONLY, source=SRC_PUMPPORTAL)

    async def _on_pumpportal_trade(self, msg: dict[str, Any]) -> None:
        """Paid stream: tracked-wallet activity (+ backup ticks for pinned tokens)."""
        trader = msg.get("traderPublicKey")
        mint_str = msg.get("mint")
        if not trader or not mint_str:
            return
        trader_key = Pubkey.from_string(trader)
        if trader_key in self.tracked_wallets:
            self._event(
                MsgKind.WALLET_TRADE,
                {
                    "wallet": trader,
                    "mint": mint_str,
                    "side": msg.get("txType"),
                    "sol": float(msg.get("solAmount") or 0),
                    "tokens": float(msg.get("tokenAmount") or 0),
                    "mcap_sol": float(msg.get("marketCapSol") or 0),
                    "pool": str(msg.get("pool", "")),
                    "sig": str(msg.get("signature", ""))[:90],
                    "ts": time.time(),
                },
            )

    # ------------------------------------------------------------------ Helius / poller (exact state)

    async def _on_slot(self, slot: int) -> None:
        self.slot = max(self.slot, slot)

    async def _on_curve_ws(self, mint: Pubkey, slot: int, decoded: BondingCurveAccount, _raw: bytes, _lamports: int) -> None:
        await self._update_curve(mint, slot, decoded, SRC_HELIUS_ACCOUNT)

    async def _on_curve_polled(self, mint: Pubkey, slot: int, decoded: BondingCurveAccount, _raw: bytes, _lamports: int) -> None:
        await self._update_curve(mint, slot, decoded, SRC_POLLER)

    async def _update_curve(self, mint: Pubkey, slot: int, decoded: BondingCurveAccount, source: int) -> None:
        rec = self.records.get(mint)
        if rec is None or slot < rec.state_slot:
            return
        rec.sol_paired = decoded.is_sol_paired
        rec.is_mayhem = rec.is_mayhem or decoded.curve.is_mayhem_mode
        rec.creator = rec.creator or decoded.creator
        rec.state, rec.state_slot, rec.state_ts, rec.state_exact = decoded.curve, slot, time.time(), True
        rec.progress = progress_pct(decoded.curve)
        self.slot = max(self.slot, slot)
        self._tick(rec, slot=slot, state=decoded.curve, flags=TICK_STATE_ONLY, source=source)
        if decoded.curve.complete:
            await self._graduated(rec)

    async def _graduated(self, rec: TokenRecord) -> None:
        """Its curve is complete, says the chain. PumpPortal usually says so too, but not always, and a coin found already complete (a social lead for
        one that graduated earlier) must be recorded as graduated as well, or its lead is labelled "unknown"."""
        if rec.tier in (Tier.MIGRATED, Tier.DEAD):
            return
        rec.migrated_ts = time.time()
        await self._set_tier(rec, Tier.MIGRATED)
        self._event(MsgKind.MIGRATION, {"mint": str(rec.mint), "discovered": True})
        if rec.last_trade_ts and rec.migrated_ts - rec.last_trade_ts < 90.0:
            self._start_grad_sampler(rec.mint, rec.migrated_ts)

    def _discover(self, tick: TradeTick) -> TokenRecord | None:
        """A trade of a coin we never saw being launched: it is from before the bot started, so older than the bot's own run (an hour is added for
        good measure). Worth knowing once it is far enough for the bots."""
        if tick.after.is_mayhem_mode or tick.after.complete or tick.mint in self.forgotten or progress_pct(tick.after) < self.cfg.hot_promote_pct:
            return None
        rec = TokenRecord(mint=tick.mint, curve=bonding_curve_pda(tick.mint), created_ts=self._watching_since - 3600.0, creator=tick.creator, tier_since=time.time())
        self.records[tick.mint] = rec
        self.discovered += 1
        logger.info("Discovered %s already at %.1f%% of its curve", tick.mint, progress_pct(tick.after))
        return rec

    async def _on_missing(self, mint: Pubkey) -> None:
        rec = self.records.get(mint)
        if rec is not None and not rec.sticky:
            await self._set_tier(rec, Tier.DEAD)

    async def _on_trades(self, ticks: list[TradeTick], slot: int, signature: str, _key: str) -> None:
        if signature:
            if signature in self._seen_sigs:
                return  # already counted from the other feed
            self._seen_sigs[signature] = None
            while len(self._seen_sigs) > 50_000:
                self._seen_sigs.popitem(last=False)
        if ticks:
            self.lag.heard(ticks[0].timestamp, time.time())
            if self.traders is not None:
                self.traders.heard(self.slot, slot)
        for tick in ticks:
            if not tick.is_sol_paired:
                continue
            rec = self.records.get(tick.mint) or self._discover(tick)
            if rec is None or (rec.tier == Tier.DEAD and not rec.sticky):
                continue
            flags = TICK_IS_BUY if tick.is_buy else 0
            if rec.creator is not None and tick.user == rec.creator:
                flags |= TICK_DEV_WALLET
            if tick.user in self.tracked_wallets:
                flags |= TICK_TRACKED_WALLET
            if slot >= rec.state_slot:
                rec.state, rec.state_slot, rec.state_ts, rec.state_exact = tick.after, slot, time.time(), True
                rec.progress = progress_pct(tick.after)
            rec.last_trade_ts = time.time()
            self.slot = max(self.slot, slot)
            if tick.mint in self.operators.open and signature != rec.born_sig:
                made = self.operators.traded(tick.mint, slot, tick.after.virtual_sol_reserves / max(1, tick.after.virtual_token_reserves), rec.last_trade_ts,
                                             complete=tick.after.complete)
                if made is not None:
                    self._ride_over(tick.mint, rec.launch_sol, made)
            if rec.crowd is not None:
                launch = signature == rec.born_sig != ""
                rec.first_sig = rec.first_sig or ("" if launch else signature)
                block = rec.crowd.block
                dump = rec.crowd.on_trade(bytes(tick.user), tick.is_buy, tick.token_amount, tick.after.real_token_reserves, slot=slot,
                                          price=tick.after.virtual_sol_reserves / max(1, tick.after.virtual_token_reserves), crews=self.crews, launch=launch)
                rec.crowd_changed = True
                self.memory.traded(bytes(tick.mint), bytes(tick.user), tick.is_buy, tick.sol_amount / 1e9, tick.token_amount, tick.after.virtual_sol_reserves / max(1, tick.after.virtual_token_reserves), rec.progress,
                                   rec.last_trade_ts)
                if rec.radar is not None:
                    self._show_radar(rec.radar, rec.crowd, tick, slot)
                if dump:
                    self._mass_dump(rec, dump, block)
                self._ask_pilot(rec, rec.last_trade_ts)
            matters = rec.following or rec.tier in (Tier.HOT, Tier.FOCUS) or rec.sticky
            if matters:  # everybody's trades arrive here; the bots only hear about coins that may matter to them
                self._hand_over(rec, {"slot": slot, "state": tick.after, "trader": tick.user, "sol": tick.sol_amount, "tokens": tick.token_amount,
                                      "flags": flags, "source": SRC_HELIUS_LOGS})
            if tick.after.complete:
                await self._graduated(rec)
                continue
            if not matters:
                if rec.progress >= self.cfg.hot_promote_pct:
                    self._tier_wake.set()
                continue
            if rec.following and rec.backlog is None and rec.mint not in self.public_logs.coins:
                await self.public_logs.watch_coin(rec.mint, rec.curve)  # it is going somewhere: from now on without holes
            if rec.following and rec.backlog is None and rec.first_sig and not (rec.born_sig or rec.birth_asked):
                rec.birth_asked = True  # we never heard the launch itself, so the start is missing
                self.jobs.start(self._complete_birth(rec))
            self._send_crowd(rec, rec.last_trade_ts)
            self.board.look(rec, slot)
            if rec.tier < Tier.HOT and rec.progress >= self.cfg.hot_promote_pct:
                self._tier_wake.set()

    async def _on_tested_trades(self, ticks: list[TradeTick], slot: int, _signature: str, _key: str) -> None:
        """One transaction somebody tried out but did not send. Some wallet apps and bots do that right before the real thing, so a big sale in
        one warns of a dump. Most of them buy and sell in one go (to see if a coin can be sold at all): only what is left over counts."""
        net: defaultdict[tuple[Pubkey, Pubkey], int] = defaultdict(int)
        for tick in ticks:
            if tick.is_sol_paired:
                net[tick.mint, tick.user] += -tick.token_amount if tick.is_buy else tick.token_amount
        for (mint, user), tokens in net.items():
            pct, rec = 100.0 * tokens / ticks[0].after.token_total_supply, self.records.get(mint)
            if rec is not None and pct >= TESTED_SALE_MIN_PCT:
                self._event(MsgKind.TESTED_SALE, {"mint": str(mint), "wallet": str(user), "pct": round(pct, 2), "progress": round(rec.progress, 2),
                                                  "slot": slot, "ts": round(time.time(), 3)})

    # ------------------------------------------------------------------ graduation sampler (on-chain)

    def _start_grad_sampler(self, mint: Pubkey, t0: float | None) -> None:
        rec = self.records.get(mint)
        if t0 is not None and self.graduates.add(mint, float(t0), *((rec.symbol, rec.name, rec.radar_highest) if rec is not None else ())):
            self.jobs.start(self.graduates.run())

    # ------------------------------------------------------------------ DEX Screener (free scan)

    async def _on_snapshot(self, snap: DexSnapshot) -> None:
        mint = Pubkey.from_string(snap.mint)
        rec = self.records.get(mint)
        if rec is None:
            return
        now = time.time()
        if not rec.symbol and snap.symbol:  # coins found by their trades arrive without a name
            rec.symbol, rec.name = snap.symbol, snap.name
            self._event(MsgKind.NEW_TOKEN, {**rec.identity(), "uri": rec.uri, "named_late": True})
        rec.dex, rec.dex_ts = snap.as_message(), now
        sol_usd = self.scanner.sol_usd
        if sol_usd and snap.dex_id == "pumpfun" and not rec.is_mayhem:
            rec.est_progress = estimated_progress_from_mcap_sol(snap.market_cap_usd / sol_usd)
        if rec.tier in (Tier.WARM, Tier.HOT, Tier.FOCUS, Tier.MIGRATED) and now - rec.dex_published_ts >= self.cfg.dex_publish_interval_s:
            rec.dex_published_ts = now
            self._event(MsgKind.DEX_SNAPSHOT, {**rec.dex, "tier": rec.tier.name, "sol_usd": sol_usd or 0.0})

    # ------------------------------------------------------------------ tiers

    def _desired_tier(self, rec: TokenRecord, now: float) -> Tier:
        tier = self._base_tier(rec, now)
        if rec.lead_until > now and tier < Tier.HOT:
            return Tier.HOT  # mentioned on Telegram / DEX Screener: watch it closely (free stream), the bots decide on the chart
        return tier

    def _base_tier(self, rec: TokenRecord, now: float) -> Tier:
        cfg = self.cfg
        if rec.tier == Tier.DEAD and not rec.sticky:
            return Tier.DEAD
        if rec.tier == Tier.MIGRATED:
            started = rec.migrated_ts or now
            return Tier.DEAD if now - started > cfg.migrated_track_s and not rec.sticky else Tier.MIGRATED
        if rec.state is not None and rec.state.complete:
            return Tier.MIGRATED
        if not rec.sol_paired or (rec.is_mayhem and not cfg.track_mayhem):
            return Tier.FOCUS if rec.sticky else Tier.DEAD
        if rec.sticky:
            return Tier.FOCUS
        age = now - rec.created_ts
        progress = rec.best_progress(now)
        if rec.tier in (Tier.HOT, Tier.FOCUS) and age >= cfg.hot_max_age_s:
            return Tier.WARM
        if rec.tier == Tier.FOCUS:
            if progress >= cfg.focus_demote_pct:
                rec.below_since = None
                return Tier.FOCUS
            rec.below_since = rec.below_since or now
            if now - rec.below_since < cfg.focus_demote_after_s:
                return Tier.FOCUS
            return Tier.HOT if progress >= cfg.hot_demote_pct else Tier.WARM
        if rec.tier == Tier.HOT:
            if progress >= cfg.focus_promote_pct:
                return Tier.FOCUS
            if progress >= cfg.hot_demote_pct:
                rec.below_since = None
                return Tier.HOT
            rec.below_since = rec.below_since or now
            return Tier.WARM if now - rec.below_since >= cfg.hot_demote_after_s else Tier.HOT
        if rec.tier == Tier.WARM:
            if age > cfg.dead_after_s:
                return Tier.DEAD
            if progress >= cfg.focus_promote_pct and age < cfg.hot_max_age_s:
                return Tier.FOCUS
            if progress >= cfg.hot_promote_pct and age < cfg.hot_max_age_s:
                return Tier.HOT
            if progress < cfg.warm_demote_pct:
                rec.below_since = rec.below_since or now
                return Tier.COLD if now - rec.below_since >= cfg.warm_demote_after_s else Tier.WARM
            rec.below_since = None
            return Tier.WARM
        buys5 = int((rec.dex or {}).get("b5", 0))
        if progress >= cfg.warm_promote_est_pct or (buys5 >= cfg.warm_promote_buys_m5 and progress >= 10.0):
            return Tier.WARM
        if age > cfg.cold_max_age_s:
            return Tier.DEAD
        return Tier.COLD

    async def _set_tier(self, rec: TokenRecord, tier: Tier) -> None:
        old = rec.tier
        if tier == old:
            return
        rec.tier, rec.tier_since, rec.below_since = tier, time.time(), None
        if tier == Tier.MIGRATED:
            rec.radar_highest = self.board.highest(rec)
            self.board.graduated(rec)
            if (seen := facts(rec, rec.radar_highest, time.time())) is not None:
                self._event(MsgKind.GRAD_FACTS, {"mint": str(rec.mint), "ts": round(time.time(), 3), **seen})
        streamed = (Tier.HOT, Tier.FOCUS)
        if tier in streamed and old not in streamed:
            rec.crowd = rec.crowd or Crowd(from_birth=False)  # its biggest holder is still worth knowing; the rest cannot be judged
            await self.public_logs.watch_coin(rec.mint, rec.curve)
            if self.settings.has_helius:  # a second, faster source
                await self.helius.watch_account(rec.mint, rec.curve)
        if tier == Tier.FOCUS and old != Tier.FOCUS and self.settings.has_helius:
            await self.helius.watch_logs(rec.mint, rec.curve)
        if old == Tier.FOCUS and tier != Tier.FOCUS:
            await self.helius.unwatch_logs(rec.mint)
        if old in streamed and tier not in streamed:
            await self.helius.unwatch_account(rec.mint)
            if not rec.following:
                rec.crowd = None
                await self.public_logs.unwatch_coin(rec.mint)
        if tier in streamed and not rec.audit_requested:
            rec.audit_requested = True
            self._audit_queue.put_nowait(rec.mint)
        self._event(MsgKind.TIER, {**rec.identity(), "tier": tier.name, "from": old.name, "progress": round(rec.best_progress(time.time()), 3)})

    def effective_caps(self, now: float) -> tuple[int, int]:
        """(max_focus, max_hot) after shrinking for WebSocket credit pressure. Sticky coins are exempt."""
        budget = self.rpc.budget
        cap = budget.cap("ws")
        remaining = budget.remaining("ws")
        if cap <= 0 or remaining <= 0:
            return 0, 0
        day_fraction = max(0.02, (now % 86_400) / 86_400)
        pressure = ((cap - remaining) / cap) / day_fraction
        scale = 1.0 if pressure <= self.cfg.ws_pressure_limit else 1.0 / pressure
        return int(self.cfg.max_focus * scale), int(self.cfg.max_hot * scale)

    async def _tier_loop(self) -> None:
        last_refresh = 0.0
        last_prune = time.time()
        while True:
            now = time.time()
            desired = {mint: self._desired_tier(rec, now) for mint, rec in self.records.items()}
            max_focus, max_hot = self.effective_caps(now)
            for limit, tier in ((max_focus, Tier.FOCUS), (max_hot, Tier.HOT), (self.cfg.max_warm, Tier.WARM)):
                chosen = [m for m, t in desired.items() if t == tier]
                if len(chosen) > limit:
                    chosen.sort(key=lambda m: (bool(self.records[m].sticky), self.records[m].best_progress(now)), reverse=True)
                    for mint in chosen[limit:]:
                        if not self.records[mint].sticky:  # open positions are never starved of data
                            desired[mint] = Tier(tier - 1)
            for mint, tier in desired.items():
                await self._set_tier(self.records[mint], tier)
            await self._drop_dead_coins(now)
            for mint, sol, pct in self.operators.due(now):
                self._ride_over(mint, sol, pct)
            for mint in self._followed:
                rec = self.records[mint]
                if rec.crowd is not None and rec.crowd.block_sellers and self.slot > rec.crowd.block + 8:  # nobody traded after the dump
                    dump = rec.crowd.close_block()
                    if dump:
                        self._mass_dump(rec, dump, rec.crowd.block)
                self._send_crowd(rec, now)  # the last trade before a pause must not stay unsaid
                self.board.look(rec)
            await self._mind_the_line(now)
            heard = self.public_logs.hears_market  # then every trade tells the exact state, and only coins without one need to be read
            warm = {r.mint: r.curve for r in self.records.values() if r.tier == Tier.WARM and not (heard and r.state_exact)}
            if not (heard or self.helius.connected.is_set()):
                warm.update({r.mint: r.curve for r in self.records.values() if r.tier in (Tier.HOT, Tier.FOCUS)})
            self.poller.set_targets(warm)
            cold = sorted((r for r in self.records.values() if r.tier == Tier.COLD), key=lambda r: r.created_ts, reverse=True)
            scan = [str(r.mint) for r in self.records.values() if r.tier in (Tier.WARM, Tier.HOT, Tier.FOCUS, Tier.MIGRATED)]
            scan += [str(r.mint) for r in cold[: max(0, self.cfg.scanner_max_targets - len(scan))]]
            self.scanner.set_targets(scan)
            if now - last_refresh >= 60:  # late joiners rebuild their view from these
                last_refresh = now
                for rec in self.records.values():
                    if rec.tier in (Tier.FOCUS, Tier.HOT, Tier.WARM):
                        self._event(MsgKind.TIER, {**rec.identity(), "tier": rec.tier.name, "from": rec.tier.name, "progress": round(rec.best_progress(now), 3), "refresh": True})
            if self.collector.due():
                self.jobs.start(asyncio.to_thread(self.collector.write, self.collector.take()))
            if self.traders is not None and self.traders.due():
                self.jobs.start(asyncio.to_thread(self.traders.write, self.traders.take()))
            if now - last_prune >= 600:
                last_prune = now
                self._forget_dead_coins(now)
                for creator in [c for c, launches in self.creator_launches.items() if not launches or now - launches[-1] > 72 * 3600]:
                    del self.creator_launches[creator]
            self._tier_wake.clear()
            await asyncio.sleep(0.2)  # a coin that cannot be promoted (every place taken) must not keep this loop spinning
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._tier_wake.wait(), timeout=0.8)

    async def _mind_the_line(self, now: float) -> None:
        """Listen to the whole market only while it is wanted and the internet connection can take it."""
        listening = any(s.has_market for s in self.public_logs.streams)
        if self.lag.should_rest(now, listening):
            logger.warning("Your internet cannot keep up (%d times now). The big feed rests for %.0f minutes; the coins that matter go on.",
                           self.lag.rests, (self.lag.rest_until - now) / 60)
        await self.public_logs.prefer_faster()
        if listening and self.lag.behind(now) >= SLOW_S and now - self._hung_up > ANOTHER_SERVER_S:
            self._hung_up = now
            await self.public_logs.try_another_server()
        wanted = quick.load()["whole_market"] and not self.lag.resting(now)
        if wanted and not listening:
            await self.public_logs.watch_market()
        elif listening and not wanted:
            await self.public_logs.rest_market()

    def _forget_dead_coins(self, now: float) -> None:
        """Some 60,000 coins are launched a day and nearly all of them die at once. This process walks through every coin it remembers several
        times a second, so it must not remember those."""
        for mint in [m for m, r in self.records.items() if r.tier == Tier.DEAD and now - r.tier_since > self.cfg.dead_retention_s and not r.sticky]:
            del self.records[mint]
            self.forgotten[mint] = now
        self.forgotten = {m: t for m, t in self.forgotten.items() if now - t < self.cfg.registry_retention_s}

    # ------------------------------------------------------------------ commands & audits

    async def _command_loop(self) -> None:
        while True:
            for kind, _ts, body in self._commands.poll():
                try:
                    await self._handle_command(kind, body)
                except (KeyError, ValueError) as exc:
                    logger.warning("Bad command %s: %s", kind, exc)
            await asyncio.sleep(0.02)

    async def _handle_command(self, kind: MsgKind | int, body: dict[str, Any]) -> None:
        if kind == MsgKind.WATCH and body.get("tier") == "HOT":
            mint = Pubkey.from_string(body["mint"])
            rec = self.records.get(mint)
            if rec is None:
                rec = TokenRecord(mint=mint, curve=bonding_curve_pda(mint), created_ts=time.time(), tier_since=time.time())
                self.records[mint] = rec
            rec.lead_until = max(rec.lead_until, time.time() + min(3600.0, float(body.get("for_s") or 900)))
            if rec.tier < Tier.HOT:
                await self._set_tier(rec, Tier.HOT)
        elif kind == MsgKind.WATCH:
            mint = Pubkey.from_string(body["mint"])
            rec = self.records.get(mint)
            if rec is None:
                rec = TokenRecord(mint=mint, curve=bonding_curve_pda(mint), created_ts=time.time(), tier_since=time.time())
                self.records[mint] = rec
            rec.sticky.add(str(body.get("reason", "watch")))
            await self._set_tier(rec, Tier.FOCUS)
            if body.get("paid_backup"):
                await self.pumpportal.watch_tokens([str(mint)])
        elif kind == MsgKind.UNWATCH:
            mint = Pubkey.from_string(body["mint"])
            rec = self.records.get(mint)
            if rec is not None:
                rec.sticky.discard(str(body.get("reason", "watch")))
                if not rec.sticky:
                    await self.pumpportal.unwatch_tokens([str(mint)])
        elif kind == MsgKind.TRACK_WALLETS:
            wallets = {Pubkey.from_string(w) for w in body.get("wallets", [])}
            removed = self.tracked_wallets - wallets if body.get("replace") else set()
            self.tracked_wallets = wallets if body.get("replace") else self.tracked_wallets | wallets
            if removed:
                await self.pumpportal.unwatch_accounts([str(w) for w in removed])
            await self.pumpportal.watch_accounts([str(w) for w in self.tracked_wallets])
        elif kind == MsgKind.AUDIT_REQUEST:
            mint = Pubkey.from_string(body["mint"])
            rec = self.records.get(mint)
            if rec is not None and not rec.audit_requested:
                rec.audit_requested = True
                self._audit_queue.put_nowait(mint)

    async def _audit_loop(self) -> None:
        while True:
            mint = await self._audit_queue.get()
            rec = self.records.get(mint)
            if rec is None or rec.audited:
                continue
            if not self.rpc.budget.allowed("audit", 5) or not self.rpc.budget.allowed("history", 5):
                await asyncio.sleep(30)
                rec.audit_requested = False
                continue
            known = rec.crowd is not None and rec.crowd.from_birth  # its trades already say who holds it
            result = await self.auditor.audit(mint, creator=rec.creator, uri=rec.uri, light=known and not self.settings.has_helius,
                                              birth_known=rec.birth_known, on_page=lambda late, r=rec: self._publish_audit(r, late))
            rec.audited = True
            self._publish_audit(rec, result)

    def _publish_audit(self, rec: TokenRecord, result: AuditResult) -> None:
        mint_str = str(rec.mint)
        image_reuse = len(self.image_owners[result.image_cid] - {mint_str}) if result.image_cid else 0
        handle_reuse = len(self.handle_owners[result.x_handle] - {mint_str}) if result.x_handle else 0
        if result.image_cid:
            self.image_owners[result.image_cid].add(mint_str)
        if result.x_handle:
            self.handle_owners[result.x_handle].add(mint_str)
        launches = len(self.creator_launches.get(rec.creator, ())) if rec.creator else 0
        self._event(
            MsgKind.AUDIT,
            {**self._fill_from_ledger(rec, result.as_message()), "image_reuse": image_reuse, "handle_reuse": handle_reuse,
             "creator_launches_72h": launches, "dev_buy": rec.dev_initial_tokens},
        )

    @staticmethod
    def _fill_from_ledger(rec: TokenRecord, audit: dict[str, Any]) -> dict[str, Any]:
        """What the chain did not answer (the free server refuses to list holders, long histories are not paged back) comes from the trades."""
        if rec.crowd is None or not rec.crowd.from_birth:
            return audit
        read = rec.crowd.read()
        for key, known in (("top10_pct", read["top10_pct"]), ("dev_pct", read["creator_pct"]), ("bundler_pct", read["early_pct"]), ("authorities_revoked", True)):
            if audit.get(key) is None:
                audit[key] = known
        return audit

    async def _heartbeat_loop(self) -> None:
        last_status = 0.0
        while True:
            self.bus.counters.heartbeat(ROLE)
            now = time.time()
            if now - last_status >= 5.0:
                last_status = now
                write_status("market", {
                    "tiers": self.tier_counts(), "tracked_wallets": len(self.tracked_wallets),
                    "has_key": self.settings.has_helius, "helius_connected": self.helius.connected.is_set(), "helius_stalls": self.helius.stalls, "slot": self.slot,
                    "pumpportal_connected": self.pumpportal.connected.is_set(), "pumpportal_stalls": self.pumpportal.stalls,
                    "pumpportal_messages": self.pumpportal.messages, "dex_requests": self.scanner.requests, "sol_usd": self.scanner.sol_usd,
                    "poll_interval_s": round(self.poller.current_interval_s, 1), "audit_queue": self._audit_queue.qsize(),
                    "rpc_failovers": self.rpc.failovers, "caps": dict(zip(("focus", "hot"), self.effective_caps(now), strict=True)),
                    "discovered": self.discovered, "behind_s": round(behind := self.lag.behind(now, self.public_logs.hears_market), 1), "slow": behind >= SLOW_S,
                    "market_rests": self.lag.resting(now),
                    "followed": len(self._followed), "crew_wallets": len(self.crews), "crews_known": self._crews_known(now), "public_logs_connected": self.public_logs.is_connected, "public_logs_mb": round(self.public_logs.wire_bytes / 1e6, 2),
                    "public_logs_stalls": self.public_logs.stalls,
                })
            await asyncio.sleep(1.0)

    async def _radar_loop(self) -> None:
        """Keeps the radar's screen in the app fresh. It is only a window: if something goes wrong here, the feeds must go on."""
        while True:
            wait = RADAR_SCREEN_S
            try:
                await self.board.think()
                await asyncio.to_thread(write_status, "radar", {**self.board.status(), "graduates": self.graduates.screen()})
            except Exception:
                logger.exception("crash radar: its screen could not be updated")
                wait = 60.0
            await asyncio.sleep(wait)

    # ------------------------------------------------------------------ introspection (dashboard/tests)

    def tier_counts(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for rec in self.records.values():
            counts[rec.tier.name] += 1
        return dict(counts)
