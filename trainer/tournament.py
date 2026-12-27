"""Trainer process: the single SQLite writer, the 20-genome tournament, the out-of-sample gate, evolution.

Ingests from the bus (replays the rings after a restart; every write is idempotent):
* POSITION / FILL from the engine -> ``positions_ledger``, ``position_fills``, ``sim_events``;
* NEW_TOKEN / AUDIT / MIGRATION / AI_RESULT -> ``token_audit_cache``, ``ai_calls``;
* SIGNAL -> ``signals``; trade ticks of FOCUS coins -> ``trades`` (pruned after 7 days);
* shared counters -> ``credit_ledger`` / ``spend_ledger`` once a minute.

Periodic work:
* per-bot metrics after every closed trade, plus the walk-forward out-of-sample gate (out-of-sample trades
  only, bootstrap PF lower bound) - passing it is announced;
* hourly smart-wallet harvest from recorded trades -> tracked wallets for strategy 2;
* nightly evolution (once per UTC day after ``evolve_hour_utc``): elites keep their genome and
  start (or continue) their out-of-sample window, the worst mature genomes are replaced.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import random
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite
import orjson
from solders.pubkey import Pubkey

from background import Jobs
from chain.constants import bonding_curve_pda
from chain.pump_state import BondingCurveAccount
from config import DATA_DIR, PROJECT_ROOT, Settings
from db.filters import not_arena
from db.schema import open_writer
from filters.anti_rug_ml import RugModel, fit_logistic
from ipc import quick_settings as quick
from ipc.bus import Bus, Cursor, MsgKind, MultiCursor, publish
from ipc.records import read_tick
from ipc.shm_counters import CREDIT_COLUMNS
from ipc.status_file import write_status
from math_engine.bonding_curve import spot_price_lamports_per_token
from math_engine.worker import RUG_MODEL_PATH
from pilot import grow as pilot_grow
from pilot import reality as pilot_reality
from pilot.model import Pilot
from radar.grow import MIN_NEW, history, new_crashes, trouble
from radar.watch import HOME as RADAR_HOME
from rpc.helius_client import SolanaRpc
from strategies.params import clamp_params, initial_population
from trainer.learning import EntryModel, entry_features, fit_entry_model, keep_old_entry, loss_lesson, shadow_samples
from trainer.memory_vault import write_social_note, write_vault
from trainer.training import REQUESTS as TRAINING_REQUESTS, TrainingCoordinator
from trainer.playbook import write_playbook
from trainer.wallet_sources import fetch_cabalspy, worth_tracking
from trainer.genetic_optimizer import GateConfig, GenomeState, TradeRecord, compute_metrics, evaluate_live_gate, evolve
from trainer.wallet_harvester import harvest

logger = logging.getLogger("trench.trainer")

ROLE = "trainer"
_CLOSED = ("CLOSED_TP", "CLOSED_SL", "CLOSED_TIME", "CLOSED_ANTIRUG", "CLOSED_MIRROR", "REVERTED_ENTRY")


def _utc_date(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%d")


# Raw trades and thoughts are up to 1 GB a day and thrown away after a few days anyway, and the pools of graduates are 40,000 looks a day. Seven
# copies of them would fill the disk
NOT_KEPT = ("trades", "decisions", "grad_samples")


def _copy_database(source: Path, target: Path) -> None:
    """Everything but NOT_KEPT. On its own connection, because the shared one is busy. Only a finished copy gets the real name."""
    part = target.with_suffix(".part")
    part.unlink(missing_ok=True)
    db = sqlite3.connect(part, uri=True, timeout=30)
    try:
        db.execute("ATTACH ? AS bot", (f"file:{source.as_posix()}?mode=ro",))
        db.execute("BEGIN")  # one moment for all tables
        parts = db.execute("SELECT type, name, sql FROM bot.sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type != 'table'").fetchall()
        for kind, name, sql in parts:  # tables first, then their indexes
            db.execute(sql)
            if kind == "table" and name not in NOT_KEPT:
                db.execute(f'INSERT INTO main."{name}" SELECT * FROM bot."{name}"')
        db.execute(f"PRAGMA main.user_version = {int(db.execute('PRAGMA bot.user_version').fetchone()[0])}")
        db.commit()
    finally:
        db.close()
    part.replace(target)


def slot_of(bot_id: str) -> int:
    return int(bot_id.split("_")[1][:2])


class TrainerService:
    def __init__(
        self,
        settings: Settings,
        bus: Bus,
        *,
        rpc: SolanaRpc | None = None,
        gate: GateConfig | None = None,
        evolve_hour_utc: int = 7,
        min_trades: int = 30,
    ) -> None:
        self.jobs = Jobs(logger)
        self.settings = settings
        self.bus = bus
        self.rpc = rpc  # only for labelling outcomes (one call per 100 coins per hour)
        self._commands = MultiCursor(bus.commands.values(), from_start=True)
        self.status: dict[str, Any] = {"model": RugModel.load(RUG_MODEL_PATH).source}
        self.gate = gate or GateConfig()
        self.evolve_hour_utc = evolve_hour_utc
        self.min_trades = min_trades
        self.db: aiosqlite.Connection | None = None
        self._fills = Cursor(bus.fills, from_start=True)
        self._events = Cursor(bus.events, from_start=True)
        self._signals = MultiCursor(bus.signals, from_start=True)
        self._ai = Cursor(bus.ai, from_start=True)
        self._tick_last = bus.ticks.head
        self._dirty_bots: set[str] = set()
        self._trade_rows: list[tuple[Any, ...]] = []
        self.bankroll = int(settings.bankroll_sol * 1e9)
        self.training = TrainingCoordinator(self)
        from trainer.arena import ArenaService

        self.arena = ArenaService(self)  # compete mode: while a match runs, the helpers below pause
        self._started_ms = int(time.time() * 1000)

    # ------------------------------------------------------------------ lifecycle

    async def run(self) -> None:
        self.bus.counters.claim(ROLE)
        self.db = await open_writer(self.settings.db_path)
        await self._ensure_population()
        await self._backfill_params()
        await self._diversify_explorers()
        await self._social_scouts()
        await self._early_birds()
        await self._wc_hype_ladder()
        await self._remove_councilors()
        await self._override_trial()
        await self._post_grad_trial()
        await self._post_grad_rollout()
        await self._market_brake_trial()
        await self._hold_trial()
        await self._strategy_b_trial()
        await self._real_crowd_trial()
        await self._launch_riders()
        await self._pilots()
        await self._note_recovery()
        await asyncio.gather(self._ingest_loop(), self._metrics_loop(), self._nightly_loop(), self._harvest_loop(), self._librarian_loop(), self._overview_loop(), self._label_loop(), self._status_loop(),
                             self._learning_loop(), self._radar_loop(), self._pilot_loop(), self.training.run(), self._social_loop(), self._market_loop(), self.arena.run())

    # ------------------------------------------------------------------ learning from our own trades

    async def _backfill_params(self) -> None:
        """New tunable rules (learned win odds, cool-offs, drawdown sizing) reach existing bots with their defaults."""
        changed = 0
        async with self.conn.execute("SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1") as cur:
            rows = await cur.fetchall()
        for bot_id, strategy, params_json in rows:
            params = orjson.loads(params_json)
            filled = clamp_params(strategy, params)
            if filled != params:
                await self.conn.execute("UPDATE bot_genomes SET params_json = ? WHERE bot_id = ?", (orjson.dumps(filled).decode(), bot_id))
                changed += 1
        if changed:
            await self.conn.commit()
            self._announce_genomes(f"{changed} genomes gained new learning parameters")

    # Loose-to-moderate entry rules for Final Stretch "explorers". Paper trades cost nothing, and a population that
    # never trades can neither learn nor evolve: these bots generate the outcomes the entry model, the loss lessons
    # and nightly evolution learn from. Bot_01 stays the strict reference.
    EXPLORER_LADDER = (
        # in30 SOL, buy/sell, buyers 60 s, buyer ratio, watched s, max top10 %, max rug risk, window
        (0.5, 1.1, 6, 0.45, 10, 55.0, 0.45, 70.0, 93.0),
        (1.0, 1.2, 8, 0.50, 15, 50.0, 0.40, 72.0, 92.0),
        (1.5, 1.3, 10, 0.55, 20, 50.0, 0.38, 74.0, 92.0),
        (2.5, 1.5, 12, 0.60, 25, 45.0, 0.35, 75.0, 91.0),
        (3.5, 1.6, 14, 0.62, 30, 45.0, 0.32, 76.0, 90.0),
        (5.0, 1.8, 16, 0.65, 30, 42.0, 0.30, 77.0, 90.0),
        (6.5, 2.0, 18, 0.68, 30, 40.0, 0.28, 78.0, 89.0),
    )

    # Four scouts from careful to curious: (min mentions, min voices, min hype, curve window, net buying, buyers)
    SCOUT_LADDER = (
        (3, 2, 5.0, 60.0, 92.0, 1.0, 10),
        (2, 2, 4.0, 55.0, 93.0, 0.5, 8),
        (2, 1, 3.0, 45.0, 94.0, 0.3, 6),
        (1, 1, 2.0, 40.0, 95.0, 0.0, 4),
    )

    async def _social_scouts(self) -> None:
        """Bots whose strategy cannot trade yet (second leg needs PumpSwap buys, CEX momentum the Alpaca service) get a job:
        each becomes a social scout that buys coins people post about on Telegram / DEX Screener, only when the chart agrees."""
        if await self._kv_get("social_scouts_v1"):
            return
        async with self.conn.execute(
            "SELECT bot_id, strategy_type FROM bot_genomes WHERE is_alive = 1 AND strategy_type IN ('second_leg', 'cex_momentum') ORDER BY bot_id DESC"
        ) as cur:
            idle = [r[0] for r in await cur.fetchall()][:4]
        from strategies.params import default_params

        changed = []
        for bot_id, rung in zip(sorted(idle), self.SCOUT_LADDER, strict=False):
            params = default_params("social_scout")
            keys = ("min_mentions", "min_voices", "min_hype", "entry_progress_min", "entry_progress_max", "min_net_inflow_30s_sol", "min_unique_buyers_60s")
            params.update(dict(zip(keys, rung, strict=True)))
            params["position_size_pct"] = 9.0
            params = clamp_params("social_scout", params)
            await self.conn.execute("UPDATE bot_genomes SET strategy_type = 'social_scout', params_json = ?, updated_ts = ?, frozen_at_ts = NULL WHERE bot_id = ?",
                                    (orjson.dumps(params).decode(), int(time.time()), bot_id))
            changed.append(bot_id)
        await self._kv_set("social_scouts_v1", str(int(time.time())))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "action", None, None,
                 f"{', '.join(changed)} became social scouts: they watch coins people post about on Telegram and DEX Screener and buy only when the chart, "
                 "the buyers and the rug filters agree. Their old strategies cannot trade yet.", orjson.dumps({"bots": changed}).decode()),
            )
        await self.conn.commit()
        self._announce_genomes("social scouts created")

    # Replaying ~980 coins showed the edge sits early on the curve (58-75%) when coordinated dumps are avoided, and that late
    # entries cannot pay after fees. Two idle bots test that live: a plain early bird and a stricter one behind the dump model.
    EARLY_BIRDS = (
        {"entry_progress_min": 58.0, "entry_progress_max": 75.0, "min_net_inflow_30s_sol": 0.5, "min_unique_buyers_60s": 6, "max_p_dump": 1.0},
        {"entry_progress_min": 62.0, "entry_progress_max": 78.0, "min_net_inflow_30s_sol": 1.0, "min_unique_buyers_60s": 8, "max_p_dump": 0.06},
    )
    EARLY_BIRD_EXITS = {"min_buy_sell_ratio_30s": 1.1, "min_unique_buyer_ratio_60s": 0.4, "min_observed_s": 10, "max_p_rug": 0.45, "max_top10_pct": 55.0,
                        "max_bundler_pct": 30.0, "max_dev_pct": 12.0, "reflex_sell_pct_supply": 3.0, "stop_loss_pct": 40.0, "trailing_stop_pct": 45.0,
                        "stagnation_s": 900, "stagnation_min_gain": 2.0, "stop_progress_drop": 12.0, "partial_exit_progress": 99.5,
                        "partial_exit_fraction": 0.3, "max_hold_s": 2400, "position_size_pct": 9.0}

    # Wallet-convergence bots never traded: smart wallets did converge (34 coins in 3 h), but every bot also wanted hype 4+
    # at that moment. A ladder keeps copy trading rare, keeps one strict control and lets the others produce data.
    WC_HYPE_LADDER = {"Bot_09": 4.0, "Bot_13": 3.0, "Bot_11": 2.5, "Bot_14": 2.0, "Bot_10": 1.5, "Bot_12": 1.0}

    async def _wc_hype_ladder(self) -> None:
        if await self._kv_get("wc_hype_ladder_v1"):
            return
        changed = []
        for bot_id, hype in self.WC_HYPE_LADDER.items():
            async with self.conn.execute("SELECT params_json FROM bot_genomes WHERE bot_id = ? AND is_alive = 1 AND strategy_type = 'wallet_convergence'",
                                         (bot_id,)) as cur:
                row = await cur.fetchone()
            if row is None:
                continue
            params = orjson.loads(row[0])
            old = params.get("wc_min_hype")
            params["wc_min_hype"] = hype
            params = clamp_params("wallet_convergence", params)
            await self.conn.execute("UPDATE bot_genomes SET params_json = ?, updated_ts = ? WHERE bot_id = ?", (orjson.dumps(params).decode(), int(time.time()), bot_id))
            await self.conn.execute(
                "INSERT INTO rule_changes (ts_ms, bot_id, source, session_id, old_json, new_json, evidence_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), bot_id, "fix:wc_hype_ladder", None, orjson.dumps({"wc_min_hype": old}).decode(),
                 orjson.dumps({"wc_min_hype": hype}).decode(),
                 orjson.dumps({"verdict": "smart wallets converged on coins, but a hype of 4+ blocked every copy trade; hype ladder from strict to curious",
                               "changes": [f"hype needed: {old} -> {hype}"]}).decode()),
            )
            changed.append(f"{bot_id} {hype:g}")
        await self._kv_set("wc_hype_ladder_v1", str(int(time.time())))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "action", None, None,
                 "Wallet-convergence bots get a hype ladder (" + ", ".join(changed) + "): smart wallets did converge, but a hype of 4+ at that "
                 "moment blocked every copy trade. Copy trading stays rare; Bot_09 stays strict as the control.", "{}"),
            )
        await self.conn.commit()
        self._announce_genomes("wallet-convergence hype ladder")

    async def _remove_councilors(self) -> None:
        """No voting on the trade path: snipers act on their own hard rules, instantly. The specialists' opinions are still
        recorded and judged, to learn which signals matter, but they never delay or block a trade."""
        if await self._kv_get("council_off_v1"):
            return
        async with self.conn.execute("SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1") as cur:
            rows = await cur.fetchall()
        for bot_id, strategy, params_json in rows:
            params = orjson.loads(params_json)
            if params.get("councilor"):
                params["councilor"] = 0
                await self.conn.execute("UPDATE bot_genomes SET params_json = ? WHERE bot_id = ?", (orjson.dumps(clamp_params(strategy, params)).decode(), bot_id))
        await self._kv_set("council_off_v1", str(int(time.time())))
        await self._kv_set("council_v1", str(int(time.time())))  # never seat councilors again
        await self.conn.commit()

    OVERRIDE_TRIAL = ("Bot_02", "Bot_04", "Bot_06", "Bot_08", "Bot_16")  # Bot_01/03/05/07 and Bot_15 stay strict: the control group

    async def _override_trial(self) -> None:
        """Half the Final Stretch bots may bend one "at least" rule on two strong signs (strategies/overrides.py). The replay
        cannot see smart wallets, callers or hype, so only live trades can show whether bending on those signs pays."""
        if await self._kv_get("override_trial_v1"):
            return
        changed = []
        async with self.conn.execute("SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch'") as cur:
            rows = await cur.fetchall()
        for bot_id, strategy, params_json in rows:
            if bot_id not in self.OVERRIDE_TRIAL:
                continue
            params = orjson.loads(params_json)
            params.update({"override_min_signs": 2, "override_size_factor": 0.7})
            await self.conn.execute("UPDATE bot_genomes SET params_json = ?, updated_ts = ? WHERE bot_id = ?",
                                    (orjson.dumps(clamp_params(strategy, params)).decode(), int(time.time()), bot_id))
            changed.append(bot_id)
        await self._kv_set("override_trial_v1", str(int(time.time())))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "action", None, None,
                 f"Override trial: {', '.join(changed)} may bend one \"at least\" rule when a coin shows two strong signs (smart wallets, a proven "
                 "caller, a creator with a track record, clean holders, high hype) and very low dump risk, buying at 70% size. The other Final "
                 "Stretch bots stay strict as the control group. Spike, crowd and safety limits never bend.", orjson.dumps({"bots": changed}).decode()),
            )
        await self.conn.commit()
        self._announce_genomes("override trial")

    MARKET_BRAKE_TRIAL = ("Bot_01", "Bot_03", "Bot_04", "Bot_06", "Bot_16")  # crossed with the override and post-graduation trials

    async def _market_loop(self) -> None:
        """The market reading (trainer/regime.py) every 2 minutes into data/status/regime.json; the math workers read it."""
        from trainer import regime

        await asyncio.sleep(30)
        while True:
            try:
                if self.arena.active:
                    await asyncio.sleep(30)
                    continue  # compete mode: the market analyst pauses
                result = await self.training._in_pool(regime.job_live, str(self.settings.db_path))
                write_status("regime", result)  # not "market": that is the market process's own status file
            except Exception:
                logger.exception("Market reading failed")
            await asyncio.sleep(120)

    async def _market_brake_trial(self) -> None:
        """Half the Final Stretch bots sit out while the market is cold (the coins of the last 2 hours averaged below -5%)."""
        if await self._kv_get("market_brake_v1"):
            return
        changed = []
        async with self.conn.execute("SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch'") as cur:
            rows = await cur.fetchall()
        for bot_id, strategy, params_json in rows:
            if bot_id not in self.MARKET_BRAKE_TRIAL:
                continue
            params = orjson.loads(params_json)
            params["min_market_roi"] = -5.0
            await self.conn.execute("UPDATE bot_genomes SET params_json = ?, updated_ts = ? WHERE bot_id = ?",
                                    (orjson.dumps(clamp_params(strategy, params)).decode(), int(time.time()), bot_id))
            changed.append(bot_id)
        await self._kv_set("market_brake_v1", str(int(time.time())))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "action", None, None,
                 f"Cold market brake: {', '.join(changed)} sit out while the coins of the last 2 hours averaged below -5%. Live Final Stretch trades "
                 "made in such a market lost 0.687 SOL over 89 trades (the rest lost 0.135 over 161); on the replay, coins after a cold 2 hours "
                 "averaged -10% vs +7% after a warm one. The other Final Stretch bots keep trading as the control group.",
                 orjson.dumps({"bots": changed}).decode()),
            )
        await self.conn.commit()
        self._announce_genomes("market brake trial")

    HOLD_TRIAL = ("Bot_03_g3", "Bot_15_g2")  # children of Bot_01 x Bot_02; their siblings Bot_06_g3 and Bot_16_g2 keep the stars' exits

    async def _hold_trial(self) -> None:
        """Hold for graduation on two children of the stars: a -60% catastrophe stop, no panic sells on one big sell, no stall exit.
        On the bots' real entries (calibrated replay, 387 trades) this made +2.31 SOL vs +0.04 for their rules, and on the stars'
        own trades +1.06 vs +0.50 (Bot_02) and +0.28 vs +0.19 (Bot_01); the rule search did not adopt it for the stars because their
        old rules are flattered on the coins they were tuned on, so it is settled live. memory/Survey.md compares every bot with
        hold-style exits against the rest."""
        if await self._kv_get("hold_trial_v1"):
            return
        from trainer.replay import RESEARCH_SEEDS

        hold = next(fn for label, fn in RESEARCH_SEEDS if label.startswith("hold for graduation"))
        changed = []
        async with self.conn.execute("SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch'") as cur:
            rows = await cur.fetchall()
        for bot_id, strategy, params_json in rows:
            if bot_id not in self.HOLD_TRIAL:
                continue
            old = orjson.loads(params_json)
            new = clamp_params(strategy, {**old, **hold(old)})
            await self.conn.execute("UPDATE bot_genomes SET params_json = ?, updated_ts = ? WHERE bot_id = ?", (orjson.dumps(new).decode(), int(time.time()), bot_id))
            await self.conn.execute(
                "INSERT INTO rule_changes (ts_ms, bot_id, source, session_id, old_json, new_json, evidence_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), bot_id, "trial:hold_for_graduation", None, orjson.dumps(old).decode(), orjson.dumps(new).decode(),
                 orjson.dumps({"verdict": "hold-for-graduation trial (tools/research/exp_exit_policies.py)"}).decode()))
            changed.append(bot_id)
        await self._kv_set("hold_trial_v1", str(int(time.time())))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "action", None, None,
                 f"Hold-for-graduation trial: {', '.join(changed)} now hold for graduation (a -60% catastrophe stop, no panic sells, no stall exit). "
                 "On the bots' real entries this made +2.31 SOL vs +0.04 for their rules; their siblings Bot_06_g3 and Bot_16_g2 keep the stars' "
                 "exits as the control group.", orjson.dumps({"bots": changed}).decode()))
        await self.conn.commit()
        self._announce_genomes("hold-for-graduation trial")

    STRATEGY_B_TRIAL = {"Bot_03_g3": "B1", "Bot_08": "B1", "Bot_15_g2": "B2", "Bot_16_g2": "B3"}
    STRATEGY_B_TRIAL_STAGES = (("strategy_b_trial_v1", STRATEGY_B_TRIAL), ("strategy_b_trial_v2", {"Bot_05": "B1P"}))

    async def _strategy_b_trial(self) -> None:
        """Strategy B on four bots, settled by live paper trades: buy early (65-75% of the curve) only when the out-of-fold dump risk is
        at most 0.03, take profit at +10% (B1), +15% (B2) or +20% (B3), a -60% catastrophe stop, out after an hour. On the calibrated
        replay with the full bot rules it made money on every one of 4 days: 77.9% / 73.0% / 70.8% won, +4.2% / +5.4% / +7.0% a trade
        (tools/research/exp_strategy_b_grid.py). The stars and the freshly retrained bots are the comparison."""
        for key, assignments in self.STRATEGY_B_TRIAL_STAGES:
            if not await self._kv_get(key):
                await self._strategy_b_stage(key, assignments)

    async def _strategy_b_stage(self, key: str, assignments: dict[str, str]) -> None:
        from trainer.paper_ledger import reset_bot_portion
        from trainer.replay import STRATEGY_PACKAGES

        changed = []
        async with self.conn.execute("SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch'") as cur:
            rows = await cur.fetchall()
        for bot_id, strategy, params_json in rows:
            package = assignments.get(bot_id)
            if package is None:
                continue
            old = orjson.loads(params_json)
            new = clamp_params(strategy, {**old, **STRATEGY_PACKAGES[package]})
            await self.conn.execute("UPDATE bot_genomes SET params_json = ?, updated_ts = ? WHERE bot_id = ?", (orjson.dumps(new).decode(), int(time.time()), bot_id))
            await self.conn.execute(
                "INSERT INTO rule_changes (ts_ms, bot_id, source, session_id, old_json, new_json, evidence_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), bot_id, f"trial:strategy_{package}", None, orjson.dumps(old).decode(), orjson.dumps(new).decode(),
                 orjson.dumps({"verdict": f"strategy {package} trial (tools/research/exp_strategy_b_grid.py)"}).decode()))
            reset_bot_portion(bot_id, f"strategy {package} trial: fresh portion")  # new rules: a fresh portion (and off the bench)
            changed.append(f"{bot_id} ({package})")
        await self._kv_set(key, str(int(time.time())))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "action", None, None,
                 f"Strategy B trial: {', '.join(changed)} buy at 65-75% of the curve only when the dump risk is at most 0.03, and take profit at "
                 "+10% (B1), +15% (B2), +20% (B3) or +7% with spread-out holders (B1+), with a -60% catastrophe stop and an hour at most. On the "
                 "calibrated replay each made money on every one of 4 days (78% / 73% / 71% / 81.5% won). Live paper trades decide.",
                 orjson.dumps({"bots": changed}).decode()))
        await self.conn.commit()
        self._announce_genomes("strategy B trial")

    REAL_CROWD_ORDER = ("C1", "C2", "C3", "C4")

    async def _real_crowd_trial(self) -> None:
        """Every second Final Stretch bot trades the real-crowd recipe (trainer/replay.py REAL_CROWD) from now on, in four close variants so they do
        not all want the same coin at the same moment. The other half keeps its rules: live paper trades show which half is better."""
        if await self._kv_get("real_crowd_trial_v1"):
            return
        from trainer.paper_ledger import reset_bot_portion
        from trainer.replay import STRATEGY_PACKAGES

        async with self.conn.execute("SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch' "
                                     "ORDER BY bot_id") as cur:
            rows = await cur.fetchall()
        changed, now = [], int(time.time())
        for n, (bot_id, strategy, params_json) in enumerate(rows[1::2]):
            package = self.REAL_CROWD_ORDER[n % len(self.REAL_CROWD_ORDER)]
            old = orjson.loads(params_json)
            new = clamp_params(strategy, {**old, **STRATEGY_PACKAGES[package]})
            await self.conn.execute("UPDATE bot_genomes SET params_json = ?, updated_ts = ? WHERE bot_id = ?", (orjson.dumps(new).decode(), now, bot_id))
            await self.conn.execute(
                "INSERT INTO rule_changes (ts_ms, bot_id, source, session_id, old_json, new_json, evidence_json) VALUES (?,?,?,?,?,?,?)",
                (now * 1000, bot_id, f"trial:real_crowd_{package}", None, orjson.dumps(old).decode(), orjson.dumps(new).decode(),
                 orjson.dumps({"verdict": f"real-crowd trial, variant {package}: no known crash crew, -15% stop"}).decode()))
            reset_bot_portion(bot_id, f"real-crowd trial {package}: fresh portion")  # new rules: a fresh portion (and off the bench)
            changed.append(f"{bot_id} ({package})")
        await self._kv_set("real_crowd_trial_v1", str(now))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (now * 1000, "trainer", "action", None, None,
                 f"Real-crowd trial: {', '.join(changed)} only look at who is behind a coin (no known crash crew), "
                 "get out 15% under their buy and otherwise hold for graduation. The other Final Stretch bots keep their rules, so you can compare both halves.",
                 orjson.dumps({"bots": changed}).decode()))
        await self.conn.commit()
        self._announce_genomes("real-crowd trial")

    # one takes every launch with a big creator buy, the other only the creators whose earlier launches paid (streams/operators.py)
    LAUNCH_RIDERS = ({}, {"min_creator_buy_sol": 5.0, "min_operator_rides": 3})

    async def _launch_riders(self) -> None:
        """The two wallet copiers that traded least get a new job (strategies/launch_ride.py), each with its own idea of which launches to ride."""
        if await self._kv_get("launch_riders_v1"):
            return
        from strategies.params import default_params
        from trainer.paper_ledger import reset_bot_portion

        async with self.conn.execute(
            "SELECT g.bot_id, g.strategy_type, g.params_json FROM bot_genomes g WHERE g.is_alive = 1 AND g.strategy_type = 'wallet_convergence' "
            "ORDER BY (SELECT COUNT(*) FROM positions_ledger p WHERE p.bot_id = g.bot_id), g.bot_id DESC LIMIT ?", (len(self.LAUNCH_RIDERS),)
        ) as cur:
            rows = await cur.fetchall()
        changed, now = [], int(time.time())
        for (bot_id, strategy, params_json), rules in zip(rows, self.LAUNCH_RIDERS, strict=False):
            new = clamp_params("launch_ride", {**default_params("launch_ride"), **rules})
            await self.conn.execute("UPDATE bot_genomes SET strategy_type = 'launch_ride', params_json = ?, updated_ts = ?, frozen_at_ts = NULL WHERE bot_id = ?",
                                    (orjson.dumps(new).decode(), now, bot_id))
            await self.conn.execute(
                "INSERT INTO rule_changes (ts_ms, bot_id, source, session_id, old_json, new_json, evidence_json) VALUES (?,?,?,?,?,?,?)",
                (now * 1000, bot_id, "trial:launch_ride", None, params_json, orjson.dumps(new).decode(),
                 orjson.dumps({"verdict": f"was {strategy} and hardly ever traded; now rides launches for {new['hold_s']} s"}).decode()))
            reset_bot_portion(bot_id, "launch rides: fresh portion")
            changed.append(bot_id)
        await self._kv_set("launch_riders_v1", str(now))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (now * 1000, "trainer", "action", None, None,
                 f"{' and '.join(changed)} hardly ever found a trade as wallet copiers. They now ride launches: they buy within seconds and sell half a minute "
                 "later, before the crew behind the coin dumps. One rides every launch whose creator buys 17+ SOL at once, the other only creators who always put in "
                 "the same amount and whose last launches paid.", orjson.dumps({"bots": changed}).decode()))
        await self.conn.commit()
        self._announce_genomes("launch riders")

    POST_GRAD_TRIAL = ("Bot_01", "Bot_02", "Bot_05", "Bot_06", "Bot_15")  # crossed with the override trial: each mix has bots

    async def _post_grad_rollout(self) -> None:
        """The trial is decided: every Final Stretch bot rides the buying after graduation for 2 minutes."""
        if await self._kv_get("post_grad_rollout_v1"):
            return
        changed = []
        async with self.conn.execute("SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch'") as cur:
            rows = await cur.fetchall()
        for bot_id, strategy, params_json in rows:
            params = orjson.loads(params_json)
            params["post_grad_hold_s"] = 120
            await self.conn.execute("UPDATE bot_genomes SET params_json = ?, updated_ts = ? WHERE bot_id = ?",
                                    (orjson.dumps(clamp_params(strategy, params)).decode(), int(time.time()), bot_id))
            changed.append(bot_id)
        await self._kv_set("post_grad_rollout_v1", str(int(time.time())))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "action", None, None,
                 "Post-graduation hold rolled out: every Final Stretch bot now holds a graduated coin 2 minutes before selling. In the trial, 15 held "
                 "sales averaged +45% vs +23% for the same trades sold at graduation (+22 points; worse only 27% of the time). On 127 recorded pools "
                 "the best fixed hold was 2 minutes (x1.40 average, x1.10 median); holding 7-10 minutes gave most of it back.",
                 orjson.dumps({"bots": changed, "hold_s": 120}).decode()),
            )
        await self.conn.commit()
        self._announce_genomes("post-graduation hold rolled out")

    async def _post_grad_trial(self) -> None:
        """Half the Final Stretch bots hold graduated coins 3 minutes before selling on PumpSwap. Recorded pools (dex_snapshots,
        58 coins priced within 2 min of graduation) averaged x1.40 at +3 min (90% range x1.21-1.60, median x1.06; 36% lower),
        then collapsed (median x0.35 at +30 min). The replay cannot price that window yet, so live paper trades decide."""
        if await self._kv_get("post_grad_hold_v1"):
            return
        changed = []
        async with self.conn.execute("SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch'") as cur:
            rows = await cur.fetchall()
        for bot_id, strategy, params_json in rows:
            if bot_id not in self.POST_GRAD_TRIAL:
                continue
            params = orjson.loads(params_json)
            params["post_grad_hold_s"] = 180
            await self.conn.execute("UPDATE bot_genomes SET params_json = ?, updated_ts = ? WHERE bot_id = ?",
                                    (orjson.dumps(clamp_params(strategy, params)).decode(), int(time.time()), bot_id))
            changed.append(bot_id)
        await self._kv_set("post_grad_hold_v1", str(int(time.time())))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "action", None, None,
                 f"Post-graduation trial: {', '.join(changed)} hold a graduated coin 3 minutes before selling on PumpSwap. Recorded pools averaged "
                 "x1.4 three minutes after graduation (median x1.06), then fell hard (median x0.35 after 30 minutes). The other Final Stretch bots "
                 "still sell at once.", orjson.dumps({"bots": changed}).decode()),
            )
        await self.conn.commit()
        self._announce_genomes("post-graduation trial")

    async def council_scores(self) -> dict[str, Any]:
        """Track records of every specialist and councilor from labelled votes (good: the neutral trade made 5%+, bad: lost 5%+)."""
        async with self.conn.execute("SELECT votes_json, decisions_json, outcome FROM council_votes WHERE outcome IN ('good', 'bad')") as cur:
            rows = await cur.fetchall()
        stats: dict[str, dict[str, int]] = {}
        for votes_json, decisions_json, outcome in rows:
            good = outcome == "good"
            for agent, v in orjson.loads(votes_json).items():
                vote = int(v[0]) if v else 0
                s = stats.setdefault(agent, {"labelled": 0, "correct": 0, "approve": 0, "veto": 0})
                if vote == 0:
                    continue
                s["labelled"] += 1
                s["approve" if vote > 0 else "veto"] += 1
                s["correct"] += int((vote > 0) == good)
            for name, approved in orjson.loads(decisions_json or "{}").items():
                s = stats.setdefault(f"councilor_{name}", {"labelled": 0, "correct": 0, "approve": 0, "veto": 0})
                s["labelled"] += 1
                s["approve" if approved else "veto"] += 1
                s["correct"] += int(bool(approved) == good)
        scores = {k: {**v, "accuracy": round((v["correct"] + 1) / (v["labelled"] + 2), 3)} for k, v in stats.items()}
        scores["_base"] = {"labelled": len(rows), "good_rate": round(sum(1 for r in rows if r[2] == "good") / len(rows), 3) if rows else None}
        return scores

    async def _early_birds(self) -> None:
        if await self._kv_get("early_birds_v1"):
            return
        async with self.conn.execute(
            "SELECT bot_id FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'second_leg' ORDER BY bot_id"
        ) as cur:
            idle = [r[0] for r in await cur.fetchall()][:2]
        from strategies.params import default_params

        changed = []
        for bot_id, rung in zip(idle, self.EARLY_BIRDS, strict=False):
            params = clamp_params("final_stretch", {**default_params("final_stretch"), **self.EARLY_BIRD_EXITS, **rung})
            await self.conn.execute("UPDATE bot_genomes SET strategy_type = 'final_stretch', params_json = ?, updated_ts = ?, frozen_at_ts = NULL WHERE bot_id = ?",
                                    (orjson.dumps(params).decode(), int(time.time()), bot_id))
            changed.append(bot_id)
        await self._kv_set("early_birds_v1", str(int(time.time())))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "action", None, None,
                 f"{', '.join(changed)} became early birds (Final Stretch at 58-78% of the curve, holding for graduation): the replay of ~980 coins "
                 "says the edge is early on the curve when dumps are avoided. Their old strategy (second leg) cannot trade yet.",
                 orjson.dumps({"bots": changed}).decode()),
            )
        await self.conn.commit()
        self._announce_genomes("early birds created")

    async def _note_recovery(self) -> None:
        path = DATA_DIR / "recovered.json"
        try:
            info = orjson.loads(path.read_bytes())
        except (OSError, ValueError):
            return
        path.unlink(missing_ok=True)
        when = time.strftime("%H:%M", time.localtime(float(info.get("ts") or time.time())))
        await self.conn.execute(
            "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
            (int(time.time() * 1000), "trainer", "action", None, None,
             f"Recovered automatically at {when}: {info.get('reason', 'unexpected stop')}. Open trades, models, lessons and the wallet were "
             "restored from the ledger.", "{}"),
        )
        await self.conn.commit()

    async def _diversify_explorers(self) -> None:
        if await self._kv_get("explorers_v1"):
            return
        async with self.conn.execute(
            "SELECT bot_id, params_json FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch' ORDER BY bot_id"
        ) as cur:
            rows = await cur.fetchall()
        changed = []
        for (bot_id, params_json), rung in zip(rows[1:], self.EXPLORER_LADDER, strict=False):
            params = orjson.loads(params_json)
            keys = ("min_net_inflow_30s_sol", "min_buy_sell_ratio_30s", "min_unique_buyers_60s", "min_unique_buyer_ratio_60s",
                    "min_observed_s", "max_top10_pct", "max_p_rug", "entry_progress_min", "entry_progress_max")
            params.update(dict(zip(keys, rung, strict=True)))
            params = clamp_params("final_stretch", params)
            await self.conn.execute("UPDATE bot_genomes SET params_json = ? WHERE bot_id = ?", (orjson.dumps(params).decode(), bot_id))
            changed.append(f"{bot_id} needs {rung[0]} SOL net buying and {rung[2]} buyers")
        await self._kv_set("explorers_v1", str(int(time.time())))
        if changed:
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "action", None, None,
                 f"{len(changed)} Final Stretch bots became explorers with looser entry rules, so the population trades, learns and evolves "
                 "instead of waiting for perfect coins. Bot_01 stays strict.", orjson.dumps({"changes": changed}).decode()),
            )
        await self.conn.commit()
        self._announce_genomes("explorer ladder applied")

    async def _trade_features(self, where: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        sql = (
            "SELECT p.position_id, p.bot_id, p.strategy_type, p.mint_or_symbol, p.net_realized_pnl_lamports, p.exit_reason, p.closed_ts_ms, s.features_json "
            "FROM positions_ledger p LEFT JOIN signals s ON s.mint = p.mint_or_symbol AND s.ts_ms = p.entry_signal_ts_ms "
            f"WHERE p.closed_ts_ms IS NOT NULL AND p.status != 'REVERTED_ENTRY' {where}"
        )
        async with self.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        out = []
        for position_id, bot_id, strategy, mint, net, exit_reason, closed, features_json in rows:
            out.append({"position_id": position_id, "bot_id": bot_id, "strategy": strategy, "mint": mint, "net": int(net or 0),
                        "exit": exit_reason or "", "closed": closed, "feats": entry_features(orjson.loads(features_json) if features_json else None)})
        return out

    async def write_lessons(self) -> int:
        """Turn every new losing trade into a written lesson in the decision log."""
        since = int(await self._kv_get("last_lesson_ts") or 0)
        losers = await self._trade_features("AND p.closed_ts_ms > ? AND p.net_realized_pnl_lamports < 0 ORDER BY p.closed_ts_ms", (since,))
        written = 0
        for t in losers[:200]:
            winners = await self._trade_features("AND p.bot_id = ? AND p.net_realized_pnl_lamports > 0", (t["bot_id"],))
            scope = "this bot's"
            if len(winners) < 4:
                winners = await self._trade_features("AND p.strategy_type = ? AND p.net_realized_pnl_lamports > 0", (t["strategy"],))
                scope = "this strategy's"
            text, evidence = loss_lesson(t["feats"], [w["feats"] for w in winners], net_sol=t["net"] / 1e9, exit_reason=t["exit"])
            text = text.replace("the winners", f"{scope} winners", 1)
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(t["closed"]), "trainer", "lesson", t["mint"], t["bot_id"], text[:300],
                 orjson.dumps({"position_id": t["position_id"], "net": t["net"] / 1e9, "exit": t["exit"], "evidence": evidence,
                               "winners_compared": len(winners)}).decode()),
            )
            await self._kv_set("last_lesson_ts", str(int(t["closed"])))
            written += 1
        if written:
            await self.conn.commit()
        return written

    async def refit_entry_models(self) -> dict[str, Any]:
        """Refit each strategy's entry model on every closed paper trade; workers start using it once it is trusted."""
        report: dict[str, Any] = {}
        changed = False
        shadow_rows, shadow_labels = await self._shadow_training()
        for strategy in ("final_stretch", "wallet_convergence"):
            trades = [t for t in await self._trade_features("AND p.strategy_type = ?", (strategy,)) if t["feats"].get("progress") == t["feats"].get("progress")]
            old = EntryModel.load(strategy)
            if strategy == "final_stretch" and len(shadow_rows) >= 60:
                # real trades count triple; shadow outcomes from every checked coin fill in the rest
                rows = [t["feats"] for t in trades] * 3 + shadow_rows
                labels = [1 if t["net"] > 0 else 0 for t in trades] * 3 + shadow_labels
                model = fit_entry_model(strategy, rows, labels)
                kept = keep_old_entry(model, old)
                if kept and old is not None:
                    report[strategy] = {"trades": len(trades), "shadow": len(shadow_rows), "trusted": old.trusted, "auc": old.auc,
                                        "status": "kept the current model", "why": kept, "refit_auc": model.auc}
                    continue
                model.save()
                changed = changed or model.trusted or bool(old and old.trusted)
                drivers = ", ".join(f"{name} {'+' if w > 0 else '-'}" for name, w in model.top_drivers())
                report[strategy] = {"trades": len(trades), "shadow": len(shadow_rows), "trusted": model.trusted, "auc": model.auc, "status": "refitted",
                                    "drivers": drivers, "shadow_win_rate": round(sum(shadow_labels) / len(shadow_labels), 3)}
                await self.conn.execute(
                    "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                    (int(time.time() * 1000), "trainer", "model", None, None,
                     f"Final Stretch entry model trained on {len(trades)} real trades and {len(shadow_rows)} shadow outcomes from checked coins: "
                     f"held-out AUC {model.auc:.2f}, {'now gating entries' if model.trusted else 'observing only'}. Strongest signals: {drivers}",
                     orjson.dumps(report[strategy]).decode()),
                )
                continue
            if len(trades) < 30 or (old is not None and old.trained_on == len(trades)):
                report[strategy] = {"trades": len(trades), "trusted": bool(old and old.trusted), "auc": old.auc if old else None,
                                    "status": "waiting for 30 trades" if len(trades) < 30 else "up to date"}
                continue
            model = fit_entry_model(strategy, [t["feats"] for t in trades], [1 if t["net"] > 0 else 0 for t in trades])
            kept = keep_old_entry(model, old)
            if kept and old is not None:
                report[strategy] = {"trades": len(trades), "trusted": old.trusted, "auc": old.auc, "status": "kept the current model", "why": kept,
                                    "refit_auc": model.auc}
                continue
            model.save()
            changed = changed or model.trusted or bool(old and old.trusted)
            drivers = ", ".join(f"{name} {'+' if w > 0 else '-'}" for name, w in model.top_drivers())
            report[strategy] = {"trades": len(trades), "trusted": model.trusted, "auc": model.auc, "status": "refitted", "drivers": drivers}
            await self.conn.execute(
                "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                (int(time.time() * 1000), "trainer", "model", None, None,
                 f"Entry model for {strategy.replace('_', ' ')} refit on {len(trades)} trades: held-out AUC {model.auc:.2f}, "
                 f"{'now gating entries' if model.trusted else 'observing only (not trusted yet)'}",
                 orjson.dumps({**report[strategy], "base_rate": model.base_rate, "logloss": model.logloss, "base_logloss": model.base_logloss}).decode()),
            )
        await self.conn.commit()
        self.status["entry_models"] = report
        if changed:
            self._announce_genomes("entry models refitted")
        return report

    async def _shadow_training(self) -> tuple[list[dict[str, float]], list[int]]:
        since = int((time.time() - 24 * 3600) * 1000)
        async with self.conn.execute("SELECT ts_ms, mint, body_json FROM decisions WHERE kind IN ('check', 'signal') AND ts_ms > ?", (since,)) as cur:
            checks = [(int(ts), mint, orjson.loads(body)) for ts, mint, body in await cur.fetchall() if mint and body]
        async with self.conn.execute("SELECT mint_address, graduation_ts FROM token_audit_cache WHERE graduated_to_dex = 1 AND graduation_ts IS NOT NULL") as cur:
            graduated = {m: float(g) for m, g in await cur.fetchall()}
        rows, labels = shadow_samples(checks, graduated)
        self.status["shadow_samples"] = len(rows)
        return rows, labels

    async def _learning_loop(self) -> None:
        last_refit = last_vault = last_import = 0.0
        last_review = time.time() - 3000  # first review ~10 minutes after start, then hourly
        while True:
            await asyncio.sleep(60)
            if self.arena.active:
                continue  # compete mode: lessons, refits and reviews wait for the match to end
            try:
                lessons = await self.write_lessons()
                if lessons:
                    logger.info("Wrote %d loss lessons", lessons)
                if time.time() - last_refit >= 900:
                    last_refit = time.time()
                    await self.refit_entry_models()
                if time.time() - last_import >= 12 * 3600 and self.settings.cabalspy_api_key.get_secret_value():
                    last_import = time.time()
                    await self.import_wallets()
                if time.time() - last_review >= 3600:
                    last_review = time.time()
                    verdict = await write_playbook(self.conn, self.settings, {"n": self.status.get("shadow_samples", 0),
                                                                              "win_rate": (self.status.get("entry_models") or {}).get("final_stretch", {}).get("shadow_win_rate", 0)})
                    await self.conn.execute("INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                                            (int(time.time() * 1000), "trainer", "model", None, None, f"Hourly review: {verdict}. See memory/Playbook.md", "{}"))
                    await self.conn.commit()
                    logger.info("AI review: %s", verdict)
                if time.time() - last_vault >= 900:
                    last_vault = time.time()
                    self.status["vault_notes"] = await write_vault(self.conn)
            except Exception:
                logger.exception("Learning step failed")

    async def _social_loop(self) -> None:
        """Every social mention becomes a lead; two hours later its outcome is known, and each source earns a track record."""
        from trainer import social_leads

        offsets: dict[str, int] = {}
        last_label = 0.0
        await asyncio.sleep(30)
        while True:
            if self.arena.active:
                await asyncio.sleep(30)
                continue  # compete mode: the social scout pauses
            try:
                added = await social_leads.ingest(self.conn, offsets)
                if added:
                    logger.info("Recorded %d new social leads", added)
                if time.time() - last_label >= 600:
                    last_label = time.time()
                    labelled = await social_leads.label(self.conn)
                    stats = await social_leads.source_stats(self.conn)
                    social_leads.write_scores(stats)
                    self.status["social_sources"] = len(stats)
                    write_social_note(stats, await self._lead_rows())
                    if labelled:
                        logger.info("Labelled %d social leads; %d sources have a track record", labelled, sum(1 for r in stats if r["labelled"]))
            except Exception:
                logger.exception("Social lead tracking failed")
            await asyncio.sleep(120)

    async def _lead_rows(self, limit: int = 40) -> list[tuple[Any, ...]]:
        async with self.conn.execute(
            "SELECT l.ts, l.source_key, l.mint, COALESCE(a.symbol, ''), l.outcome, l.progress_at, l.best_gain, l.worst_drop FROM social_leads l "
            "LEFT JOIN token_audit_cache a ON a.mint_address = l.mint ORDER BY l.ts DESC LIMIT ?", (limit,)
        ) as cur:
            return list(await cur.fetchall())

    ACTIONS = ("evolve", "refit", "lessons", "import_wallets", "harvest", "write_memory", "review", "retrain_models")

    async def _arena_action(self, body: dict[str, Any]) -> None:
        """Start or stop a compete match from the app; the answer goes to the decision log (and the Compete view)."""
        try:
            if body.get("action") == "arena_start":
                message = await self.arena.start(body.get("config") or {})
            else:
                message = await self.arena.stop()
        except Exception as exc:
            logger.exception("Arena action failed")
            message = f"failed: {type(exc).__name__}: {str(exc)[:160]}"
        await self.conn.execute("INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                                (int(time.time() * 1000), "trainer", "action", None, None, f"Compete mode: {message}", "{}"))
        await self.conn.commit()

    async def _run_action(self, action: str) -> None:
        """A button in the app. Each result is logged to the decision log so the Thinking view shows it."""
        try:
            if action == "evolve":
                result: Any = await self.evolve_now()
            elif action == "refit":
                result = await self.refit_entry_models()
            elif action == "lessons":
                result = await self.write_lessons()
            elif action == "import_wallets":
                result = await self.import_wallets()
            elif action == "harvest":
                result = await self.harvest_now()
            elif action == "review":
                result = await write_playbook(self.conn, self.settings, {"n": self.status.get("shadow_samples", 0)})
            elif action == "retrain_models":
                result = await self.retrain_models()
            else:
                result = await write_vault(self.conn)
            title = f"Ran '{action.replace('_', ' ')}' from the app: {str(result)[:200]}"
        except Exception as exc:
            logger.exception("Action %s failed", action)
            title = f"'{action.replace('_', ' ')}' failed: {type(exc).__name__}: {str(exc)[:160]}"
        await self.conn.execute("INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                                (int(time.time() * 1000), "trainer", "action", None, None, title, "{}"))
        await self.conn.commit()

    async def retrain_models(self) -> str:
        """The "Retrain the models" button: the shared models, refit from every recorded coin and trade, while bots keep trading."""
        from trainer import regime
        from trainer.training import job_dump_model

        dump = await self.training._in_pool(job_dump_model)
        entry = await self.refit_entry_models()
        market = await self.training._in_pool(regime.job_live, str(self.settings.db_path))
        write_status("regime", market)
        self._announce_genomes("models retrained from the app")  # math workers reload the models
        entry_text = ", ".join(f"{k.replace('_', ' ')} {v.get('status')}" for k, v in (entry or {}).items())
        return (f"dump-risk model: {dump.get('summary', 'done') if isinstance(dump, dict) else dump}; entry models: {entry_text or 'done'}; "
                f"market reading: {market.get('label')} ({market.get('roi')})")

    async def import_wallets(self) -> str:
        """Seed tracked wallets from CabalSpy's 30-day smart-money and KOL leaderboards (free key)."""
        key = self.settings.cabalspy_api_key.get_secret_value()
        if not key:
            return "no CABALSPY_API_KEY in .env"
        wallets = [w for w in await fetch_cabalspy(key) if worth_tracking(w)]
        now = int(time.time())
        for w in wallets:
            await self.conn.execute(
                """INSERT INTO tracked_wallets (wallet_address, label, discovery_source, first_seen_ts, total_observed_trades, follower_2s_win_rate,
                   median_hold_seconds, twitter, wallet_type, external_pnl_sol, external_win_rate, last_updated_ts)
                   VALUES (?, ?, 'cabalspy', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(wallet_address) DO UPDATE SET label = excluded.label, twitter = excluded.twitter, wallet_type = excluded.wallet_type,
                   external_pnl_sol = excluded.external_pnl_sol, external_win_rate = excluded.external_win_rate,
                   follower_2s_win_rate = CASE WHEN tracked_wallets.discovery_source = 'auto_harvester' THEN tracked_wallets.follower_2s_win_rate
                                               ELSE excluded.follower_2s_win_rate END,
                   median_hold_seconds = CASE WHEN tracked_wallets.discovery_source = 'auto_harvester' THEN tracked_wallets.median_hold_seconds
                                              ELSE excluded.median_hold_seconds END,
                   last_updated_ts = excluded.last_updated_ts""",
                (w.wallet, w.name or w.wallet[:6], now, w.closed, w.win_rate, w.avg_hold_s, w.twitter, w.wallet_type, w.pnl_sol, w.win_rate, now),
            )
        await self.conn.commit()
        async with self.conn.execute(
            "SELECT wallet_address FROM tracked_wallets WHERE is_blacklisted = 0 ORDER BY COALESCE(external_pnl_sol, 0) DESC, follower_2s_win_rate DESC LIMIT 1500"
        ) as cur:
            tracked = [r[0] for r in await cur.fetchall()]
        if tracked:
            self._publish_wallets(tracked)
            self._announce_genomes(f"{len(wallets)} smart wallets imported")
        return f"imported {len(wallets)} profitable wallets, tracking {len(tracked)}"

    async def aclose(self) -> None:
        if self.db is not None:
            await self.db.commit()
            await self.db.close()

    @property
    def conn(self) -> aiosqlite.Connection:
        if self.db is None:
            raise RuntimeError("trainer database not open")
        return self.db

    async def _ensure_population(self) -> None:
        async with self.conn.execute("SELECT COUNT(*) FROM bot_genomes WHERE is_alive = 1") as cur:
            alive = (await cur.fetchone())[0]
        if alive:
            return
        now = int(time.time())
        for genome in initial_population():
            await self.conn.execute(
                "INSERT OR IGNORE INTO bot_genomes (bot_id, generation, strategy_type, params_json, updated_ts) VALUES (?, ?, ?, ?, ?)",
                (genome["bot_id"], 1, genome["strategy"], orjson.dumps(genome["params"]).decode(), now),
            )
            await self.conn.execute(
                "INSERT OR IGNORE INTO genome_history (generation, bot_id, params_json, metrics_json, ts) VALUES (1, ?, ?, '{}', ?)",
                (genome["bot_id"], orjson.dumps(genome["params"]).decode(), now),
            )
        await self.conn.commit()
        self._announce_genomes("initial population of 20 genomes created")
        logger.info("Created the initial 20-genome population.")

    def _announce_genomes(self, note: str) -> None:
        publish(self.bus.commands["trainer"], MsgKind.GENOMES_UPDATED, {"note": note, "ts": time.time()})

    # ------------------------------------------------------------------ ingestion

    async def _ingest_loop(self) -> None:
        last_commit = time.monotonic()
        last_counters = 0.0
        while True:
            wrote = 0
            for kind, _ts, body in self._fills.poll(2048):
                if kind == MsgKind.POSITION:
                    wrote += await self._safe(self._write_position, body)
                elif kind == MsgKind.FILL:
                    wrote += await self._safe(self._write_fill, body)
                elif kind == MsgKind.DECISION:
                    wrote += await self._safe(self._write_decision, "engine", body)
            for kind, _ts, body in self._events.poll(2048):
                wrote += await self._safe(self._write_event, kind, body)
            for kind, _ts, body in self._signals.poll(1024):
                if kind == MsgKind.SIGNAL:
                    wrote += await self._safe(self._write_signal, body)
                elif kind == MsgKind.FEATURE_SNAPSHOT:
                    wrote += await self._safe(self._write_snapshot, body)
                elif kind == MsgKind.DECISION:
                    wrote += await self._safe(self._write_decision, "math", body)
            for kind, ts_ns, body in self._commands.poll(256):
                if kind == MsgKind.ALERT:
                    wrote += await self._safe(self._write_alert, ts_ns, body)
                elif kind == MsgKind.ACTION and body.get("action") in self.ACTIONS:
                    if float(body.get("ts") or time.time()) * 1000 >= self._started_ms - 5_000:  # never re-run buttons replayed from the ring
                        self.jobs.start(self._run_action(str(body["action"])))
                elif kind == MsgKind.ACTION and body.get("action") in TRAINING_REQUESTS:
                    self.training.on_action(body)
                elif kind == MsgKind.ACTION and body.get("action") in ("arena_start", "arena_stop"):
                    if float(body.get("ts") or time.time()) * 1000 >= self._started_ms - 5_000:
                        self.jobs.start(self._arena_action(body))
            for kind, _ts, body in self._ai.poll(256):
                if kind == MsgKind.AI_RESULT:
                    wrote += await self._safe(self._write_ai, body)
            self._collect_trades()
            now = time.monotonic()
            if self._trade_rows and (len(self._trade_rows) >= 500 or now - last_commit >= 1.0):
                await self.conn.executemany(
                    "INSERT INTO trades (signature, mint, slot, ts, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok, real_sol, real_tok) "
                    "VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    self._trade_rows,
                )
                self._trade_rows.clear()
                wrote += 1
            if wrote and now - last_commit >= 0.5:
                await self.conn.commit()
                last_commit = now
            if time.time() - last_counters >= 60:
                last_counters = time.time()
                await self._write_counters()
            self.bus.counters.heartbeat(ROLE)
            await asyncio.sleep(0.05 if not wrote else 0.0)

    async def _safe(self, writer: Any, *args: Any) -> int:
        """Run one write; a malformed message is logged and skipped - it must never stop the ledger."""
        try:
            await writer(*args)
            return 1
        except Exception:
            logger.exception("Ledger write failed in %s for %s", getattr(writer, "__name__", writer), str(args[-1])[:300])
            return 0

    def _collect_trades(self) -> None:
        self._tick_last, records, _ = self.bus.ticks.read_since(self._tick_last, max_records=8192)
        for rec in records:
            tick = read_tick(rec)
            if not tick.is_trade:
                continue
            self._trade_rows.append((
                str(Pubkey.from_bytes(tick.mint)), tick.slot, tick.ts_ns // 1_000_000_000, str(Pubkey.from_bytes(tick.trader)),
                int(tick.is_buy), tick.sol_amount, tick.token_amount, tick.state.virtual_sol_reserves,
                tick.state.virtual_token_reserves, tick.state.real_sol_reserves, tick.state.real_token_reserves,
            ))

    async def _write_position(self, p: dict[str, Any]) -> None:
        closed = bool(p.get("closed"))
        spend = int(p.get("spend") or 0)
        net = p.get("net_pnl")
        frozen = await self._frozen_at(str(p["bot_id"]))
        oos = int(frozen is not None and int(p.get("opened_ts_ms") or 0) >= frozen * 1000)
        await self.conn.execute(
            """INSERT INTO positions_ledger (
                position_id, bot_id, execution_mode, venue, strategy_type, mint_or_symbol, status, entry_signal_ts_ms,
                entry_spend_lamports, entry_tokens, entry_sim_rtt_ms, entry_sim_units, entry_sim_err, entry_landing_delay_ms,
                entry_landing_tokens, entry_protocol_fee, entry_creator_fee, entry_tx_fee_lamports, entry_tip_lamports,
                entry_rent_lamports, tokens_remaining, high_water_mark_lamports, exit_signal_ts_ms, exit_reason,
                exit_proceeds_lamports, exit_protocol_fee, exit_creator_fee, exit_tx_fee_lamports, exit_tip_lamports,
                exit_rent_refund_lamports, net_realized_pnl_lamports, net_realized_roi_pct, is_out_of_sample, closed_ts_ms,
                token_program, entry_progress, sim_mode, realized_lamports, entry_holders_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(position_id) DO UPDATE SET
                status=excluded.status, tokens_remaining=excluded.tokens_remaining, high_water_mark_lamports=excluded.high_water_mark_lamports,
                exit_signal_ts_ms=excluded.exit_signal_ts_ms, exit_reason=excluded.exit_reason, exit_proceeds_lamports=excluded.exit_proceeds_lamports,
                exit_protocol_fee=excluded.exit_protocol_fee, exit_creator_fee=excluded.exit_creator_fee, exit_tx_fee_lamports=excluded.exit_tx_fee_lamports,
                exit_tip_lamports=excluded.exit_tip_lamports, exit_rent_refund_lamports=excluded.exit_rent_refund_lamports,
                net_realized_pnl_lamports=excluded.net_realized_pnl_lamports, net_realized_roi_pct=excluded.net_realized_roi_pct,
                closed_ts_ms=excluded.closed_ts_ms, realized_lamports=excluded.realized_lamports""",
            (
                p["position_id"], p["bot_id"], p["mode"], p["venue"], p["strategy"], p["mint"], p["status"], int(p.get("signal_ts_ms") or 0),
                spend, int(p.get("tokens_initial") or 0), p.get("rtt_ms"), p.get("units"), p.get("err") or None, p.get("landing_ms"),
                p.get("landing_tokens"), int(p.get("e_pf") or 0), int(p.get("e_cf") or 0), int(p.get("e_tx") or 0), int(p.get("e_tip") or 0),
                int(p.get("rent") or 0), int(p.get("tokens_remaining") or 0), p.get("hwm"), p.get("exit_signal_ts_ms") or None, p.get("exit_reason") or None,
                int(p.get("realized") or 0), int(p.get("x_pf") or 0), int(p.get("x_cf") or 0), int(p.get("x_tx") or 0), int(p.get("x_tip") or 0),
                int(p.get("x_rent") or 0), int(net or 0), (100.0 * int(net or 0) / spend) if closed and spend else 0.0, oos,
                p.get("closed_ts_ms"), p.get("token_program"), p.get("entry_progress"), p.get("sim_mode"), int(p.get("realized") or 0),
                orjson.dumps(p["holders"]).decode() if p.get("holders") else None,
            ),
        )
        if closed:
            self._dirty_bots.add(str(p["bot_id"]))
            if int(p.get("closed_ts_ms") or 0) >= self._started_ms - 60_000 and p.get("status") != "REVERTED_ENTRY":
                self.training.on_closed_trade(str(p["bot_id"]), int(net or 0), spend, str(p.get("strategy") or ""))  # a big loss sends the bot to training

    async def _write_fill(self, f: dict[str, Any]) -> None:
        await self.conn.execute(
            "INSERT OR IGNORE INTO position_fills (fill_uid, position_id, ts_ms, side, tokens, lamports, reason, sim_mode, reverted, mint, error, dropped) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (f["fill_id"], f["position_id"], f["ts_ms"], f["side"], int(f.get("tokens") or 0), int(f.get("lamports") or 0), f.get("reason"),
             f.get("sim_mode"), int(bool(f.get("reverted"))), f.get("mint"), f.get("error") or None, int(bool(f.get("dropped")))),
        )
        error = str(f.get("error") or "")
        await self.conn.execute(
            "INSERT OR IGNORE INTO sim_events (sim_uid, ts_ms, kind, mode, mint, slot, err, error_name, units_consumed, rtt_ms, tokens, lamports) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (f["fill_id"], f["ts_ms"], str(f["side"]).lower(), f.get("sim_mode"), f.get("mint") or "", f.get("slot"), error or None,
             error.split("[")[-1].rstrip("]") if "[" in error else None, f.get("units"), f.get("rtt_ms"), int(f.get("tokens") or 0), int(f.get("lamports") or 0)),
        )

    async def _write_event(self, kind: Any, b: dict[str, Any]) -> None:
        now = int(time.time())
        if kind == MsgKind.NEW_TOKEN:
            await self.conn.execute(
                "INSERT INTO token_audit_cache (mint_address, symbol, name, metadata_uri, creator_address, deployer_address, creation_ts, "
                "dev_initial_buy_tokens, is_mayhem, quote_mint, last_updated_ts) VALUES (?,?,?,?,?,?,?,?,?,'',?) "
                "ON CONFLICT(mint_address) DO UPDATE SET symbol = COALESCE(token_audit_cache.symbol, excluded.symbol), "
                "name = COALESCE(token_audit_cache.name, excluded.name)",
                (b["mint"], b.get("symbol"), b.get("name"), b.get("uri"), b.get("creator") or None, b.get("creator") or None, int(b.get("created_ts") or now),
                 int(b.get("dev_buy") or 0), int(bool(b.get("mayhem"))), now),
            )
        elif kind == MsgKind.AUDIT:
            await self.conn.execute(
                "INSERT INTO token_audit_cache (mint_address, last_updated_ts) VALUES (?, ?) ON CONFLICT(mint_address) DO NOTHING", (b["mint"], now)
            )
            await self.conn.execute(
                """UPDATE token_audit_cache SET token_program=?, mint_auth_revoked=?, freeze_auth_revoked=?, dangerous_extensions=?,
                   top10_holder_pct=?, dev_holder_pct=?, slot0_bundler_pct=?, creation_slot=?, deployer_parent_address=?, image_hash=?,
                   twitter_url=?, deployer_rugs_72h=?, last_updated_ts=? WHERE mint_address=?""",
                (b.get("token_program"), _flag(b.get("authorities_revoked")), _flag(b.get("authorities_revoked")),
                 ",".join(list(b.get("critical_extensions") or []) + list(b.get("suspicious_extensions") or [])) or None,
                 b.get("top10_pct"), b.get("dev_pct"), b.get("bundler_pct"), b.get("creation_slot"), b.get("creator_funder") or None,
                 b.get("image_cid") or None, b.get("x_handle") or None, b.get("creator_launches_72h"), now, b["mint"]),
            )
        elif kind == MsgKind.MIGRATION:
            await self.conn.execute(
                "UPDATE token_audit_cache SET graduated_to_dex=1, graduation_ts=COALESCE(graduation_ts, ?), outcome_label=COALESCE(outcome_label,'graduated'), "
                "last_updated_ts=? WHERE mint_address=?",
                (now, now, b["mint"]),
            )
        elif kind == MsgKind.GRAD_SAMPLE:
            await self.conn.execute(
                "INSERT OR IGNORE INTO grad_samples (mint, grad_ts, t_rel, ts, slot, base_reserve, quote_reserve) VALUES (?,?,?,?,?,?,?)",
                (b["mint"], b.get("grad_ts"), int(b.get("t_rel") or 0), b.get("ts"), b.get("slot"), int(b.get("base") or 0), int(b.get("quote") or 0)),
            )
        elif kind == MsgKind.GRAD_FACTS:
            await self.conn.execute("INSERT OR IGNORE INTO grad_facts (mint, ts, facts) VALUES (?,?,?)", (b["mint"], b["ts"], orjson.dumps({k: v for k, v in b.items() if k not in ("mint", "ts")}).decode()))
        elif kind == MsgKind.TESTED_SALE:
            await self.conn.execute("INSERT OR IGNORE INTO tested_sales (mint, user_address, slot, ts, pct, progress) VALUES (?,?,?,?,?,?)",
                                    (b["mint"], b["wallet"], b["slot"], b["ts"], b["pct"], b.get("progress")))
        elif kind == MsgKind.MASS_DUMP:
            await self.conn.execute("INSERT OR IGNORE INTO mass_dumps (mint, part, ts, slot, progress, wallets) VALUES (?,?,?,?,?,?)",
                                    (b["mint"], int(b["part"]), b["ts"], b.get("slot"), b.get("progress"), b["wallets"]))
        elif kind == MsgKind.LAUNCH_RIDE:
            await self.conn.execute("INSERT OR IGNORE INTO launch_rides (mint, ts, sol, pct) VALUES (?,?,?,?)", (b["mint"], b["ts"], b["sol"], b["pct"]))
        elif kind == MsgKind.DEX_SNAPSHOT and b.get("tier") == "MIGRATED":
            # the price path after graduation: the data for "when to bow out" (BOOST buys, early-buyer dumps)
            await self.conn.execute(
                "INSERT OR IGNORE INTO dex_snapshots (mint, ts, dex, price_sol, mcap_usd, liquidity_usd, buys_5m, sells_5m, change_5m, pair_created_ms) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (b["mint"], time.time(), b.get("dex"), b.get("price_native"), b.get("mcap_usd"), b.get("liq"), b.get("b5"), b.get("s5"), b.get("c5"),
                 b.get("pair_created_ms")),
            )

    async def _write_council(self, s: dict[str, Any]) -> None:
        votes = s.get("council")
        if not votes or not s.get("mint"):
            return
        await self.conn.execute("INSERT INTO council_votes (ts, mint, progress, votes_json, decisions_json) VALUES (?,?,?,?,?)",
                                (float(s.get("ts") or time.time()), s["mint"], s.get("progress"), orjson.dumps(votes).decode(), "{}"))

    async def _write_signal(self, s: dict[str, Any]) -> None:
        await self._write_council(s)
        await self.conn.execute(
            "INSERT INTO signals (ts_ms, mint, strategy_type, side, reason, bot_mask, score, features_json) VALUES (?,?,?,?,?,?,?,?)",
            (int(float(s.get("ts", time.time())) * 1000), s.get("mint"), s.get("strategy"), "BUY", s.get("reason"), 0, s.get("score"),
             orjson.dumps({"bots": s.get("bots"), "progress": s.get("progress"), "p_rug": s.get("p_rug"), "detail": s.get("detail")}).decode()),
        )

    async def _write_snapshot(self, s: dict[str, Any]) -> None:
        await self.conn.execute(
            "INSERT OR IGNORE INTO feature_snapshots (mint, ts_ms, progress_pct, features_json, label) VALUES (?, ?, ?, ?, NULL)",
            (s["mint"], int(float(s["ts"]) * 1000), s.get("progress"),
             orjson.dumps({"price": s.get("price"), "p_rug": s.get("p_rug"), "audited": s.get("audited"), "risks": s.get("risks")}).decode()),
        )

    async def _write_alert(self, ts_ns: int, a: dict[str, Any]) -> None:
        await self.conn.execute(
            "INSERT INTO alerts (ts_ms, source, title, detail) VALUES (?, ?, ?, ?)",
            (ts_ns // 1_000_000, str(a.get("source", a.get("bot_id", "bot")))[:40], str(a.get("title", "alert"))[:200],
             orjson.dumps({k: v for k, v in a.items() if k != "title"}, default=str).decode()[:2000]),
        )

    # ------------------------------------------------------------------ rug-model learning

    async def label_outcomes(self) -> int:
        """Label snapshots older than 2 h: 'rug' if price fell >= 60% after the snapshot, else 'graduated' or 'held'."""
        if self.rpc is None:
            return 0
        cutoff_ms = int((time.time() - 2 * 3600) * 1000)
        async with self.conn.execute(
            "SELECT mint, ts_ms, features_json FROM feature_snapshots WHERE label IS NULL AND ts_ms < ? ORDER BY ts_ms LIMIT 200", (cutoff_ms,)
        ) as cur:
            rows = await cur.fetchall()
        if not rows:
            return 0
        mints = [Pubkey.from_string(r[0]) for r in rows]
        _, accounts = await self.rpc.get_multiple_accounts([bonding_curve_pda(m) for m in mints], subsystem="misc")
        labelled = 0
        for (mint, ts_ms, features_json), mint_key, account in zip(rows, mints, accounts, strict=True):
            snap_price = float(orjson.loads(features_json).get("price") or 0.0)
            async with self.conn.execute(
                "SELECT MIN(CAST(v_sol AS REAL) / v_tok) FROM trades WHERE mint = ? AND ts BETWEEN ? AND ? AND v_tok > 0",
                (mint, ts_ms // 1000, ts_ms // 1000 + 2 * 3600),
            ) as cur:
                low = (await cur.fetchone())[0]
            low_price = float(low) * 1_000_000 if low else None  # lamports per whole token, like the snapshot
            label = "unknown"
            if account is not None and snap_price > 0:
                curve = BondingCurveAccount.decode(bonding_curve_pda(mint_key), account.data).curve
                now_price = spot_price_lamports_per_token(curve) if not curve.complete else snap_price
                worst = min(p for p in (now_price, low_price) if p is not None)
                if worst <= 0.4 * snap_price:
                    label = "rug"
                elif curve.complete:
                    label = "graduated"
                else:
                    label = "held"
            await self.conn.execute("UPDATE feature_snapshots SET label = ? WHERE mint = ? AND ts_ms = ?", (label, mint, ts_ms))
            labelled += 1
        await self.conn.commit()
        self.status["last_label_ts"] = time.time()
        return labelled

    async def refit_rug_model(self) -> str:
        """Refit on our own labelled outcomes; keep it only if it beats the current model on held-out data."""
        async with self.conn.execute("SELECT features_json, label FROM feature_snapshots WHERE label IN ('rug', 'graduated', 'held')") as cur:
            rows = await cur.fetchall()
        data = [(orjson.loads(f).get("risks") or {}, 1 if label == "rug" else 0) for f, label in rows]
        data = [(r, y) for r, y in data if r]
        positives = sum(y for _, y in data)
        if len(data) < 150 or positives < 25 or len(data) - positives < 25:
            return f"waiting for data ({len(data)} labelled, {positives} rugs)"
        random.Random(13).shuffle(data)
        split = int(len(data) * 0.8)
        train, test = data[:split], data[split:]
        candidate = fit_logistic([r for r, _ in train], [y for _, y in train])
        current = RugModel.load(RUG_MODEL_PATH)

        def log_loss(model: RugModel) -> float:
            eps = 1e-6
            return -sum(y * math.log(max(eps, model.probability(r))) + (1 - y) * math.log(max(eps, 1 - model.probability(r))) for r, y in test) / len(test)

        old, new = log_loss(current), log_loss(candidate)
        if new < old:
            candidate.source = f"fitted on {len(train)} outcomes ({_utc_date()})"
            candidate.save(RUG_MODEL_PATH)
            self.status["model"] = candidate.source
            self._announce_genomes("rug model refitted")
            verdict = f"new rug model kept (held-out log loss {old:.3f} -> {new:.3f})"
        else:
            verdict = f"refit rejected (held-out log loss {old:.3f} -> {new:.3f})"
        logger.info(verdict)
        self.status["last_refit"] = verdict
        return verdict

    async def backup_db(self, keep: int = 7) -> None:
        backups = DATA_DIR / "backups"
        backups.mkdir(parents=True, exist_ok=True)
        target = backups / f"trench-{_utc_date()}.sqlite3"
        if target.exists():
            return
        await self.conn.commit()
        await asyncio.to_thread(_copy_database, Path(self.settings.db_path), target)
        for old in sorted(backups.glob("trench-*.sqlite3"))[:-keep]:
            old.unlink(missing_ok=True)
        self.status["last_backup"] = target.name

    async def _label_loop(self) -> None:
        while True:
            await asyncio.sleep(1800)
            try:
                count = await self.label_outcomes()
                if count:
                    logger.info("Labelled %d coin outcomes for the rug model", count)
                await self.prune_decisions()
            except Exception:
                logger.exception("Outcome labelling failed")

    async def _status_loop(self) -> None:
        while True:
            try:
                async with self.conn.execute("SELECT label, COUNT(*) FROM feature_snapshots GROUP BY label") as cur:
                    counts = {str(k): int(v) for k, v in await cur.fetchall()}
                write_status("trainer", {**self.status, "snapshots": counts, "last_evolution_day": await self._kv_get("last_evolution_day")})
            except Exception:
                logger.debug("trainer status write failed", exc_info=True)
            await asyncio.sleep(10)

    async def _write_decision(self, source: str, d: dict[str, Any]) -> None:
        title = str(d.get("title") or d.get("key") or d.get("kind") or "decision")[:160]
        body = {k: v for k, v in d.items() if k not in ("mint", "bot_id", "ts", "title", "kind")}
        await self.conn.execute(
            "INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
            (int(float(d.get("ts") or time.time()) * 1000), source, str(d.get("kind") or "check"), d.get("mint"), d.get("bot_id"), title, orjson.dumps(body).decode()),
        )

    async def prune_decisions(self, keep_hours: float = 48.0) -> None:
        await self.conn.execute("DELETE FROM decisions WHERE ts_ms < ?", (int((time.time() - keep_hours * 3600) * 1000),))
        await self.conn.commit()

    async def _write_ai(self, a: dict[str, Any]) -> None:
        await self.conn.execute(
            "INSERT INTO ai_calls (ts_ms, tier, model, mint, latency_ms, tokens_in, tokens_out, cost_usd, ok, result_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (int(time.time() * 1000), a.get("tier"), a.get("model"), a.get("mint"), a.get("latency_ms"), a.get("tokens_in"), a.get("tokens_out"),
             a.get("cost_usd"), int(bool(a.get("ok", True))), orjson.dumps(a.get("result") or {}).decode()),
        )
        if a.get("mint") and a.get("score") is not None:
            await self.conn.execute(
                "UPDATE token_audit_cache SET ai_viral_score=?, ai_narrative_category=? WHERE mint_address=?",
                (a.get("score"), (a.get("result") or {}).get("narrative_category"), a["mint"]),
            )

    async def _write_counters(self) -> None:
        day = _utc_date()
        for column in CREDIT_COLUMNS:
            await self.conn.execute(
                "INSERT INTO credit_ledger (day, subsystem, credits, ws_bytes) VALUES (?, ?, ?, 0) "
                "ON CONFLICT(day, subsystem) DO UPDATE SET credits=excluded.credits",
                (day, column.removeprefix("credits_"), self.bus.counters.total(column)),
            )
        await self.conn.execute(
            "INSERT INTO credit_ledger (day, subsystem, credits, ws_bytes) VALUES (?, 'ws_bytes', 0, ?) "
            "ON CONFLICT(day, subsystem) DO UPDATE SET ws_bytes=excluded.ws_bytes",
            (day, int(self.bus.counters.total("ws_bytes"))),
        )
        for service, column, unit in (("xai", "xai_usd", "usd"), ("groq", "groq_usd", "usd"), ("pumpportal", "pumpportal_lamports", "sol")):
            value = self.bus.counters.total(column)
            await self.conn.execute(
                "INSERT INTO spend_ledger (day, service, usd, sol_lamports, units) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(day, service) DO UPDATE SET usd=excluded.usd, sol_lamports=excluded.sol_lamports, units=excluded.units",
                (day, service, value if unit == "usd" else 0.0, int(value) if unit == "sol" else 0,
                 int(self.bus.counters.total("pumpportal_msgs")) if service == "pumpportal" else 0),
            )
        await self.conn.commit()

    async def _frozen_at(self, bot_id: str) -> int | None:
        async with self.conn.execute("SELECT frozen_at_ts FROM bot_genomes WHERE bot_id = ?", (bot_id,)) as cur:
            row = await cur.fetchone()
        return int(row[0]) if row and row[0] is not None else None

    # ------------------------------------------------------------------ metrics & out-of-sample gate

    async def _records(self, bot_id: str, *, since_ms: int | None = None) -> list[TradeRecord]:
        sql = ("SELECT net_realized_pnl_lamports, entry_spend_lamports, closed_ts_ms, status FROM positions_ledger "
               f"WHERE bot_id = ? AND status IN ({','.join('?' * len(_CLOSED))}) AND {not_arena()}")  # the rules' record, not the match AI's
        params: list[Any] = [bot_id, *_CLOSED]
        if since_ms is not None:
            sql += " AND entry_signal_ts_ms >= ?"
            params.append(since_ms)
        async with self.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [TradeRecord(int(r[0] or 0), int(r[1] or 0), int(r[2] or 0), r[3] == "REVERTED_ENTRY") for r in rows]

    async def refresh_bot(self, bot_id: str) -> None:
        records = await self._records(bot_id)
        metrics = compute_metrics(records, self.bankroll)
        frozen = await self._frozen_at(bot_id)
        oos_fields: tuple[Any, ...] = (0, 0.0, 0.0, 0.0, 0.0, 0, 0)
        if frozen is not None:
            verdict = evaluate_live_gate(
                await self._records(bot_id, since_ms=frozen * 1000), self.bankroll, self.gate, oos_hours=(time.time() - frozen) / 3600.0
            )
            oos = verdict.oos
            oos_fields = (oos.trades, oos.profit_factor, verdict.pf_lower_95, oos.revert_rate, oos.max_drawdown_pct, int(oos.expectancy_lamports), int(verdict.eligible))
            async with self.conn.execute("SELECT eligible_for_live FROM bot_genomes WHERE bot_id = ?", (bot_id,)) as cur:
                was = (await cur.fetchone() or (0,))[0]
            if verdict.eligible and not was:
                logger.warning("GATE PASSED: %s is eligible (PF %.2f, lb95 %.2f, %d OOS trades).",
                               bot_id, oos.profit_factor, verdict.pf_lower_95, oos.trades)
                publish(self.bus.commands["trainer"], MsgKind.ALERT, {"title": "Gate passed", "bot_id": bot_id, "pf": oos.profit_factor})
        await self.conn.execute(
            """UPDATE bot_genomes SET total_trades=?, winning_trades=?, reverted_simulations=?, gross_profit_lamports=?, gross_loss_lamports=?,
               net_pnl_lamports=?, profit_factor=?, max_drawdown_pct=?, sharpe_ratio=?, oos_trades=?, oos_profit_factor=?, oos_pf_lower_95=?,
               oos_revert_rate=?, oos_max_drawdown_pct=?, oos_expectancy_lamports=?, eligible_for_live=?, updated_ts=? WHERE bot_id=?""",
            (metrics.trades, metrics.wins, metrics.reverted, metrics.gross_profit, metrics.gross_loss, metrics.net, metrics.profit_factor,
             metrics.max_drawdown_pct, metrics.sharpe, *oos_fields, int(time.time()), bot_id),
        )

    async def _metrics_loop(self) -> None:
        async with self.conn.execute("SELECT bot_id FROM bot_genomes WHERE is_alive = 1") as cur:
            self._dirty_bots |= {r[0] for r in await cur.fetchall()}  # every record once at start (the rules for counting may have changed)
        while True:
            await asyncio.sleep(5.0)
            dirty, self._dirty_bots = self._dirty_bots, set()
            for bot_id in dirty:
                try:
                    await self.refresh_bot(bot_id)
                except Exception:
                    logger.exception("Metrics refresh failed for %s", bot_id)
            if dirty:
                await self.conn.commit()

    # ------------------------------------------------------------------ evolution

    async def _kv_get(self, key: str) -> str | None:
        async with self.conn.execute("SELECT value FROM kv_state WHERE key = ?", (key,)) as cur:
            row = await cur.fetchone()
        return row[0] if row else None

    async def _kv_set(self, key: str, value: str) -> None:
        await self.conn.execute("INSERT INTO kv_state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    async def evolve_now(self) -> dict[str, Any]:
        async with self.conn.execute("SELECT bot_id, strategy_type, generation, params_json, frozen_at_ts FROM bot_genomes WHERE is_alive = 1") as cur:
            rows = await cur.fetchall()
        population = []
        for row in rows:
            metrics = compute_metrics(await self._records(row[0]), self.bankroll)
            population.append(GenomeState(row[0], slot_of(row[0]), row[1], int(row[2]), orjson.loads(row[3]), metrics))
        from trainer.paper_ledger import read_paper_ledger

        drainers = [b for b, e in read_paper_ledger()["bots"].items() if (e.get("benched") or {}).get("kind") == "drainer"]
        async with self.conn.execute("SELECT DISTINCT bot_id FROM rule_changes WHERE ts_ms >= ?", (int((time.time() - 86_400) * 1000),)) as cur:
            protect = [r[0] for r in await cur.fetchall()]  # new rules get a day of live trades before the record can cull them
        result = evolve(population, min_trades=self.min_trades, drainers=drainers, protect=protect)
        now = int(time.time())
        for bot_id in result.elites:
            await self.conn.execute("UPDATE bot_genomes SET frozen_at_ts = COALESCE(frozen_at_ts, ?) WHERE bot_id = ?", (now, bot_id))
        for bot_id in result.culled:
            await self.conn.execute("UPDATE bot_genomes SET is_alive = 0, updated_ts = ? WHERE bot_id = ?", (now, bot_id))
        for child in result.children:
            bot_id = f"Bot_{child['slot']:02d}_g{child['generation']}"
            params_json = orjson.dumps(child["params"]).decode()
            await self.conn.execute(
                "INSERT OR REPLACE INTO bot_genomes (bot_id, generation, parent_a, parent_b, strategy_type, params_json, updated_ts) VALUES (?,?,?,?,?,?,?)",
                (bot_id, child["generation"], child["parent_a"], child["parent_b"], child["strategy"], params_json, now),
            )
            await self.conn.execute(
                "INSERT OR REPLACE INTO genome_history (generation, bot_id, params_json, metrics_json, ts) VALUES (?,?,?,?,?)",
                (child["generation"], bot_id, params_json, orjson.dumps({"origin": child["origin"], "replaces": child["replaces"]}).decode(), now),
            )
        await self.conn.commit()
        summary = {"elites": list(result.elites), "culled": list(result.culled), "children": len(result.children)}
        if result.culled or result.elites:
            self._announce_genomes(f"evolution: {summary}")
        logger.info("Evolution step: %s", summary)
        return summary

    async def _throw_away(self, table: str, before: int, at_once: int = 20_000) -> int:
        """In small bites: a day of the whole market is a million rows, and nobody else can write to the database meanwhile."""
        gone = 0
        while True:
            cur = await self.conn.execute(f"DELETE FROM {table} WHERE rowid IN (SELECT rowid FROM {table} WHERE ts < ? LIMIT ?)", (before, at_once))
            await self.conn.commit()
            gone += cur.rowcount
            if cur.rowcount < at_once:
                return gone
            await asyncio.sleep(0.05)

    async def _nightly_loop(self) -> None:
        while True:
            await asyncio.sleep(60)
            now = datetime.now(tz=timezone.utc)
            today = now.strftime("%Y-%m-%d")
            if self.arena.active:
                continue  # never breed or cull bots in the middle of a match
            if now.hour >= self.evolve_hour_utc and await self._kv_get("last_evolution_day") != today:
                try:
                    summary = await self.evolve_now()
                    self.status["last_evolution"] = summary
                    for table, days in (("trades", 7), ("tested_sales", 7), ("mass_dumps", 9), ("launch_rides", 30), ("grad_samples", 60), ("grad_facts", 60)):
                        await self._throw_away(table, int(time.time()) - days * 86_400)
                    await self.refit_rug_model()
                    await self.backup_db()
                except Exception:
                    logger.exception("Nightly maintenance failed")
                finally:
                    await self._kv_set("last_evolution_day", today)
                    await self.conn.commit()

    @staticmethod
    def _pilot_rules() -> list[dict[str, Any]]:
        """Four bots that do what the AI says: like it was trained, two that only take the best coins (the training says where the best 6% and 3% begin), and
        one that stays longer."""
        try:
            pickier = {k: float(v["extra"]) for k, v in Pilot.load().meta["pickier"].items()}
        except (OSError, KeyError, ValueError, TypeError):
            pickier = {}
        best = max(1.0, pickier.get("3%", 2.0))
        return [{}, {"extra_edge": round(max(pickier.get("6%", 0.0), best / 2), 2)}, {"extra_edge": best}, {"hold_s": 45}]

    async def _pilots(self) -> None:
        """The copiers and scouts that traded least get a new job: they trade what the AI says (strategies/pilot.py)."""
        if await self._kv_get("pilots_v1"):
            return
        from strategies.params import default_params
        from trainer.paper_ledger import reset_bot_portion

        async with self.conn.execute(
            "SELECT g.bot_id, g.strategy_type, g.params_json FROM bot_genomes g WHERE g.is_alive = 1 AND g.strategy_type IN ('wallet_convergence', 'social_scout', 'second_leg', 'cex_momentum') "
            "ORDER BY (SELECT COUNT(*) FROM positions_ledger p WHERE p.bot_id = g.bot_id), g.bot_id DESC LIMIT ?", (len(wanted := self._pilot_rules()),)
        ) as cur:
            rows = await cur.fetchall()
        changed, now = [], int(time.time())
        for (bot_id, strategy, params_json), rules in zip(rows, wanted, strict=False):
            new = clamp_params("pilot", {**default_params("pilot"), **rules})
            await self.conn.execute("UPDATE bot_genomes SET strategy_type = 'pilot', params_json = ?, updated_ts = ?, frozen_at_ts = NULL WHERE bot_id = ?", (orjson.dumps(new).decode(), now, bot_id))
            await self.conn.execute(
                "INSERT INTO rule_changes (ts_ms, bot_id, source, session_id, old_json, new_json, evidence_json) VALUES (?,?,?,?,?,?,?)",
                (now * 1000, bot_id, "trial:pilot", None, params_json, orjson.dumps(new).decode(), orjson.dumps({"verdict": f"was {strategy} and hardly ever traded; now the AI decides for it"}).decode()))
            reset_bot_portion(bot_id, "AI pilot: fresh portion")
            changed.append(bot_id)
        await self._kv_set("pilots_v1", str(now))
        if changed:
            await self._note("trainer", f"{', '.join(changed)} became AI pilots: the crash radar's network and the pilot (pilot/) look at every coin twice a second, and they buy when it says that buying pays. "
                             "They bet small until that is proven.", {"bots": changed})
        await self.conn.commit()
        self._announce_genomes("AI pilots created")

    async def _note(self, source: str, title: str, body: dict[str, Any]) -> None:
        await self.conn.execute("INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)", (int(time.time() * 1000), source, "action", None, None, title, orjson.dumps(body).decode()))
        await self.conn.commit()

    async def _pilot_loop(self) -> None:
        """The AI pilot compares its promises with its paper trades, and learns again from all coins that were heard, in its own slow process."""
        while True:
            await asyncio.sleep(1500)
            try:
                self.status["pilot"] = {**self.status.get("pilot", {}), "reality": await asyncio.to_thread(pilot_reality.update, Path(self.settings.db_path), RADAR_HOME)}
                if self.arena.active or not quick.load()["radar_learns"] or await asyncio.to_thread(pilot_grow.new_coins, RADAR_HOME) < pilot_grow.MIN_NEW:
                    continue
                before = pilot_grow.history(RADAR_HOME)[-1:]
                job = await asyncio.create_subprocess_exec(sys.executable, "-m", "pilot.grow", "--parent", str(os.getpid()), cwd=str(PROJECT_ROOT), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                code = await job.wait()
                rounds = pilot_grow.history(RADAR_HOME)
                if code or rounds[-1:] == before:
                    logger.warning("AI pilot: training ended without a result (code %s) %s", code, pilot_grow.stumbled(RADAR_HOME))
                    continue
                self.status["pilot"]["round"] = rounds[-1]
                logger.info("%s", pilot_grow.tell(rounds[-1]))
                await self._note("trainer", pilot_grow.tell(rounds[-1]), rounds[-1])
            except Exception:
                logger.exception("AI pilot: learning failed")

    async def _radar_loop(self) -> None:
        """The crash radar trains itself on the coins the bot has watched, in its own slow process, as soon as enough of them crashed."""
        while True:
            await asyncio.sleep(1200)
            try:
                if self.arena.active or not quick.load()["radar_learns"] or await asyncio.to_thread(new_crashes, RADAR_HOME) < MIN_NEW:
                    continue
                before = history(RADAR_HOME)[-1:]
                job = await asyncio.create_subprocess_exec(sys.executable, "-m", "radar.grow", "--parent", str(os.getpid()), cwd=str(PROJECT_ROOT), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                code = await job.wait()
                rounds = history(RADAR_HOME)
                if code or rounds[-1:] == before:  # (not by counting: the history keeps only the last 500)
                    logger.warning("Crash radar: training ended without a result (code %s) %s", code, trouble(RADAR_HOME))
                    continue
                await self._tell_radar(rounds[-1])
            except Exception:
                logger.exception("Crash radar training failed")

    async def _tell_radar(self, r: dict[str, Any]) -> None:
        title = f"The crash radar {'learned something new' if r['used'] else 'trained, but the old model stays'}: {r['old']:.3f} to {r['new']:.3f} on the newest {r['tested_on']} crashes, and it warns of {r['caught'][1]:.0%} of them instead of {r['caught'][0]:.0%}"
        logger.info("%s", title)
        self.status["radar"] = r
        await self.conn.execute("INSERT INTO decisions (ts_ms, source, kind, mint, bot_id, title, body_json) VALUES (?,?,?,?,?,?,?)",
                                (int(time.time() * 1000), "trainer", "action", None, None, title, orjson.dumps(r).decode()))
        await self.conn.commit()

    # ------------------------------------------------------------------ smart-wallet harvest

    async def harvest_now(self) -> int:
        now = int(time.time())
        scores = await self.training._in_pool(harvest, str(self.settings.db_path), now - 48 * 3600)
        for s in scores[:400]:
            await self.conn.execute(
                """INSERT INTO tracked_wallets (wallet_address, label, discovery_source, first_seen_ts, total_observed_trades, follower_2s_win_rate,
                   follower_2s_avg_roi_pct, median_hold_seconds, early_dump_count, is_blacklisted, blacklist_reason, last_updated_ts)
                   VALUES (?, ?, 'auto_harvester', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(wallet_address) DO UPDATE SET total_observed_trades=excluded.total_observed_trades,
                   follower_2s_win_rate=excluded.follower_2s_win_rate, follower_2s_avg_roi_pct=excluded.follower_2s_avg_roi_pct,
                   median_hold_seconds=excluded.median_hold_seconds, early_dump_count=excluded.early_dump_count,
                   is_blacklisted=MAX(tracked_wallets.is_blacklisted, excluded.is_blacklisted), blacklist_reason=excluded.blacklist_reason,
                   last_updated_ts=excluded.last_updated_ts""",
                (s.wallet, f"5x:{s.five_x_hits}", now, s.round_trips, s.follower_win_rate, s.follower_avg_roi_pct, s.median_hold_s,
                 s.early_dumps, int(s.blacklisted), s.reason or None, now),
            )
        await self.conn.commit()
        # the market only flags these wallets' trades (no paid stream), so a long list costs nothing; the bots' own
        # win-rate and hold-time rules still decide which of them count
        good = [s.wallet for s in scores if not s.blacklisted and s.follower_avg_roi_pct > 0 and s.follower_win_rate >= 0.45][:600]
        async with self.conn.execute(
            "SELECT wallet_address FROM tracked_wallets WHERE is_blacklisted = 0 AND discovery_source = 'cabalspy' "
            "ORDER BY COALESCE(external_pnl_sol, 0) DESC LIMIT 400"
        ) as cur:
            imported = [r[0] for r in await cur.fetchall()]
        tracked = list(dict.fromkeys(good + imported))
        if tracked:
            self._publish_wallets(tracked)
            self._announce_genomes(f"{len(good)} harvested and {len(imported)} imported wallets tracked")
        self.status["tracked_wallets"] = len(tracked)
        return len(scores)

    def _publish_wallets(self, wallets: list[str], chunk: int = 30) -> None:
        """TRACK_WALLETS in pieces: one ring message holds ~2 KB, about 40 addresses; the first piece replaces the list."""
        for i in range(0, len(wallets), chunk):
            publish(self.bus.commands["trainer"], MsgKind.TRACK_WALLETS, {"wallets": wallets[i:i + chunk], "replace": i == 0})

    async def _librarian_loop(self) -> None:
        """The librarian rebuilds the team's shared knowledge every hour (research, the math, best coins, best traders, worst devs,
        the playbook). Like every helper it pauses during a compete match: competitors use the memory as it stood."""
        from trainer import librarian
        from trainer.arena import load_shared, write_vault_note

        await asyncio.sleep(240)
        while True:
            if self.arena.active:
                await asyncio.sleep(60)
                continue
            try:
                info = await self.training._in_pool(librarian.job_build, str(self.settings.db_path))
                write_vault_note(load_shared())
                self.status["knowledge"] = {**info, "ts": time.time()}
                logger.info("Librarian: shared knowledge rebuilt (%s)", info)
            except Exception:
                logger.exception("Librarian failed")
            await asyncio.sleep(3600)

    async def _overview_loop(self) -> None:
        """The daily Overview rule (trainer/overview_rule.py): every 24 h, an Overview that is down any SOL is saved to the history
        and starts from zero; one that is up keeps counting."""
        from trainer import overview_rule

        await asyncio.sleep(120)
        while True:
            try:
                note = await asyncio.to_thread(overview_rule.daily_check, str(self.settings.db_path))
                if note:
                    logger.info(note)
                    self.training._decision(None, note, {"rule": "daily overview"})
            except Exception:
                logger.exception("daily overview check failed")
            await asyncio.sleep(900)

    async def _restore_wallets(self) -> None:
        """After a restart the market tracks no wallets until the next harvest (which also pauses during a match): send the list the
        last harvests stored (the same filters, scored in the last 48 h), so the smart-wallet signals work from the first minute."""
        async with self.conn.execute(
            "SELECT wallet_address FROM tracked_wallets WHERE is_blacklisted = 0 AND ((discovery_source = 'auto_harvester' AND follower_2s_avg_roi_pct > 0 "
            "AND follower_2s_win_rate >= 0.45 AND last_updated_ts >= ?) OR discovery_source = 'cabalspy') "
            "ORDER BY (discovery_source = 'auto_harvester') DESC, follower_2s_avg_roi_pct DESC LIMIT 1000", (int(time.time()) - 48 * 3600,)
        ) as cur:
            wallets = [r[0] for r in await cur.fetchall()]
        if wallets:
            self._publish_wallets(wallets)
            self.status["tracked_wallets"] = len(wallets)
            logger.info("Restored %d tracked wallets from the last harvests", len(wallets))

    async def _harvest_loop(self) -> None:
        await asyncio.sleep(15)
        try:
            await self._restore_wallets()
        except Exception:
            logger.exception("Could not restore the tracked wallets")
        await asyncio.sleep(105)
        while True:
            if self.arena.active:
                await asyncio.sleep(60)
                continue  # compete mode: the wallet tracker pauses
            try:
                scored = await self.harvest_now()
                logger.info("Wallet harvest scored %d wallets", scored)
            except Exception:
                logger.exception("Wallet harvest failed")
            await asyncio.sleep(3600)


def _flag(value: Any) -> int | None:
    return None if value is None else int(bool(value))
