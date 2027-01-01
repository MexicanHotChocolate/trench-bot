"""Offline checks (no network).

Run:  .venv\\Scripts\\python.exe -m tests.offline_checks
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

_failures: list[str] = []
_passed = 0


def section(title: str) -> None:
    print(f"\n== {title}")


def check(label: str, condition: bool) -> None:
    global _passed
    if condition:
        _passed += 1
        print(f"  ok   {label}")
    else:
        _failures.append(label)
        print(f"  FAIL {label}")


def main() -> int:
    section("config")
    from config import ConfigError, load_settings

    s = load_settings({})
    check("defaults load with an empty environment", s.mode == "PAPER")
    check("public RPC used without a Helius key", "api.mainnet-beta" in s.rpc_url)
    try:
        load_settings({"TRENCH_MODE": "LIVE"})
        check("live trading does not exist here: TRENCH_MODE=LIVE is refused", False)
    except ConfigError as exc:
        check("live trading does not exist here: TRENCH_MODE=LIVE is refused", "TRENCH_MODE" in str(exc))
    code = "".join(p.read_text(encoding="utf-8") for d in ("execution", "rpc", "chain", "trainer", "brain", "streams") for p in (Path(__file__).parents[1] / d).glob("*.py"))
    check("no module can broadcast a transaction to the network", "sendTransaction" not in code and "sender_url" not in code)
    try:
        load_settings({"BANKROLL_SOL": "0.5", "MAX_POSITION_SOL": "0.9"})
        check("position larger than bankroll is rejected", False)
    except ConfigError:
        check("position larger than bankroll is rejected", True)
    secret = load_settings({"HELIUS_API_KEY": "abc123"})
    check("secrets never appear in repr", "abc123" not in repr(secret))

    section("chain constants / PDAs")
    from chain.constants import FEE_CONFIG_PDA, GLOBAL_PDA, TOKEN_2022_PROGRAM_ID, associated_token_address
    from solders.pubkey import Pubkey

    check("Global PDA", str(GLOBAL_PDA) == "4wTV1YmiEkRvAtNtsSGPtUrqRYQMe5SKy2uB4Jjaxnjf")
    check("FeeConfig PDA", str(FEE_CONFIG_PDA) == "8Wf5TiAheLUqBrKXeYg2JtAFFMWtKdG2BSFgqUcPVwTt")
    owner, mint = Pubkey.new_unique(), Pubkey.new_unique()
    from chain.constants import TOKEN_PROGRAM_ID

    check("ATA differs by token program", associated_token_address(owner, mint, TOKEN_PROGRAM_ID) != associated_token_address(owner, mint, TOKEN_2022_PROGRAM_ID))

    section("IDL codec")
    from chain.pump_state import pump_codec

    codec = pump_codec()
    data = codec.encode_instruction_data("sell_v3", {"amount": 123, "min_sol_output": 456})
    check("sell_v3 = discriminator + 2 x u64", len(data) == 24 and data[:8] == bytes([28, 146, 222, 119, 38, 196, 105, 213]))
    data = codec.encode_instruction_data("buy_exact_quote_in_v3", {"spendable_quote_in": 1, "min_tokens_out": 2, "partial_fill": [False]})
    check("buy_exact_quote_in_v3 encodes OptionBool", len(data) == 25)
    check("error table maps 6003", codec.error_name(6003) == "TooLittleSolReceived")
    short = bytes(codec.account_disc["BondingCurve"]) + bytes(49)  # legacy 49-byte body
    decoded = codec.decode_account("BondingCurve", short)
    check("short legacy BondingCurve decodes with defaults", decoded["is_mayhem_mode"] is False and decoded["depth"] == 0)

    section("quote engine")
    from math_engine.bonding_curve import (
        CurveState,
        FeeBps,
        graduation_target_sol,
        progress_pct,
        quote_buy_exact_sol_in,
        quote_sell,
        with_held,
    )

    fresh = CurveState(1_073_000_000_000_000, 30_000_000_000, 793_100_000_000_000, 0, 1_000_000_000_000_000)
    fees = FeeBps(protocol=95, creator=30)
    check("fresh curve progress is 0%", abs(progress_pct(fresh)) < 1e-9)
    check("standard graduation target is 85.005 SOL", abs(graduation_target_sol(fresh) - 85.005359) < 1e-3)
    q = quote_buy_exact_sol_in(fresh, 100_000_000, fees)
    check("buy spends at most the budget", 0 < q.total_cost <= 100_000_000)
    check("fees are ~1.25% of curve SOL", abs((q.protocol_fee + q.creator_fee) / q.sol_into_curve - 0.0125) < 1e-4)
    back = quote_sell(q.after, q.tokens_out, fees)
    rt = (100_000_000 - back.net_sol) / 100_000_000 * 100
    check(f"immediate round trip costs ~2.5% ({rt:.3f}%)", 2.4 < rt < 2.6)
    huge = quote_buy_exact_sol_in(fresh, 200 * 10**9, fees)
    check("oversized buy caps at remaining tokens", huge.hit_completion and huge.after.real_token_reserves == 0)

    section("shared memory ring")
    from ipc.shm_ring import TICK_DTYPE, TOKEN_STATE_DTYPE, SegmentSpec, SeqlockRing, TokenStateTable, unique_segment_name

    ring = SeqlockRing(SegmentSpec(unique_segment_name("t"), 8, "tick"), create=True)
    for i in range(1, 21):
        rec = np.zeros((), dtype=TICK_DTYPE)
        rec["v_sol"] = i
        ring.publish(rec)
    last, records, lost = ring.read_since(0)
    check("ring keeps the newest capacity records", last == 20 and len(records) == 8 and lost == 12)
    check("lapped sequence reads as None", ring.read(1) is None and int(ring.read(20)["v_sol"]) == 20)
    ring.close()
    table = TokenStateTable(SegmentSpec(unique_segment_name("s"), 64, "token_state"), n_writers=4, create=True)
    mint_a = bytes(range(32))
    rec = np.zeros((), dtype=TOKEN_STATE_DTYPE)
    rec["mint"] = mint_a
    rec["updated_ns"] = 1
    rec["progress_pct"] = 81.5
    table.upsert(mint_a, rec)
    got = table.get(mint_a)
    check("token table round trip", got is not None and abs(float(got["progress_pct"]) - 81.5) < 1e-9)
    table.close()

    section("database")
    from db.schema import LATEST_VERSION, init_db, open_reader

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "t.sqlite3"
        check("schema migrates to latest", init_db(path) == LATEST_VERSION)
        conn = open_reader(path)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.close()
        check("core tables exist", {"positions_ledger", "bot_genomes", "sim_events", "credit_ledger", "trades"} <= tables)

    section("message bus & counters")
    from ipc.bus import Cursor, MsgKind, publish
    from ipc.shm_counters import SharedCounters
    from ipc.shm_ring import MessageRing

    mring = MessageRing(SegmentSpec(unique_segment_name("m"), 16, "message"), create=True)
    cursor = Cursor(mring)
    publish(mring, MsgKind.SIGNAL, {"mint": "abc", "bots": [["Bot_01", 10.0, 300]], "detail": {"x": 1}})
    got = cursor.poll()
    check("message ring round trip", len(got) == 1 and got[0][0] == MsgKind.SIGNAL and got[0][2]["bots"][0][0] == "Bot_01")
    big = {"mint": "abc", "detail": "x" * 5000}
    publish(mring, MsgKind.SIGNAL, big)
    check("oversized message drops its optional detail", "detail" not in cursor.poll()[0][2])
    mring.close()
    counters = SharedCounters(unique_segment_name("c"), ("a", "b"), create=True)
    counters.add("a", "credits_poll", 3)
    counters.add("b", "credits_poll", 4)
    check("counters sum across process rows", counters.total("credits_poll") == 7 and counters.credits_today() == 7)
    counters.close()

    section("features")
    from math_engine.features import TokenFeatures, coefficient_of_variation, gini

    check("gini of equal values is 0", abs(gini([1.0, 1.0, 1.0, 1.0])) < 1e-9)
    check("gini of one whale is high", gini([100.0, 0.01, 0.01, 0.01, 0.01]) > 0.75)
    check("cv of a perfect timer is 0", coefficient_of_variation([1.0, 1.0, 1.0, 1.0]) == 0.0)
    tf = TokenFeatures(creator=b"\x01" * 32)
    st = fresh
    for i in range(30):
        buyer = bytes([i % 25 + 2]) * 32
        q = quote_buy_exact_sol_in(st, 300_000_000 + i * 7_000_000, fees)
        tf.on_trade(1000.0 + i * (0.5 + (i % 7) * 0.3), buyer, True, q.sol_into_curve, q.tokens_out, q.after, tracked=False)
        st = q.after
    snap = tf.snapshot(1000.0 + 30 * 1.4)
    check("snapshot counts buyers and flows", snap.buys_60 > 0 and snap.unique_buyers_60 >= 20 and snap.net_inflow_30 > 0)
    check("snapshot gini and cv are finite", snap.trade_gini_60 == snap.trade_gini_60 and snap.inter_arrival_cv_60 == snap.inter_arrival_cv_60)
    check("progress velocity positive while buying", snap.velocity_pct_s > 0)
    dev_sell = quote_sell(st, 5 * 10**13, fees)
    tf.on_trade(1050.0, b"\x01" * 32, False, dev_sell.gross_sol, 5 * 10**13, dev_sell.after, tracked=False)
    check("creator selling is tracked", tf.snapshot(1050.0).dev_sold_pct > 4.9)

    section("anti-rug gate")
    from filters.anti_rug_ml import GateThresholds, RugModel, evaluate_gate

    clean_audit = {"authorities_revoked": True, "critical_extensions": [], "top10_pct": 18.0, "dev_pct": 1.0, "bundler_pct": 4.0,
                   "creator_launches_72h": 1, "image_reuse": 0, "handle_reuse": 0}
    good = evaluate_gate(clean_audit, snap, GateThresholds(), RugModel())
    check(f"clean coin passes (p_rug={good.p_rug:.2f})", good.passed and good.p_rug < 0.25)
    bad = evaluate_gate({**clean_audit, "authorities_revoked": False}, snap, GateThresholds(), RugModel())
    check("live mint authority is a hard kill", not bad.passed and "authority_alive" in bad.reasons)
    honeypot = evaluate_gate({**clean_audit, "critical_extensions": ["PermanentDelegate"]}, snap, GateThresholds(), RugModel())
    check("honeypot extension is a hard kill", not honeypot.passed)
    check("unaudited coins are rejected when required", not evaluate_gate(None, snap, GateThresholds(), RugModel()).passed)

    section("strategies")
    from dataclasses import replace as dc_replace

    from strategies.base import PositionView, TokenContext
    from strategies.final_stretch import FinalStretch
    from strategies.params import default_params, initial_population, specs

    params = default_params("final_stretch")
    hot = dc_replace(snap, progress=82.0, observed_s=120.0, net_inflow_30=12.0, buy_sell_ratio_30=3.0, unique_buyers_60=25,
                     unique_buyer_ratio_60=0.9, velocity_pct_s=0.05, dev_sold_pct=0.0)
    ctx = TokenContext(mint="m", now=2000.0, snap=hot, audit=clean_audit, gate=good)
    fs = FinalStretch()
    check("final stretch enters inside the window", fs.entry(ctx, params) is not None)
    check("final stretch skips below the window", fs.entry(dc_replace(ctx, snap=dc_replace(hot, progress=60.0)), params) is None)
    pos = PositionView("Bot_01", "m", "final_stretch", 1900.0, 82.0, 100_000_000, 10**12, 10**12, 0, 101_000_000, 101_000_000, 0)
    tp = fs.exit(pos, dc_replace(ctx, snap=dc_replace(hot, progress=98.0)), params)
    check("pre-graduation partial take-profit at 97.5%", tp is not None and tp.reason == "pre_graduation_tp" and tp.fraction == 0.6)
    drop = fs.exit(pos, dc_replace(ctx, snap=dc_replace(hot, progress=70.0)), params)
    check("progress stop below entry - 10 pts", drop is not None and drop.reason == "progress_stop")
    loss = fs.exit(dc_replace(pos, mark_value_lamports=80_000_000), ctx, params)
    check("stop loss at -18%", loss is not None and loss.reason == "stop_loss")
    from strategies.explain import explain_entry, summarize
    from strategies.wallet_convergence import WalletConvergence

    rng_parity = __import__("random").Random(5)
    mismatches = 0
    wc = WalletConvergence()
    wc_params = default_params("wallet_convergence")
    from strategies.social_scout import SocialScout

    from strategies.launch_ride import LaunchRide

    ride, ride_params = LaunchRide(), default_params("launch_ride")
    picky_params = {**ride_params, "min_creator_buy_sol": 5.0, "min_operator_rides": 3}
    scout = SocialScout()
    scout_params = {**default_params("social_scout"), "min_hype": 3.0, "max_p_dump": 0.3}
    bad_gate = dc_replace(good, passed=False, reasons=("unaudited",))
    for _ in range(3000):
        s2 = dc_replace(hot, progress=rng_parity.uniform(55, 99), observed_s=rng_parity.uniform(0, 200), net_inflow_30=rng_parity.uniform(-5, 25),
                        buy_sell_ratio_30=rng_parity.uniform(0.5, 5), unique_buyers_60=rng_parity.randint(0, 60),
                        unique_buyer_ratio_60=rng_parity.choice([float("nan"), rng_parity.uniform(0.2, 1.0)]),
                        velocity_pct_s=rng_parity.uniform(-0.1, 0.4), dev_sold_pct=rng_parity.choice([0.0, 0.5, 3.0]), mcap_sol=rng_parity.uniform(20, 400))
        c2 = dc_replace(ctx, snap=s2, gate=rng_parity.choice([good, good, bad_gate]), migrated=rng_parity.random() < 0.05, is_mayhem=rng_parity.random() < 0.05,
                        p_win=rng_parity.choice([None, rng_parity.random()]), ai_score=rng_parity.choice([None, rng_parity.uniform(0, 10)]))
        mismatches += (summarize(explain_entry("final_stretch", c2, params))[2] is None) != (fs.entry(c2, params) is not None)
        mismatches += (summarize(explain_entry("wallet_convergence", c2, wc_params))[2] is None) != (wc.entry(c2, wc_params) is not None)
        c3 = dc_replace(c2, social=rng_parity.choice([None, {"mentions": rng_parity.randint(0, 6), "voices": rng_parity.randint(0, 4),
                                                              "ts": c2.now - rng_parity.uniform(0, 1500)}]),
                        p_dump=rng_parity.choice([None, rng_parity.random()]))
        mismatches += (summarize(explain_entry("social_scout", c3, scout_params))[2] is None) != (scout.entry(c3, scout_params) is not None)
        mismatches += (summarize(explain_entry("final_stretch", c3, params))[2] is None) != (fs.entry(c3, params) is not None)
        c4 = dc_replace(c2, launch_sol=rng_parity.choice([0.0, 5.0, 16.9, 17.0, 40.0]), created_ts=rng_parity.choice([0.0, c2.now - rng_parity.uniform(0, 9)]))
        mismatches += (summarize(explain_entry("launch_ride", c4, ride_params))[2] is None) != (ride.entry(c4, ride_params) is not None)
        c5 = dc_replace(c4, operator=rng_parity.choice([None, {"rides": rng_parity.randint(1, 6), "mean": rng_parity.uniform(-40, 80), "won": 1}]))
        mismatches += (summarize(explain_entry("launch_ride", c5, picky_params))[2] is None) != (ride.entry(c5, picky_params) is not None)
    check("Thinking-view explanations match the real entry rules (6000 random cases)", mismatches == 0)
    born = dc_replace(ctx, launch_sol=18.0, created_ts=ctx.now - 1.5, gate=bad_gate, audit=None)
    check("launch ride: buys seconds after a launch whose creator bought 17+ SOL, without waiting for any rug check",
          ride.entry(born, ride_params) is not None and ride.entry(dc_replace(born, launch_sol=16.0), ride_params) is None
          and ride.entry(dc_replace(born, created_ts=ctx.now - 6.0), ride_params) is None and ride.entry(dc_replace(born, is_mayhem=True), ride_params) is None
          and ride.entry(dc_replace(born, launch_sol=85.0, snap=dc_replace(hot, progress=100.0)), ride_params) is None)
    small = dc_replace(born, launch_sol=9.88)
    check("launch ride: the picky rider only follows amounts whose last launches paid",
          [ride.entry(dc_replace(small, operator=o), picky_params) is not None for o in (None, {"rides": 2, "mean": 90.0}, {"rides": 3, "mean": 19.0}, {"rides": 3, "mean": 25.0})]
          == [False, False, False, True])
    riding = PositionView("Bot_14", "m", "launch_ride", ctx.now - 29.0, 40.0, 100_000_000, 10**12, 10**12, 0, 60_000_000, 130_000_000, 0)
    check("launch ride: it leaves on the clock, up or down, and right away when the coin graduates",
          ride.exit(riding, born, ride_params) is None and ride.exit(dc_replace(riding, opened_ts=ctx.now - 30.0), born, ride_params).reason == "ride_over"
          and ride.exit(riding, dc_replace(born, migrated=True), ride_params).reason == "migrated"
          and ride.exit(riding, born, {**ride_params, "stop_loss_pct": 30.0}).reason == "stop_loss")
    population = initial_population()
    check("initial population has 20 genomes in bounds", len(population) == 20 and all(
        all(specs(g["strategy"])[k].clamp(v) == v for k, v in g["params"].items()) for g in population))

    section("evolution & live gate")
    import random as _random

    from trainer.genetic_optimizer import GateConfig, GenomeState, TradeRecord, compute_metrics, evaluate_live_gate, evolve

    rng = _random.Random(3)
    states = []
    for i, genome in enumerate(population):
        edge = (i % 5 - 2) * 2_000_000
        recs = [TradeRecord(edge + rng.randint(-5_000_000, 5_000_000), 50_000_000, t, False) for t in range(40)]
        states.append(GenomeState(genome["bot_id"], i + 1, genome["strategy"], 1, genome["params"], compute_metrics(recs, 10**9)))
    result = evolve(states, seed=1)
    check(f"evolution keeps elites and replaces losers ({len(result.elites)} elites, {len(result.culled)} culled)", len(result.elites) == 5 and 0 < len(result.culled) <= 10)
    young_drainer = states[0].bot_id
    short = [GenomeState(st.bot_id, st.slot, st.strategy, st.generation, st.params,
                         compute_metrics([TradeRecord(-3_000_000, 50_000_000, t, False) for t in range(12)], 10**9)) if st.bot_id == young_drainer else st
             for st in states]
    forced = evolve(short, seed=1, drainers=[young_drainer])
    check("evolution replaces a drainer even with few trades, and only money-makers become parents",
          young_drainer in forced.culled and all(next(g for g in short if g.bot_id == e).metrics.net > 0 for e in forced.elites)
          and all(c["parent_a"] in forced.elites for c in forced.children))
    losers = [st for st in states if st.metrics.net < 0]
    kept = evolve(states, seed=1, protect=[g.bot_id for g in losers])
    check("evolution gives freshly retrained bots a chance (protected bots are not culled)", not set(kept.culled) & {g.bot_id for g in losers})
    from trainer.paper_ledger import stake_tier

    from trainer.training import TrainingCoordinator as _Coach

    coach_asked: list[str] = []
    big_loss_coach = object.__new__(_Coach)
    big_loss_coach._last_done, big_loss_coach.request = {}, lambda kind, bot_id, _why: coach_asked.append(f"{kind} {bot_id}")
    big_loss_coach.on_closed_trade("Bot_01", -40, 100, "final_stretch")
    big_loss_coach.on_closed_trade("Bot_14", -65, 100, "launch_ride")
    check("training: one big loss sends a bot to training, but not a launch rider, for whom that is a normal day", coach_asked == ["big_loss Bot_01"])
    check("money follows results: star, normal, weak and drainer tiers from the live record",
          stake_tier(42, 0.21, 1.43) == "star" and stake_tier(114, 0.04, 1.04) == "normal" and stake_tier(26, -0.12, 0.17) == "weak"
          and stake_tier(52, -0.42, 0.58) == "drainer" and stake_tier(4, -0.3, 0.1) == "normal" and stake_tier(12, -0.2, 0.5) == "weak")
    from execution.parity_executor import BotAccount, twin_order

    team = {b: BotAccount(b, "final_stretch", {}, 0, tier=t) for b, t in (("S", "star"), ("N1", "normal"), ("N2", "normal"), ("W", "weak"))}
    picks = [twin_order([["W", 10, 0], ["N1", 10, 0], ["S", 10, 0], ["N2", 10, 0]], team, True) for _ in range(40)]
    check("stars go first: a paper star picks first, a weak bot last, normal bots in random order between",
          all(p[0][0] == "S" and p[-1][0] == "W" for p in picks) and len({p[1][0] for p in picks}) > 1
          and len({twin_order([["W", 1, 0], ["S", 1, 0], ["N1", 1, 0]], team, False)[0][0] for _ in range(60)}) == 3)
    check("only a paper star skips the losing-streak pause and the daily limit, and only with the switch on",
          team["S"].star_pass({"stars_first": True}) and not team["S"].star_pass({"stars_first": False})
          and not team["N1"].star_pass({"stars_first": True}))
    by_id = {s.bot_id: s for s in states}
    check("children keep a parent's strategy and stay in bounds", all(
        c["strategy"] == by_id[c["parent_a"]].strategy and all(specs(c["strategy"])[k].clamp(v) == v for k, v in c["params"].items()) for c in result.children))
    winners = [TradeRecord(rng.choice([30_000_000, 25_000_000, -10_000_000]), 100_000_000, t, False) for t in range(200)]
    verdict = evaluate_live_gate(winners, 10**9, GateConfig(), oos_hours=72.0)
    check(f"a strong out-of-sample record passes the gate (PF {verdict.oos.profit_factor:.2f})", verdict.eligible)
    check("too few trades fail the gate", not evaluate_live_gate(winners[:50], 10**9, GateConfig(), oos_hours=72.0).eligible)
    early = evaluate_live_gate(winners, 10**9, GateConfig(), oos_hours=30.0)
    check("under 50 paper-trading hours fails the gate", not early.eligible and any(r.startswith("oos_hours") for r in early.reasons))

    section("wallet harvester")
    from trainer.wallet_harvester import TradeRow, score_wallets

    rows = []
    v_sol, v_tok = 40_000_000_000, 800_000_000_000_000
    for t in range(0, 600, 3):
        v_sol += 200_000_000
        v_tok -= 3_000_000_000_000
        rows.append(TradeRow("mintA", 10_000 + t, f"crowd{t}", True, 200_000_000, 10**12, v_sol, v_tok))
    for k in range(6):
        rows.append(TradeRow("mintA", 10_000 + k * 60, "holder", True, 10**9, 10**12, v_sol, v_tok))
        rows.append(TradeRow("mintA", 10_000 + k * 60 + 300, "holder", False, 10**9, 10**12, v_sol, v_tok))
        rows.append(TradeRow("mintA", 10_000 + k * 60 + 1, "bait", True, 10**9, 10**12, v_sol, v_tok))
        rows.append(TradeRow("mintA", 10_000 + k * 60 + 10, "bait", False, 10**9, 10**12, v_sol, v_tok))
    scores = {s.wallet: s for s in score_wallets([rows])}
    check("fast-dumping bait wallet is blacklisted", "bait" in scores and scores["bait"].blacklisted)
    check("patient wallet is kept", "holder" in scores and not scores["holder"].blacklisted)

    section("learning from trades")
    from trainer.learning import fit_entry_model, loss_lesson

    rng_l = _random.Random(3)
    rows, labels = [], []
    for _ in range(400):
        in30 = rng_l.uniform(0, 20)
        rows.append({"progress": rng_l.uniform(76, 92), "in30": in30, "bs30": rng_l.uniform(1, 5), "u60": rng_l.randint(5, 40), "ur60": rng_l.uniform(0.5, 1)})
        labels.append(1 if rng_l.random() < (0.15 + 0.7 * in30 / 20) else 0)  # planted: strong net buying wins more often
    learned = fit_entry_model("final_stretch", rows, labels)
    check(f"entry model finds the planted signal and earns trust (AUC {learned.auc:.2f})", learned.trusted and learned.weights.get("in30", 0) > 0.3)
    check("learned odds rise with net buying", learned.probability({"in30": 18.0}) > learned.probability({"in30": 2.0}) + 0.3)
    noise = fit_entry_model("final_stretch", rows, [rng_l.randint(0, 1) for _ in rows])
    check("a model of pure noise is not trusted", not noise.trusted)
    winners = [r for r, y in zip(rows, labels, strict=True) if y == 1 and r["in30"] > 8][:40]
    text, evidence = loss_lesson({"progress": 84.0, "in30": 1.2, "bs30": 3.0, "u60": 20, "ur60": 0.8}, winners, net_sol=-0.004, exit_reason="stagnation")
    check("a loss lesson names the weak signal", bool(evidence) and evidence[0]["feature"] == "in30" and "net buying" in text)


    section("replay trainer")
    from filters.anti_rug_ml import RugModel
    from trainer import replay as rp

    def synthetic_coin(mint: str, plan: list[tuple[int, list[tuple[str, float]]]], *, graduated_ts: float | None = None, born: float | None = None) -> rp.Tape:
        """plan: (second, [("buy", sol) | ("sell", pct_of_supply) | ("devsell", pct)]) on a standard curve."""
        vt0, vs0, rt0 = 1_073_000_000_000_000, 30_000_000_000, 793_100_000_000_000
        k = vs0 * vt0
        vs, vt = vs0 + 45_000_000_000, 0
        vt = k // vs
        trades, n = [], 0
        for second, actions in plan:
            for kind, amount in actions:
                n += 1
                user = "creator" if kind == "devsell" else f"w{n}"
                if kind == "buy":
                    lamports = int(amount * 1e9)
                    new_vs = vs + lamports
                    new_vt = k // new_vs
                    tokens = vt - new_vt
                    vs, vt = new_vs, new_vt
                    is_buy = 1
                else:
                    tokens = int(rp.SUPPLY * amount / 100)
                    new_vt = vt + tokens
                    new_vs = k // new_vt
                    lamports = vs - new_vs
                    vs, vt = new_vs, new_vt
                    is_buy = 0
                real_tok = max(0, rt0 - (vt0 - vt))
                trades.append((1_800_000_000 + second, user, is_buy, lamports, tokens, vs, vt, vs - vs0, real_tok))
                if real_tok == 0:
                    break
        audit = {"top10_holder_pct": 20.0, "mint_auth_revoked": 1, "freeze_auth_revoked": 1, "dev_holder_pct": 2.0, "slot0_bundler_pct": 5.0,
                 "deployer_rugs_72h": 0, "creator_address": "creator", "graduation_ts": graduated_ts, "creation_ts": born}
        return rp._tape_from_trades(mint, trades, audit, RugModel(), 1_900_000_000.0)

    climb = [(s, [("buy", 0.45), ("buy", 0.4), ("buy", 0.35), ("sell", 0.02)]) for s in range(0, 140)]
    winner = synthetic_coin("WIN", climb)
    dump = synthetic_coin("DUMP", [(s, [("buy", 0.2), ("buy", 0.15), ("buy", 0.12), ("sell", 0.01)]) for s in range(0, 60)]
                          + [(60, [("sell", 3.0)])] + [(s, [("buy", 0.3), ("sell", 0.05)]) for s in range(61, 200)])
    corpus = rp.Corpus.build([winner, dump])
    loose = rp.with_bounds({"entry_progress_min": 70.0, "entry_progress_max": 92.0, "min_observed_s": 10, "min_net_inflow_30s_sol": 1.0,
                            "min_buy_sell_ratio_30s": 1.0, "min_unique_buyers_60s": 5, "min_unique_buyer_ratio_60s": 0.3, "min_velocity_pct_s": -1.0,
                            "max_p_rug": 0.9, "max_top10_pct": 60.0, "max_dev_pct": 20.0, "max_bundler_pct": 40.0, "min_signer_ratio": 0.1,
                            "max_trade_gini": 0.99, "min_inter_arrival_cv": 0.0, "stop_loss_pct": 30.0, "trailing_stop_pct": 40.0, "max_hold_s": 1800,
                            "reflex_sell_pct_supply": 2.0, "partial_exit_progress": 99.5, "partial_exit_fraction": 0.5, "stop_progress_drop": 20.0,
                            "stagnation_s": 600, "stagnation_min_gain": 1.0, "position_size_pct": 9.0})
    trades = {t.mint: t for t in rp.replay_bot(corpus, loose)}
    check("replay buys the climbing coin and rides it to graduation for a profit",
          "WIN" in trades and trades["WIN"].exit_reason in ("migrated", "pre_graduation_tp", "tape_end") and trades["WIN"].net > 0)
    check("replay panic-sells the coin when one wallet dumps 3% of supply", "DUMP" in trades and trades["DUMP"].exit_reason.startswith("reflex_whale"))
    calm = {t.mint: t for t in rp.replay_bot(corpus, {**loose, "reflex_sell_pct_supply": 5.0})}
    check("a higher panic threshold holds through the same dump", "DUMP" in calm and not calm["DUMP"].exit_reason.startswith("reflex"))
    strict = rp.replay_bot(corpus, {**loose, "min_net_inflow_30s_sol": 50.0})
    check("rules nothing can pass make no trades", strict == [])
    tuned = rp.tune_bot("Bot_T", loose, corpus, budget=12, folds=2, seed=1)
    check("the rule search runs and refuses to trust two coins", not tuned.accepted and tuned.tried > 0)
    cf = rp.counterfactuals(corpus, [{"mint": "DUMP", "signal_ts_ms": int(trades["DUMP"].t_signal * 1000), "spend": 90_000_000, "net": -0.01,
                                      "exit": "reflex_whale_sell_3.0pct"}], loose)
    check("counterfactuals replay a real trade under other exit rules", cf["matched"] == 1 and "ignore single big sells (reflex off)" in cf["totals"])

    from dataclasses import replace as _dc_tape

    fast = {**loose, "min_observed_s": 3, "max_velocity_pct_s": 9.0}
    runaway = rp.Corpus.build([synthetic_coin("RUN", [(s, [("buy", 1.6), ("buy", 1.6), ("sell", 0.02)]) for s in range(0, 20)])])
    check("replay: a buy fails when the price runs away while the order is on its way, and the bot does not try that coin again",
          rp.replay_bot(runaway, fast) == [] and [t.mint for t in rp.replay_bot(runaway, {**fast, "slippage_bps": 1500})] == ["RUN"])
    slide = rp.Corpus.build([synthetic_coin("SLIDE", [(s, [("buy", 0.2), ("buy", 0.15), ("buy", 0.12), ("sell", 0.01)]) for s in range(0, 60)]
                                            + [(60, [("sell", 3.0)]), (61, [("sell", 9.0)])] + [(s, [("buy", 0.05)]) for s in range(62, 90)])])
    at_70 = int(np.argmax(slide.m[:, 1] >= 68.0))
    landed, instant = (rp.simulate_position(slide, 0, at_70, loose, 9e7, landing=x) for x in (True, False))
    check("replay: a panic sale lands a second later, at the price the crash left by then",
          landed.exit_reason == instant.exit_reason and landed.exit_reason.startswith("reflex_whale") and landed.roi < instant.roi - 15)
    ride = {**loose, "partial_exit_progress": 100.5, "stagnation_s": 10**6}
    in_win = int(np.argmax(rp.Corpus.build([winner]).m[:, 1] >= 75.0))

    def _graduate(pool: tuple[tuple[float, float], ...], hold_s: int) -> float:
        coin_pool = tuple((t, x * winner.completion_price) for t, x in pool)
        return rp.simulate_position(rp.Corpus.build([_dc_tape(winner, pool=coin_pool)]), 0, in_win, {**ride, "post_grad_hold_s": hold_s}, 9e7).roi

    path = ((30.0, 0.5), (60.0, 2.0))
    check("replay: a graduated coin is sold at what its own pool really paid at that moment, or at the average when nobody recorded it",
          _graduate(path, 30) < -20 < 0 < _graduate((), 30) < _graduate(path, 60) and _graduate((), 0) < _graduate((), 30) and _graduate(path, 0) == _graduate((), 0))
    seen_born, seen_late = synthetic_coin("BORN", climb, born=1_800_000_000.0 - 1), synthetic_coin("LATE", climb, born=1_800_000_000.0 - 400)
    sellers_col = rp.COLS.index("sellers")
    both = rp.Corpus.build([seen_born, seen_late, winner])
    check("replay: the crowd is counted for coins recorded from birth and unknown for the rest",
          20 < seen_born.rows[-1, sellers_col] < 25 and np.isnan(seen_late.rows[:, sellers_col]).all() and np.isnan(winner.rows[:, sellers_col]).all())
    creator_plan = [(1_800_000_000, "creator", 1, 10**9, 20 * 10**12, 80_000_000_000, 402 * 10**12, 50_000_000_000, 122 * 10**12)] + [
        (1_800_000_000 + k, f"w{k}", 1, 10**8, 10**12, 81_000_000_000 + k, 397 * 10**12 - k, 51_000_000_000 + k, 117 * 10**12) for k in range(1, 4)]
    creator_audit = {"top10_holder_pct": 20.0, "mint_auth_revoked": 1, "freeze_auth_revoked": 1, "dev_holder_pct": 2.0, "slot0_bundler_pct": 5.0, "deployer_rugs_72h": 0,
                     "creator_address": "creator", "graduation_ts": None, "creation_ts": 1_800_000_000.0, "dev_initial_buy_tokens": 20 * 10**12}
    top_col = rp.COLS.index("top1")
    check("replay: the creator's first buy counts once, whether it was recorded or only announced",
          [round(float(rp._tape_from_trades("C", plan, creator_audit, RugModel(), 1.9e9).rows[-1, top_col]), 3) for plan in (creator_plan, creator_plan[1:])] == [2.0, 2.0])
    check("replay: the fake crowd rule keeps bots out of coins it can judge, and old recordings still train them",
          {t.mint for t in rp.replay_bot(both, {**loose, "min_sellers_pct": 40.0})} == {"LATE", "WIN"}
          and {t.mint for t in rp.replay_bot(both, {**loose, "min_sellers_pct": 20.0})} == {"BORN", "LATE", "WIN"})
    from solders.pubkey import Pubkey as _CrewKey

    from streams.crowd import CrewHistory as _PastCrews

    crew_wallets = [_CrewKey.from_bytes(n.to_bytes(32, "big")) for n in range(1, 41)]
    crew_plan = [(1_800_000_000 + k, str(w), 1, 10**9, 10**12, 60_000_000_000 + k * 5 * 10**8, 32_190_000 * 10**18 // (60_000_000_000 + k * 5 * 10**8), 30_000_000_000 + k * 5 * 10**8, 10**14)
                 for k, w in enumerate(crew_wallets)]

    def _crew_share(learned_at: float) -> float:
        past_crews = _PastCrews([(learned_at, str(w).encode(), 1) for w in crew_wallets[:20]])
        audit = {"top10_holder_pct": 20.0, "mint_auth_revoked": 1, "freeze_auth_revoked": 1, "dev_holder_pct": 2.0, "slot0_bundler_pct": 5.0, "deployer_rugs_72h": 0,
                 "creator_address": "", "graduation_ts": None, "creation_ts": 1_800_000_000.0}
        return float(rp._tape_from_trades("CREW", crew_plan, audit, RugModel(), 1.9e9, past_crews).rows[-1, rp.COLS.index("crew")])

    check("replay: known crash wallets are counted with what the bot knew at that moment, never with what it learned later",
          _crew_share(1_700_000_000.0) == 50.0 and _crew_share(1_850_000_000.0) == 0.0 and np.isnan(seen_born.rows[:, rp.COLS.index("crew")]).all())
    crew_corpus = rp.Corpus.build([_dc_tape(seen_born, rows=np.where(np.arange(len(rp.COLS)) == rp.COLS.index("crew"), 40.0, seen_born.rows)), winner])
    check("replay: bots stay out of a coin run by a known crew, and coins without that knowledge still train them",
          {t.mint for t in rp.replay_bot(crew_corpus, {**loose, "max_crew_pct": 10.0})} == {"WIN"} and {t.mint for t in rp.replay_bot(crew_corpus, loose)} == {"BORN", "WIN"})
    owned = rp.Corpus.build([_dc_tape(seen_born, rows=np.where(np.arange(len(rp.COLS)) == rp.COLS.index("top1"), 22.0, seen_born.rows)), winner])
    check("replay: it refuses the coins the engine's rug guard refuses (one wallet with 15% or more), unless that limit is off",
          {t.mint for t in rp.replay_bot(owned, loose)} == {"WIN"} and {t.mint for t in rp.replay_bot(owned, {**loose, "max_holder_pct": 100})} == {"BORN", "WIN"}
          and 0 < seen_born.rows[-1, rp.COLS.index("top1")] < 3)
    recipe_rules = rp.clamp_for_genome("final_stretch", {**loose, **rp.STRATEGY_PACKAGES["C1"]})
    check("real-crowd recipe: a bot can really take it on (nothing gets clipped by its limits)",
          all(recipe_rules[k] == v for k, v in rp.STRATEGY_PACKAGES["C1"].items()) and {t.mint for t in rp.replay_bot(rp.Corpus.build([winner, dump]), recipe_rules)} >= {"WIN"})

    async def _run_trial(path: Path, riders: bool = False) -> tuple[dict[str, dict], list[str], int, int]:
        """Six Final Stretch bots and a wallet copier; the trial runs twice, as after a restart. (rules by bot, fresh portions, rule changes, notes)"""
        import orjson as _orjson_trial

        from db.schema import open_writer
        from trainer import paper_ledger as _ledger_trial
        from trainer.tournament import TrainerService

        portions: list[str] = []
        real_reset, _ledger_trial.reset_bot_portion = _ledger_trial.reset_bot_portion, lambda bot_id, _why: portions.append(bot_id)
        conn = await open_writer(path)
        svc = object.__new__(TrainerService)
        svc.db, svc._announce_genomes = conn, lambda _note: None
        try:
            for n in range(1, 8):
                kind = "final_stretch" if n < 7 else "wallet_convergence"
                await conn.execute("INSERT INTO bot_genomes (bot_id, generation, strategy_type, params_json, updated_ts) VALUES (?, 1, ?, ?, 0)",
                                   (f"Bot_0{n}", kind, _orjson_trial.dumps({"stop_loss_pct": 53.0, "position_size_pct": 8.0}).decode()))
            await svc._real_crowd_trial()
            await svc._real_crowd_trial()
            if riders:
                await svc._launch_riders()
                await svc._launch_riders()
            rules = {r[0]: _orjson_trial.loads(r[1]) for r in await (await conn.execute("SELECT bot_id, params_json FROM bot_genomes")).fetchall()}
            changes = (await (await conn.execute("SELECT COUNT(*) FROM rule_changes")).fetchone())[0]
            notes = (await (await conn.execute("SELECT COUNT(*) FROM decisions WHERE title LIKE 'Real-crowd trial%'")).fetchone())[0]
        finally:
            _ledger_trial.reset_bot_portion = real_reset
            await conn.close()
        return rules, portions, changes, notes

    import asyncio as _aio_trial

    with tempfile.TemporaryDirectory() as tmp_trial:
        trial_rules, fresh_portions, trial_changes, trial_notes = _aio_trial.run(_run_trial(Path(tmp_trial) / "t.sqlite3"))
    check("real-crowd recipe: every second Final Stretch bot takes it, once; the others and the wallet copiers keep their rules",
          [trial_rules[f"Bot_0{n}"]["stop_loss_pct"] for n in range(1, 8)] == [53.0, 15.0, 53.0, 20.0, 53.0, 12.0, 53.0] and trial_rules["Bot_02"]["position_size_pct"] == 8.0
          and fresh_portions == ["Bot_02", "Bot_04", "Bot_06"] and trial_changes == 3 and trial_notes == 1)
    with tempfile.TemporaryDirectory() as tmp_trial:
        ride_rules, ride_portions, ride_changes, _notes = _aio_trial.run(_run_trial(Path(tmp_trial) / "t.sqlite3", riders=True))
    check("launch ride: an idle wallet copier gets the job, once, with rules it can really use",
          ride_rules["Bot_07"]["hold_s"] == 30 and ride_rules["Bot_07"]["min_creator_buy_sol"] == 17.0 and ride_rules["Bot_07"]["min_operator_rides"] == 0 and "stop_loss_pct" in ride_rules["Bot_07"]
          and ride_portions == ["Bot_02", "Bot_04", "Bot_06", "Bot_07"] and ride_changes == 4 and "hold_s" not in ride_rules["Bot_01"])
    from trainer import dump_model as _crowd_dm

    class _Counts:
        def predict_proba(self, x):
            return np.array([[0.0, x.shape[1] / 100.0]])

    before_crowds = _crowd_dm.DumpModel(estimator=_Counts())
    del before_crowds.features  # as saved by the version before
    live_inputs = _crowd_dm.live_features(snap, clean_audit, 0.1, {"born": True, "sellers_pct": 31.0, "traders": 90, "crew_pct": 4.0, "top_pct": 7.0})
    check("crash-risk model: it learns who is behind a coin, and one trained before that keeps working until its next training",
          _crowd_dm.DumpModel(estimator=_Counts()).probability(live_inputs) == len(_crowd_dm.FEATURES) / 100 and before_crowds.probability(live_inputs) == len(_crowd_dm.OLD_FEATURES) / 100
          and _crowd_dm.feature_row(live_inputs)[-4:] == [31.0, 90.0, 4.0, 7.0] and np.isnan(_crowd_dm.feature_row(_crowd_dm.live_features(snap, clean_audit, 0.1))[-4:]).all()
          and _crowd_dm.matrix(both, np.arange(3), np.zeros(3, dtype=int)).shape == (3, len(_crowd_dm.FEATURES)))
    with tempfile.TemporaryDirectory() as tmp_corpus:
        import pickle as _pickle

        old_file, old_tape = Path(tmp_corpus) / "corpus.pkl", _dc_tape(winner, rows=winner.rows[:, :rp.COLS.index("sellers")].copy())
        del old_tape.pool  # as saved by the version before
        old_file.write_bytes(_pickle.dumps({"version": 2, "tapes": {"WIN": old_tape}}))
        upgraded = rp.load_corpus(old_file)
        check("replay: weeks of older recordings are upgraded, not thrown away", upgraded["WIN"].rows.shape == winner.rows.shape and upgraded["WIN"].pool == ()
              and [t.mint for t in rp.replay_bot(rp.Corpus.build(list(upgraded.values())), loose)] == ["WIN"])

    from tools import crowd_report as _crowd_tool

    crash_plan = [(s, [("buy", 0.45), ("buy", 0.4), ("buy", 0.35)]) for s in range(0, 17)] + [(17, [("sell", 40.0)])] + [(s, [("buy", 0.01)]) for s in range(18, 30)]
    crashing = synthetic_coin("CRASH", crash_plan, born=1_800_000_000.0 - 1)
    judged = {o.coin: o for o in _crowd_tool.outcomes([seen_born, seen_late, crashing])}
    check("crowd report: every coin seen from birth is bought once, good or bad; one found halfway is left out",
          set(judged) == {"BORN", "CRASH"} and judged["BORN"].graduated and judged["BORN"].roi_pct > 20 and judged["CRASH"].roi_pct < -50
          and judged["CRASH"].sellers_pct == 0.0 and judged["BORN"].sellers_pct > 20)

    def _coins(n: int, sellers: float, roi: float, spread: float) -> list:
        return [_crowd_tool.Outcome(f"{sellers}{k}", sellers, roi + (spread if k % 2 else -spread), roi > 0) for k in range(n)]

    say = lambda good, bad: _crowd_tool.report([*good, *bad], 25.0).splitlines()[-1]  # noqa: E731
    check("crowd report: it only judges with enough coins, and says so when the rule helps, hurts or makes no difference",
          say(_coins(10, 40, 30, 10), _coins(40, 5, -30, 40)).startswith("Too early") and "works on your coins" in say(_coins(40, 40, 15, 30), _coins(40, 5, -30, 40))
          and "still lost money" in say(_coins(40, 40, -5, 20), _coins(40, 5, -60, 20)) and "hurts" in say(_coins(40, 40, -30, 30), _coins(40, 5, 10, 30))
          and "No clear difference" in say(_coins(40, 40, 2, 40), _coins(40, 5, 0, 40)))
    with tempfile.TemporaryDirectory() as tmp_crowd:
        from contextlib import closing as _closing_crowd
        import sqlite3 as _sqlite_crowd

        from db.schema import init_db as _init_crowd

        crowd_db = Path(tmp_crowd) / "t.sqlite3"
        _init_crowd(crowd_db)
        with _closing_crowd(_sqlite_crowd.connect(crowd_db)) as crowd_conn:
            for mint, born_at in (("SEEN", 1_800_000_000 - 1), ("FOUND", 1_800_000_000 - 900)):
                crowd_conn.execute("INSERT INTO token_audit_cache (mint_address, creator_address, creation_ts, last_updated_ts) VALUES (?, 'creator', ?, 0)", (mint, born_at))
                crowd_conn.executemany("INSERT INTO trades (mint, slot, ts, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok, real_sol, real_tok) "
                                       "VALUES (?,?,?,?,1,1,1,?,?,?,?)", [(mint, k, 1_800_000_000 + k, f"w{k}", 30_000_000_000 + k * 10**9, 32_190_000 * 10**18 // (30_000_000_000 + k * 10**9),
                                                                           k * 10**9, 32_190_000 * 10**18 // (30_000_000_000 + k * 10**9) - 279_900_000 * 10**6) for k in range(1, 80)])
            crowd_conn.execute("INSERT INTO grad_samples (mint, grad_ts, t_rel, ts, slot, base_reserve, quote_reserve) VALUES ('SEEN', 0, 30, 0, 0, 206900000000000, 67400000000)")
            crowd_conn.commit()
        from_db = _crowd_tool.from_birth(crowd_db)
    check("crowd report: it reads the bot's own recordings, with the price each pool paid", [t.mint for t in from_db] == ["SEEN"] and from_db[0].pool[0][0] == 30.0 and abs(from_db[0].pool[0][1] / (85e9 / 206.9e12) - 1) < 1e-9
          and from_db[0].rows[-1, sellers_col] == 0.0)

    section("when bots train")
    from types import SimpleNamespace as _TrainNS

    from trainer import training as _training

    async def _idle_requests(started_ago_h: float, last_entry_ago_h: float | None) -> list[str]:
        """Which bots the trainer calls idle, for a bot program that has been running for ``started_ago_h`` hours."""
        import aiosqlite as _aiosqlite_idle

        now_ms = int(__import__("time").time() * 1000)
        async with _aiosqlite_idle.connect(":memory:") as db:
            await db.executescript("CREATE TABLE bot_genomes (bot_id TEXT, updated_ts INTEGER, is_alive INTEGER, strategy_type TEXT);"
                                   "CREATE TABLE positions_ledger (bot_id TEXT, entry_signal_ts_ms INTEGER); CREATE TABLE rule_changes (bot_id TEXT, ts_ms INTEGER);"
                                   "INSERT INTO bot_genomes VALUES ('Bot_01', 0, 1, 'final_stretch');")
            if last_entry_ago_h is not None:
                await db.execute("INSERT INTO positions_ledger VALUES ('Bot_01', ?)", (now_ms - int(last_entry_ago_h * 3_600_000),))
            asked: list[str] = []
            coach = object.__new__(_training.TrainingCoordinator)
            coach.svc, coach._last_done, coach.active, coach.queue = _TrainNS(conn=db, _started_ms=now_ms - int(started_ago_h * 3_600_000)), {}, None, []
            coach.request = lambda kind, bot_id, _why: asked.append(f"{kind} {bot_id}")
            await coach._idle_check()
            return asked

    import asyncio as _aio_train

    check("training: a bot is idle after a day of running without a trade, not because the computer was off or it just started",
          _aio_train.run(_idle_requests(0.1, None)) == [] and _aio_train.run(_idle_requests(0.1, 400.0)) == [] and _aio_train.run(_idle_requests(30.0, 400.0)) == ["idle Bot_01"]
          and _aio_train.run(_idle_requests(30.0, 2.0)) == [])

    async def _after_session(kind: str, ago_s: float) -> list[str]:
        """The engine's status still says a bot is in training; its session of this kind ended ``ago_s`` ago."""
        now = __import__("time").time()
        asked: list[str] = []
        coach = object.__new__(_training.TrainingCoordinator)
        coach._last_done, coach._last_idle_check, coach.active, coach.queue = {(kind, "Bot_07"): now - ago_s}, now, None, []
        coach.svc = _TrainNS(settings=_TrainNS(min_position_sol=0.05, wallet_reset_below_pct=50.0))
        coach.request = lambda what, bot_id, _why: asked.append(f"{what} {bot_id}")
        status = {"ts": now, "pool": {"start": 10**9, "equity": 10**9}, "portions": {"Bot_07": {"size": 25 * 10**7, "balance": 25 * 10**7, "training": True}}}
        real_status, real_ledger = _training._read_status, _training.read_paper_ledger
        _training._read_status, _training.read_paper_ledger = lambda _name: status, lambda: {"bots": {}, "wallet": {}}
        try:
            await coach._reconcile()
        finally:
            _training._read_status, _training.read_paper_ledger = real_status, real_ledger
        return asked

    check("training: a bot that just finished any session is not sent straight back because the engine's status is a moment old",
          _aio_train.run(_after_session("idle", 3)) == [] and _aio_train.run(_after_session("bot", 3)) == [] and _aio_train.run(_after_session("idle", 500)) == ["bot Bot_07"])

    async def _start_offline(failures: int) -> tuple[dict, int, int]:
        """The engine's first contact with a chain that only answers after ``failures`` tries: (program code, tries, heartbeats)."""
        from execution import parity_executor as _pe

        tries, beats = [], []

        class _Chain:
            async def refresh_static(self, *, force):
                tries.append(force)
                if len(tries) <= failures:
                    raise RuntimeError("no internet")

            async def load_programs(self):
                return {"pump": b"code"}

        eng = object.__new__(_pe.TradingEngine)
        eng.cache, eng.bus = _Chain(), _TrainNS(counters=_TrainNS(heartbeat=beats.append))
        real_wait, _pe.START_RETRY_S = _pe.START_RETRY_S, 0.001
        try:
            return await eng._first_contact(), len(tries), len(beats)
        finally:
            _pe.START_RETRY_S = real_wait

    began = _aio_train.run(_start_offline(3))
    check("no internet: the engine waits for the chain instead of crashing, and shows that it is alive", began[0] == {"pump": b"code"} and began[1] == 4 and began[2] >= 1)

    async def _old_programs(cached: bool) -> str:
        """The program code is a day old and the chain does not answer."""
        from chain.constants import PUMP_AMM_PROGRAM_ID as _AMM, PUMP_FEES_PROGRAM_ID as _FEES, PUMP_PROGRAM_ID as _PUMP
        from execution.chain_cache import ChainCache as _Cache

        async def _nobody(*_a, **_kw):
            raise RuntimeError("no internet")

        with tempfile.TemporaryDirectory() as tmp_programs:
            cache = object.__new__(_Cache)
            cache._programs_dir, cache._rpc, cache.elfs = Path(tmp_programs), _TrainNS(get_account=_nobody), {}
            for key in (_PUMP, _FEES, _AMM) if cached else ():
                for name, text in ((f"{key}.so", "code"), (f"{key}.slot", "1")):
                    (Path(tmp_programs) / name).write_text(text)
                    __import__("os").utime(Path(tmp_programs) / name, (1.0, 1.0))
            try:
                return ",".join(v.decode() for v in (await cache.load_programs()).values())
            except RuntimeError as exc:
                return str(exc)

    check("no internet: yesterday's copy of the pump.fun program is good enough to start with",
          _aio_train.run(_old_programs(True)) == "code,code,code" and _aio_train.run(_old_programs(False)) == "no internet")

    async def _records() -> dict[str, list[tuple[float, float]]]:
        """Bot_01: an old trade before its rules changed, then a normal bet and a small one; Bot_02: a failed order."""
        from db.schema import open_writer as _open_records

        now_ms = int(__import__("time").time() * 1000)
        with tempfile.TemporaryDirectory() as tmp_records:
            db = await _open_records(Path(tmp_records) / "t.sqlite3")
            try:
                await db.execute("INSERT INTO rule_changes (ts_ms, bot_id, source, old_json, new_json, evidence_json) VALUES (?, 'Bot_01', 'x', '{}', '{}', '{}')", (now_ms - 5_000_000,))
                for n, (bot, ago, net, spent, status) in enumerate((("Bot_01", 9_000_000, 50_000_000, 100_000_000, "CLOSED_TP"), ("Bot_01", 4_000_000, -10_000_000, 100_000_000, "CLOSED_SL"),
                                                                    ("Bot_01", 3_000_000, 4_000_000, 20_000_000, "CLOSED_TP"), ("Bot_02", 3_000_000, -5_000, 5_000, "REVERTED_ENTRY"))):
                    row = {"position_id": f"p{n}", "bot_id": bot, "entry_signal_ts_ms": now_ms - ago, "closed_ts_ms": now_ms - ago + 60_000, "net_realized_pnl_lamports": net,
                           "entry_spend_lamports": spent, "status": status}
                    needed = [c for c in await (await db.execute("PRAGMA table_info(positions_ledger)")).fetchall() if c[3] and c[4] is None and c[1] not in row and not c[5]]
                    row.update({c[1]: "x" if "TEXT" in c[2].upper() else 0 for c in needed})
                    row.update({"strategy_type": "final_stretch", "venue": "PUMPFUN", "execution_mode": "PAPER_SIMULATE_TX"})
                    await db.execute(f"INSERT INTO positions_ledger ({','.join(row)}) VALUES ({','.join('?' * len(row))})", tuple(row.values()))
                coach = object.__new__(_training.TrainingCoordinator)
                coach.svc = _TrainNS(conn=db, settings=_TrainNS(min_position_sol=0.08))
                return await coach._live_trades(72.0)
            finally:
                await db.close()

    live_trades = _aio_train.run(_records())
    check("prove it first: a bot's record starts at its last rule change, failed orders do not count, and a small bet counts like a normal one",
          set(live_trades) == {"Bot_01"} and [(round(n, 4), round(r, 1), closed - opened) for n, r, opened, closed in live_trades["Bot_01"]] == [(-0.01, -10.0, 60_000), (0.016, 20.0, 60_000)])
    from trainer import paper_ledger as _proofs

    lucky, solid = [900.0] + [-8.0] * 40, [40.0, 40.0, -30.0] * 40
    check("prove it first: a steady profit over many trades is proof; fewer trades, one lucky hit or a loss are not, and an edge that is gone counts no more",
          _proofs.proof(solid)["proven"] and not _proofs.proof(solid[:49])["proven"] and not _proofs.proof(lucky)["proven"] and _proofs.proof([])["money"] == 1.0
          and not _proofs.proof([-x for x in solid])["proven"] and not _proofs.proof(solid * 5 + [-30.0] * 25)["proven"])
    from tools.proof_report import luck as _luck
    from tools.proof_report import still_needed as _still_needed

    so_far = solid[:60]
    more = _still_needed(so_far)
    check("prove it first: the forecast says how many more trades like these it takes, and that losing ones never get there",
          _still_needed([-5.0, 3.0] * 20) is None and not _proofs.proof((so_far * 20)[:60 + more - 25])["proven"] and _proofs.proof((so_far * 20)[:60 + more + 1])["proven"])

    check("prove it first: bots without any edge are called proven at most once in a hundred, although one looks after every trade", _luck(300, 200, 0.0) <= 0.01)
    with tempfile.TemporaryDirectory() as tmp_proof:
        proof_file = Path(tmp_proof) / "ledger.json"
        _proofs.set_proof("Bot_09", _proofs.proof(solid), proof_file)
        proved_entry = _proofs.read_paper_ledger(proof_file)["bots"]["Bot_09"]
    check("prove it first: the proof is kept where the engine and the app read it", proved_entry["proven"] is True and proved_entry["proof"]["trades"] == 120)

    section("background jobs")
    import asyncio as _aio_jobs
    import logging as _logging

    from background import Jobs as _Jobs

    async def _run_jobs() -> tuple[int, int, list[str], bool]:
        said: list[str] = []
        log = _logging.getLogger("trench.test.jobs")
        log.propagate, log.disabled = False, False
        log.handlers = [type("_Hear", (_logging.Handler,), {"emit": lambda _self, record: said.append(record.getMessage())})()]
        jobs, done = _Jobs(log), []

        async def _breaks() -> None:
            raise ValueError("boom")

        async def _works() -> None:
            await _aio_jobs.sleep(0.01)
            done.append(True)

        jobs.start(_works())
        jobs.start(_breaks())
        held = len(jobs)
        __import__("gc").collect()  # what made unkept jobs disappear
        await _aio_jobs.sleep(0.05)
        return held, len(jobs), said, bool(done)

    held_jobs, left_jobs, job_errors, job_done = _aio_jobs.run(_run_jobs())
    check("background jobs are kept until they are done, and one that fails is logged at once",
          held_jobs == 2 and left_jobs == 0 and job_done and len(job_errors) == 1 and "_breaks failed" in job_errors[0])
    root = Path(__file__).parents[1]
    loose_jobs = [f"{f.parent.name}/{f.name}" for d in ("brain", "trainer", "streams", "execution", "math_engine") for f in (root / d).glob("*.py")
                  for line in f.read_text(encoding="utf-8").splitlines() if line.strip().startswith(("asyncio.create_task(", "asyncio.get_running_loop().create_task("))]
    check("no part of the bot starts a background job without keeping it", loose_jobs == [])

    section("session 2 fixes")
    from execution.backends import curve_fees
    from math_engine.bonding_curve import FeeBps as _FeeBps

    class _Cashback:
        is_cashback_coin = True

    check("cashback coins are quoted without a creator fee", curve_fees(_FeeBps(95, 30), _Cashback()).creator == 0
          and curve_fees(_FeeBps(95, 30), None).creator == 30)
    from chain.constants import DEFAULT_PUBKEY as _DEFAULT_PK
    from solders.pubkey import Pubkey as _Pk

    class _NoCreator:
        is_cashback_coin = False
        creator = _DEFAULT_PK

    class _WithCreator:
        is_cashback_coin = False
        creator = _Pk.from_string("CtD3utMDNsK6DZ6rNtt2vcrt37EGNcF45qGDzT7o8BBC")

    check("curves without a creator are quoted without a creator fee", curve_fees(_FeeBps(95, 30), _NoCreator()).creator == 0
          and curve_fees(_FeeBps(95, 30), _WithCreator()).creator == 30)
    check("the dump ceiling is left alone without out-of-fold risks", rp.tune_dump_ceiling(loose, corpus) == (None, ""))
    from trainer import insights as _insights

    found = _insights.compute(corpus)
    check("replay insights compute on a tiny corpus", isinstance(found.get("by_level"), list) and "policy" in found)

    section("social leads")
    from brain.social import extract_mints as _extract
    from trainer.social_leads import is_spam, source_key

    check("a source is the poster on X / J7 and the chat on Telegram", source_key("x", "@Alpha_Caller", "") == "x:@alpha_caller"
          and source_key("j7", "", "") == "j7:feed" and source_key("telegram", "", "Vics Community [chat] 12:35 AM a: b") == "tg:Vics Community")
    check("a proven spam source is recognised, a new one is not", is_spam({"labelled": 8, "score": 0.08}) and not is_spam({"labelled": 2, "score": 0.0}))
    check("hex addresses are not read as coins", _extract("bridge 0x385f4f8ae47651ce5f58f5265395a669f8281e18 now") == [])
    import asyncio as _asyncio

    import aiosqlite as _aiosqlite

    from trainer import social_leads as _leads

    async def _label_case() -> dict[str, str]:
        async with _aiosqlite.connect(":memory:") as db:
            await db.executescript(
                "CREATE TABLE social_leads (lead_id INTEGER PRIMARY KEY, mint TEXT, source_key TEXT, site TEXT, author TEXT, ts REAL, text TEXT, outcome TEXT, "
                "progress_at REAL, best_gain REAL, worst_drop REAL, labelled_ts REAL);"
                "CREATE TABLE token_audit_cache (mint_address TEXT PRIMARY KEY, graduated_to_dex INTEGER, graduation_ts REAL);"
                "CREATE TABLE trades (mint TEXT, ts INTEGER, v_sol INTEGER, v_tok INTEGER, real_sol INTEGER, real_tok INTEGER);")
            await db.execute("INSERT INTO social_leads (mint, source_key, ts) VALUES ('GRADpump', 'x:@late', 1000.0), ('DEADpump', 'x:@quiet', 1000.0)")
            await db.execute("INSERT INTO token_audit_cache VALUES ('GRADpump', 1, NULL), ('DEADpump', 0, NULL)")
            await _leads.label(db, now=1000.0 + _leads.LABEL_AFTER_S + 1)
            async with db.execute("SELECT mint, outcome FROM social_leads") as cur:
                return {m: o for m, o in await cur.fetchall()}

    labels = _asyncio.run(_label_case())
    check("a graduated coin with no curve trades after the post is a late call; a quiet coin stays unknown",
          labels == {"GRADpump": "late", "DEADpump": "unknown"})

    section("overrides & take initials")
    ov = {**params, "override_min_signs": 2, "override_size_factor": 0.5}
    weak = dc_replace(ctx, snap=dc_replace(hot, buy_sell_ratio_30=float(params["min_buy_sell_ratio_30s"]) * 0.8), p_dump=0.01)  # fails one soft rule
    check("one soft miss is not overridden with overrides off", fs.entry(weak, params) is None)
    check("one strong sign is not enough when two are needed", fs.entry(weak, ov) is None)
    proven = dc_replace(weak, audit={**clean_audit, "creator_grads": 1})  # clean holders + a creator with an earlier graduate
    bent = fs.entry(proven, ov)
    check("two strong signs bend one soft rule, at a smaller size", bent is not None and abs(bent.size_pct - float(params["position_size_pct"]) * 0.5) < 1e-9
          and "override:bs30" in bent.reason)
    far = dc_replace(proven, snap=dc_replace(weak.snap, buy_sell_ratio_30=0.6))
    check("a far miss is never bent (more sells than buys)", fs.entry(far, ov) is None)
    selling = dc_replace(proven, snap=dc_replace(hot, net_inflow_30=-0.3))
    check("an override never buys into net selling", fs.entry(selling, ov) is None
          and fs.entry(dc_replace(selling, snap=dc_replace(hot, net_inflow_30=float(params["min_net_inflow_30s_sol"]) * 0.8)), ov) is not None)
    two_miss = dc_replace(proven, snap=dc_replace(weak.snap, unique_buyers_60=1))
    check("two soft misses are never overridden", fs.entry(two_miss, ov) is None)
    check("hard rules never bend (creator already selling)", fs.entry(dc_replace(proven, snap=dc_replace(weak.snap, dev_sold_pct=3.0)), ov) is None)
    spike = dc_replace(proven, snap=dc_replace(hot, net_inflow_30=30.0))
    check("the spike limit never bends", fs.entry(spike, {**ov, "max_net_inflow_30s_sol": 20.0}) is None and fs.entry(spike, ov) is not None)
    check("no override without a confident dump-risk read", fs.entry(dc_replace(proven, p_dump=None), ov) is None
          and fs.entry(dc_replace(proven, p_dump=0.05), ov) is None)
    why = explain_entry("final_stretch", proven, ov)
    check("the Thinking view says which rule was bent and why", summarize(why)[2] is None and any("overridden" in str(c[2]) for c in why))
    ov_sets = [{**params, "override_min_signs": 2, "fresh_creator_ok": False},
               {**params, "override_min_signs": 1, "min_ai_score": 3.0, "min_p_win": 0.3, "max_net_inflow_30s_sol": 15.0, "max_unique_buyers_60s": 40}]
    mismatches = 0
    for _ in range(3000):
        s2 = dc_replace(hot, progress=rng_parity.uniform(70, 99), observed_s=rng_parity.uniform(0, 200), net_inflow_30=rng_parity.uniform(-2, 25),
                        buy_sell_ratio_30=rng_parity.uniform(0.8, 5), unique_buyers_60=rng_parity.randint(3, 60),
                        unique_buyer_ratio_60=rng_parity.choice([float("nan"), rng_parity.uniform(0.4, 1.0)]),
                        velocity_pct_s=rng_parity.uniform(-0.05, 0.4), dev_sold_pct=rng_parity.choice([0.0, 0.0, 3.0]))
        audit = {**clean_audit, "creator_grads": rng_parity.choice([0, 0, 1]), "creator_prior": rng_parity.choice([0, 2, 4]),
                 "bundler_pct": rng_parity.choice([4.0, 25.0]), "dev_pct": rng_parity.choice([1.0, 8.0])}
        c4 = dc_replace(ctx, snap=s2, audit=audit, gate=rng_parity.choice([good, good, good, bad_gate]), p_win=rng_parity.choice([None, rng_parity.random()]),
                        ai_score=rng_parity.choice([None, rng_parity.uniform(0, 10)]), p_dump=rng_parity.choice([None, rng_parity.uniform(0, 0.05)]),
                        tracked_buys=tuple((f"w{k}", 2000.0 - rng_parity.uniform(0, 300)) for k in range(rng_parity.randint(0, 3))),
                        social=rng_parity.choice([None, {"source_score": rng_parity.random(), "ts": 2000.0 - rng_parity.uniform(0, 3000)}]))
        for ovp in ov_sets:
            mismatches += (summarize(explain_entry("final_stretch", c4, ovp))[2] is None) != (fs.entry(c4, ovp) is not None)
    check("Thinking-view explanations match entries with overrides on (6000 random cases)", mismatches == 0)
    safe = rp.Corpus.build([winner, dump], oof={t.mint: np.full(len(t.rows), 0.01) for t in (winner, dump)})
    pushed = rp.replay_bot(safe, {**loose, "min_net_inflow_30s_sol": 50.0, "override_min_signs": 1})  # clean holders is one sign
    check("the replay bends one rule for a coin with enough strong signs", len(pushed) > 0
          and rp.replay_bot(safe, {**loose, "min_net_inflow_30s_sol": 50.0, "override_min_signs": 2}) == []
          and rp.replay_bot(corpus, {**loose, "min_net_inflow_30s_sol": 50.0, "override_min_signs": 1}) == [])
    up = dc_replace(pos, mark_value_lamports=210_000_000, high_water_lamports=210_000_000)
    moving = dc_replace(ctx, snap=dc_replace(hot, progress=92.0))  # climbing, so the stalled-coin exit stays quiet
    ti = fs.exit(up, moving, {**params, "tp_initials_at_pct": 100.0})
    check("take initials sells just enough to get the stake back", ti is not None and ti.reason == "take_initials" and abs(ti.fraction - 100 / 210) < 1e-9)
    check("take initials stays off at 0 and fires once", fs.exit(up, moving, params) is None
          and fs.exit(dc_replace(up, partial_done=1), moving, {**params, "tp_initials_at_pct": 100.0}) is None)
    full = {t.mint: t for t in rp.replay_bot(corpus, loose)}["WIN"]
    early = {t.mint: t for t in rp.replay_bot(corpus, {**loose, "tp_initials_at_pct": 30.0})}["WIN"]
    check(f"the replay takes the stake back and rides the rest ({early.net / 1e9:+.4f} vs {full.net / 1e9:+.4f} SOL held whole)", 0 < early.net < full.net)
    from trainer import creators as _creators

    history = [(100.0, 900.0, "A"), (200.0, None, "B"), (300.0, 250.0, "C"), (400.0, None, "D")]
    check("creator history never looks ahead", _creators.history_at(history, "C", 300.0, 500.0) == (2, 0)
          and _creators.history_at(history, "D", 400.0, 1000.0) == (3, 2) and _creators.history_at(None, "X", 1.0, 2.0) == (0, 0))

    section("research lessons")
    import random as _rnd

    from strategies import council as _council

    lessons = rp.research_candidates(loose)
    check("the research lessons become clamped rule candidates, alone and in pairs",
          any(cnd["min_buy_sell_ratio_30s"] == 0.5 for cnd in lessons) and any(cnd["min_observed_s"] == 300 for cnd in lessons)
          and all(rp.TUNE_SPACE["min_observed_s"][0] <= cnd["min_observed_s"] <= rp.TUNE_SPACE["min_observed_s"][1] for cnd in lessons)
          and any(cnd["min_buy_sell_ratio_30s"] == 0.8 and cnd["min_observed_s"] == 300 for cnd in lessons))
    with_champ = rp.research_candidates(loose, champions=[{"stop_loss_pct": 22.0, "trailing_stop_pct": 35.0}])
    check("a compete champion's exit settings join the lessons every training bot tries",
          any(cnd["stop_loss_pct"] == 22.0 and cnd["trailing_stop_pct"] == 35.0 for cnd in with_champ) and len(with_champ) > len(rp.research_candidates(loose, champions=[])))
    picky = {**loose, "min_buy_sell_ratio_30s": 4.9}
    best, best_score, tried = rp.search_rules(corpus, picky, _rnd.Random(1), budget=0)
    check("a rule search tries the lessons first (a bot too picky to trade learns to accept consolidation)",
          rp.replay_bot(corpus, picky) == [] and best_score.trades > 0 and best["min_buy_sell_ratio_30s"] <= 0.8 and tried > 1)
    spike = dc_replace(ctx, snap=dc_replace(hot, net_inflow_30=15.0, buy_sell_ratio_30=5.0, observed_s=200.0, velocity_pct_s=0.3))
    steady = dc_replace(ctx, snap=dc_replace(hot, net_inflow_30=1.5, buy_sell_ratio_30=1.4, observed_s=420.0, velocity_pct_s=0.02))
    check("the momentum specialist warns on a one-sided spike and likes a steady climb",
          _council.math_momentum(spike)[0] == -1 and _council.math_momentum(steady)[0] == 1)

    section("cold market brake")
    from trainer import regime as _regime

    ev = np.array([[1000.0 + 60 * i, 1100.0 + 60 * i, -12.0 if i < 10 else 8.0] for i in range(20)])
    cold_read, cold_n = _regime.reading(ev, 1000.0 + 60 * 10 + 100)
    early, _ = _regime.reading(ev, 1000.0 + 60 * 3)
    check("the market reading counts only results already known, and needs 8 coins", cold_read is not None and cold_read < -5 and cold_n >= 8
          and early is None and _regime.label(cold_read) == "cold" and _regime.label(None) == "no reading")
    brake = {**params, "min_market_roi": -5.0}
    check("a bot with the brake sits out a cold market and trades a warm one or without a reading",
          fs.entry(dc_replace(ctx, market_roi=-9.0), brake) is None and fs.entry(dc_replace(ctx, market_roi=3.0), brake) is not None
          and fs.entry(dc_replace(ctx, market_roi=None), brake) is not None
          and fs.entry(dc_replace(ctx, market_roi=-9.0), {**params, "min_market_roi": -100.0}) is not None)  # brake switched off in Settings
    mismatches = 0
    for _ in range(1500):
        s2 = dc_replace(hot, progress=rng_parity.uniform(70, 99), net_inflow_30=rng_parity.uniform(-2, 25), buy_sell_ratio_30=rng_parity.uniform(0.8, 5))
        c5 = dc_replace(ctx, snap=s2, market_roi=rng_parity.choice([None, rng_parity.uniform(-20, 20)]), p_dump=rng_parity.choice([None, 0.01]),
                        audit={**clean_audit, "creator_grads": rng_parity.choice([0, 1])})
        for bp in (brake, {**brake, "override_min_signs": 1}):
            mismatches += (summarize(explain_entry("final_stretch", c5, bp))[2] is None) != (fs.entry(c5, bp) is not None)
    check("Thinking-view explanations match entries with the brake on (3000 random cases)", mismatches == 0)
    marked = rp.Corpus.build([winner, dump], market={t.mint: np.full(len(t.rows), -20.0) for t in (winner, dump)})
    check("the replay brake skips a cold market, and a subset keeps the reading",
          rp.replay_bot(marked, {**loose, "min_market_roi": -5.0}) == [] and len(rp.replay_bot(marked, loose)) > 0
          and marked.subset(lambda t: t.mint == "WIN").market_roi is not None)
    from strategies.base import in_quiet_hours

    day0 = 1795132800.0  # a UTC midnight
    quiet = {**params, "quiet_utc_from": 7, "quiet_hours": 4}
    night = {**params, "quiet_utc_from": 22, "quiet_hours": 4}
    check("quiet hours: 07:00-10:59 UTC are quiet, 11:00 is not, a window wraps past midnight, 0 hours is off",
          in_quiet_hours(quiet, day0 + 7 * 3600) and in_quiet_hours(quiet, day0 + 10 * 3600 + 3599) and not in_quiet_hours(quiet, day0 + 11 * 3600)
          and not in_quiet_hours(quiet, day0 + 6 * 3600 + 3599) and in_quiet_hours(night, day0 + 1 * 3600) and not in_quiet_hours(night, day0 + 2 * 3600)
          and not in_quiet_hours(params, day0 + 8 * 3600))
    check("a bot with quiet hours opens nothing in them and trades outside them",
          fs.entry(dc_replace(ctx, now=day0 + 8 * 3600), quiet) is None and fs.entry(dc_replace(ctx, now=day0 + 12 * 3600), quiet) is not None
          and fs.entry(dc_replace(ctx, now=day0 + 8 * 3600), params) is not None)
    mismatches = 0
    for _ in range(600):
        c6 = dc_replace(ctx, now=day0 + rng_parity.uniform(0, 86400))
        for bp in (quiet, night):
            mismatches += (summarize(explain_entry("final_stretch", c6, bp))[2] is None) != (fs.entry(c6, bp) is not None)
    check("Thinking-view explanations match entries with quiet hours (1200 random times)", mismatches == 0)
    check("the replay's quiet hours match live: 07-11 UTC masked, the rest not",
          list(rp.quiet_mask(np.array([day0 + h * 3600 + 5 for h in range(24)]), 7, 4)) == [7 <= h < 11 for h in range(24)])

    from execution.parity_executor import PUMP_SUPPLY, top_holder_pct
    from strategies import worst_devs as _wd

    largest = [{"address": "CURVE", "amount": str(120_000_000 * 10**6)}, {"address": "WHALE", "amount": str(420_000_000 * 10**6)},
               {"address": "SMALL", "amount": str(30_000_000 * 10**6)}]
    check("rug guard: the biggest holder leaves out the curve's own account (42% whale found; 3% when the whale is gone; 0 for none)",
          abs(top_holder_pct(largest, {"CURVE"}) - 42.0) < 1e-9 and abs(top_holder_pct(largest[:1] + largest[2:], {"CURVE"}) - 3.0) < 1e-9
          and top_holder_pct([], {"CURVE"}) == 0.0 and PUMP_SUPPLY == 10**15)
    from filters.holder_groups import price_drop_pct, read_holders
    from math_engine.bonding_curve import CurveState as _Curve
    from math_engine.bonding_curve import FeeBps as _Fees
    from math_engine.bonding_curve import quote_sell as _quote_sell

    late = _Curve(virtual_token_reserves=350_000_000_000_000, virtual_sol_reserves=92_000_000_000, real_token_reserves=70_100_000_000_000,
                  real_sol_reserves=62_000_000_000, token_total_supply=1_000_000_000_000_000)  # 73% of the curve
    after_dump = _quote_sell(late, 300 * 10**12, _Fees(protocol=95, creator=30)).after
    real_drop = 100.0 * (1.0 - (after_dump.virtual_sol_reserves / after_dump.virtual_token_reserves)
                         / (late.virtual_sol_reserves / late.virtual_token_reserves))
    crew = [{"address": "CURVE", "amount": str(70 * 10**12)}] + [{"address": f"CREW{i}", "amount": str(30 * 10**12)} for i in range(10)]
    dust = [{"address": f"SMALL{i}", "amount": str(4 * 10**12)} for i in range(9)]
    seen = read_holders(crew + dust, {"CURVE"}, PUMP_SUPPLY, late.virtual_token_reserves)
    check("group dumps: the predicted price fall matches the curve's own quote for the same sale",
          abs(price_drop_pct(300 * 10**12, late.virtual_token_reserves) - real_drop) < 0.01 and 70 < real_drop < 72)
    check("group dumps: ten wallets with 3% each pass the biggest-holder limit but are seen as one group (small wallets and the curve left out)",
          abs(seen.top_pct - 3.0) < 1e-9 and seen.wallets == 10 and abs(seen.group_pct - 30.0) < 1e-9 and abs(seen.group_drop_pct - real_drop) < 0.01)
    check("group dumps: no holders or no curve state gives no reading instead of a made-up one",
          read_holders([], {"CURVE"}, PUMP_SUPPLY, 350 * 10**12).group_drop_pct == 0.0 and read_holders(crew, {"CURVE"}, PUMP_SUPPLY).group_drop_pct is None
          and read_holders(crew, set(), 0).wallets == 0)
    with tempfile.TemporaryDirectory() as tmp_wd:
        real_path = _wd.KNOWLEDGE_PATH
        _wd.KNOWLEDGE_PATH = Path(tmp_wd) / "knowledge.json"
        _wd.KNOWLEDGE_PATH.write_text(__import__("json").dumps({"worst_devs": [{"creator": "BADDEV111", "dumped_or_rugged": 4}]}), encoding="utf-8")
        _wd._cache["checked"] = 0.0
        try:
            guarded = {**params, "skip_worst_devs": True}
            bad = dc_replace(ctx, creator="BADDEV111")
            good = dc_replace(ctx, creator="GOODDEV222")
            worst_ok = (fs.entry(bad, guarded) is None and fs.entry(good, guarded) is not None and fs.entry(bad, params) is not None
                        and summarize(explain_entry("final_stretch", bad, guarded))[2][0] == "dev_record"
                        and summarize(explain_entry("final_stretch", good, guarded))[2] is None)
        finally:
            _wd.KNOWLEDGE_PATH = real_path
            _wd._cache["checked"] = 0.0
    check("worst devs: a flagged creator's coin is skipped with the switch on (and explained), other creators trade, switch off trades", worst_ok)
    aged = {**params, "max_age_s": 300}
    young, old_coin, unknown = (dc_replace(ctx, created_ts=ctx.now - 120), dc_replace(ctx, created_ts=ctx.now - 1200), dc_replace(ctx, created_ts=0.0))
    check("coin age: a coin older than 5 min is skipped (and explained), a young one or one with no launch time trades",
          fs.entry(old_coin, aged) is None and fs.entry(young, aged) is not None and fs.entry(unknown, aged) is not None
          and summarize(explain_entry("final_stretch", old_coin, aged))[2][0] == "age"
          and summarize(explain_entry("final_stretch", young, aged))[2] is None)
    from execution.parity_executor import _closed_status

    check("a position sold by the app's Stop closes as a time exit, not a take-profit", _closed_status("user_stop") == "CLOSED_TIME")
    from types import SimpleNamespace as _NS

    from execution.parity_executor import Position as _Pos
    from execution.parity_executor import TradingEngine as _Engine

    def _pos(pid: str, bot_id: str) -> _Pos:
        return _Pos(position_id=pid, bot_id=bot_id, mint="So11111111111111111111111111111111111111112", mint_key=Pubkey.default(),
                    strategy="final_stretch", venue="PUMPFUN", mode="PAPER_SIMULATE_TX", token_program=Pubkey.default(), signal_ts_ms=0, opened_ts=0.0,
                    entry_progress=80.0, cost_lamports=100_000_000, rent_lamports=0, tokens_initial=1, tokens_remaining=1)

    stub = _NS(bots={"Bot_alive": object()}, positions={"a": _pos("a", "Bot_gone"), "b": _pos("b", "Bot_alive")})
    _Engine._mark_orphans(stub)
    retired = _Engine._exit_decision(stub, stub.positions["a"], 0.0)
    check("a paper position whose bot evolution retired is marked an orphan and sold (bot_retired); kept bots are untouched",
          stub.positions["a"].orphan and not stub.positions["b"].orphan
          and retired is not None and retired.reason == "bot_retired" and not stub.positions["b"].exiting)
    from ipc import quick_settings as _qs3

    check("rug guard settings: biggest-holder limit 15% and skip worst devs by default; the switch reaches every bot's rules",
          _qs3.defaults()["max_holder_pct"] == 15 and _qs3.defaults()["skip_worst_devs"] is True
          and _qs3.apply_to_params(params, _qs3.defaults()).get("skip_worst_devs") is True
          and not _qs3.apply_to_params(params, {**_qs3.defaults(), "skip_worst_devs": False}).get("skip_worst_devs"))
    import asyncio as _aio_guard
    from collections import Counter as _Counter
    from collections import defaultdict as _defaultdict

    from execution.parity_executor import BotAccount as _Bot

    holder_calls: list[int] = []

    bets: list[int] = []

    def _buy_with(changes: dict[str, object], holders: list[dict[str, str]] | None, state: object,
                  tested: tuple[tuple[float, bytes, float], ...] = (), crowd: dict | None = None, key: bool = True,
                  proven: bool = False, strategy: str = "final_stretch", names: tuple[str, ...] = ("Bot_01",)) -> tuple[list[str], list[tuple[str, dict]], list[dict]]:
        """One buy signal through the engine's real entry path, with a faked chain: (bots that bought, skips, what each trade recorded)."""
        bought: list[str] = []
        skips: list[tuple[str, dict]] = []
        reads: list[dict] = []

        class _Paper:
            async def buy_group(self, _mint, _program, requests, _state_now):
                bought.extend(r.key for r in requests)
                bets.extend(r.spend_lamports for r in requests)
                return {r.key: "fill" for r in requests}

        class _Rpc:
            budget = _NS(allowed=lambda *_a: True)

            async def token_largest_accounts(self, _mint, *, subsystem):
                holder_calls.append(1)
                if holders is None:
                    raise RuntimeError("429: Too many requests for a specific RPC call")
                return holders

        class _Cache:
            async def token_program(self, _mint):
                return Pubkey.default()

        eng = object.__new__(_Engine)
        eng.paused = eng.safe_mode = eng.wallet_training = False
        eng.paper, eng.rpc, eng.cache, eng.stats, eng.match = _Paper(), _Rpc(), _Cache(), _Counter(), None
        eng.bots = {n: _Bot(n, strategy, {}, 10**10, proven=proven) for n in names}
        eng.positions, eng.by_mint, eng.paused_bots, eng._holder_cache = {}, _defaultdict(set), set(), {}
        eng.curve_states = {"So11111111111111111111111111111111111111112": (state, 0.0, 0)} if state is not None else {}
        eng.settings = _NS(min_position_sol=0.05, max_position_sol=0.1, bot_portion_sol=1.0, paper_pool_sol=10.0, pool_max_exposure_pct=50.0, has_helius=key)
        eng.wallet_epoch, eng.pool_realized, eng.creators = {}, 0, {}
        eng.crowds = {"So11111111111111111111111111111111111111112": crowd} if crowd is not None else {}
        eng.tested_sales = {"So11111111111111111111111111111111111111112": tested}
        eng._decide = lambda _mint, _bot, key, detail, **_kw: skips.append((key, detail))
        eng._book_entry = lambda *a: reads.append(a[7].as_detail() if a[7] is not None else {})
        real_load = _qs3.load
        _qs3.load = lambda *_a, **_kw: {**_qs3.defaults(), **changes}
        try:
            _aio_guard.run(eng._on_signal({"mint": "So11111111111111111111111111111111111111112", "strategy": strategy, "ts": 0.0,
                                           "bots": [[n, 1.0, 300] for n in names]}))
        finally:
            _qs3.load = real_load
        return bought, skips, reads

    from chain.constants import bonding_curve_pda as _curve_pda

    coin = Pubkey.from_string("So11111111111111111111111111111111111111112")
    on_chain = [{**crew[0], "address": str(associated_token_address(_curve_pda(coin), coin, Pubkey.default()))}, *crew[1:], *dust]
    _buy_with({"max_holder_pct": 100}, dust, late), _buy_with({"max_holder_pct": 100}, dust, late, proven=True), _buy_with({"max_holder_pct": 100, "prove_first": False}, dust, late)
    check("prove it first: an unproven bot bets a fifth, a proven one (or everybody, with the switch off) the normal size", bets == [20_000_000, 100_000_000, 100_000_000])
    guard_on = _buy_with({"max_group_drop_pct": 60}, on_chain, late)
    guard_off = _buy_with({"max_group_drop_pct": 100}, on_chain, late)
    no_state = _buy_with({"max_group_drop_pct": 60}, on_chain, None)
    one_whale = _buy_with({"max_group_drop_pct": 60}, [{"address": "W", "amount": str(200 * 10**12)}], late)
    check("group dumps: the engine does not buy a coin whose big wallets could crash it together, and says why with the numbers",
          guard_on[0] == [] and [k for k, _d in guard_on[1]] == ["skip_holder_group"] and guard_on[1][0][1]["wallets"] == 10
          and guard_on[1][0][1]["limit"] == 60.0 and 70 < guard_on[1][0][1]["group_drop_pct"] < 72)
    check("group dumps: with the limit off, or no curve state to judge by, the bot buys as before and the reading goes with the trade",
          guard_off[0] == ["Bot_01"] and guard_off[1] == [] and guard_off[2][0]["wallets"] == 10 and no_state[0] == ["Bot_01"]
          and no_state[2][0]["group_drop_pct"] is None)
    pair_of = ("Bot_01", "Bot_02")
    check("launch ride: both riders may take the same launch, so each one's record is complete; other twins still take turns",
          sorted(_buy_with({"max_holder_pct": 100}, dust, late, strategy="launch_ride", names=pair_of)[0]) == list(pair_of)
          and len(_buy_with({"max_holder_pct": 100}, dust, late, names=pair_of)[0]) == 1)
    four = ("Bot_01", "Bot_02", "Bot_03", "Bot_04")
    check("pilot bots: as long as they bet small, each gets its own full record; once proven, the limit of bots per coin counts for them too",
          sorted(_buy_with({"max_holder_pct": 100}, dust, late, strategy="pilot", names=four)[0]) == list(four) and len(_buy_with({"max_holder_pct": 100}, dust, late, strategy="pilot", names=four, proven=True)[0]) == 2
          and len(_buy_with({"max_holder_pct": 100, "prove_first": False}, dust, late, strategy="pilot", names=four)[0]) == 2)
    recorded = _Engine._who_holds(_NS(crowds={"m": {"born": True, "sellers_pct": 30.0, "edge": -7.0, "promise": -7.9}}), "m", None, {"edge": 0.4, "promise": 1.1})
    unasked = _Engine._who_holds(_NS(crowds={"m": {"born": True, "sellers_pct": 30.0, "edge": 2.0}}), "m", None, {})
    check("pilot: a trade remembers what was promised when it was decided, not what the pilot thought a second later", (recorded["edge"], recorded["promise"]) == (0.4, 1.1) and "edge" not in unasked and unasked["sellers_pct"] == 30.0)
    check("launch ride: the rug guard, which refuses coins with a big holder, does not stop a ride",
          _buy_with({}, [{"address": "W", "amount": str(400 * 10**12)}], late, strategy="launch_ride")[0] == ["Bot_01"])
    check("group dumps: a single whale is still reported as a whale", one_whale[0] == [] and [k for k, _d in one_whale[1]] == ["skip_whale_holder"])
    from streams.crowd import CrewHistory as _CrewHistory
    from pilot.memory import Memory as _Memory
    from streams.crowd import Crews as _Crews
    from streams.crowd import Crowd as _Crowd
    from streams.crowd import unpack as _unpack

    async def _audit_calls(light: bool) -> tuple[list[str], object]:
        """What the audit asks the chain for, and what it found out. The coin's web page never answers."""
        from filters import token_audit as _audit

        asked: list[str] = []

        class _Asked:
            budget = _NS(used=lambda _what: 0.0)

            async def get_multiple_accounts(self, addresses, **_kw):
                asked.append("accounts")
                return 1, [_NS(data=b"", owner=Pubkey.default()) for _a in addresses]

            async def token_largest_accounts(self, _mint, **_kw):
                asked.append("holders")
                return []

            async def signatures_for_address(self, _address, **_kw):
                asked.append("history")
                return []

        class _SlowPage(_audit.TokenAuditor):
            async def _metadata(self, result, *_a) -> None:
                await _aio_guard.sleep(0.2)
                result.image_cid = "PICTURE"

        real_decode, _audit.decode_mint = _audit.decode_mint, lambda _data, _owner: _NS(authorities_revoked=True, critical_extensions=[], suspicious_extensions=[], supply=10**15)
        real_grace, _audit.METADATA_GRACE_S = _audit.METADATA_GRACE_S, 0.05
        auditor = _SlowPage(_Asked())
        try:
            first = await _aio_guard.wait_for(auditor.audit(coin, creator=whale_key, uri="https://x", light=light, on_page=lambda late: pages.append(late.image_cid)), 5)
            pages.append(first.image_cid)
            await _aio_guard.sleep(0.4)
            return asked, first
        finally:
            _audit.decode_mint, _audit.METADATA_GRACE_S = real_decode, real_grace
            await auditor.aclose()

    pages: list[str] = []
    whale_key = Pubkey.new_unique()
    full_asked, full_audit = _aio_guard.run(_audit_calls(False))
    light_asked, light_audit = _aio_guard.run(_audit_calls(True))
    check("audit: a coin's web page that does not answer no longer holds back the facts a buy waits for",
          full_audit.authorities_revoked is True and sorted(full_asked) == ["accounts", "history", "history", "holders"])
    check("audit: when the page answers later, the copycat check still gets it", pages == ["", "PICTURE", "", "PICTURE"])
    check("audit without a Helius key: it only asks the free server for what the coin's trades cannot tell", light_asked == ["accounts"] and light_audit.authorities_revoked is True)

    def _ledger(*wallets: tuple[int, int], from_birth: bool = True) -> dict:
        """A coin's own count: (tokens bought, tokens sold later) per wallet, in millions."""
        book, left = _Crowd(from_birth=from_birth), 793_100_000 * 10**6
        for i, (bought_m, sold_m) in enumerate(wallets):
            for amount, is_buy in ((bought_m, True), (sold_m, False)):
                if amount:
                    left += -amount * 10**12 if is_buy else amount * 10**12
                    book.on_trade(bytes([i + 1]) * 32, is_buy, amount * 10**12, left)
        return book.read()

    whale_book, calm_book = _ledger((200, 0), (5, 5)), _ledger((20, 5), (15, 0), (5, 5))
    check("rug guard without a Helius key: when the server refuses to list holders, the bot's own count finds the whale",
          [k for k, _d in _buy_with({}, None, late, crowd=whale_book)[1]] == ["skip_whale_holder"]
          and _buy_with({}, None, late, crowd=calm_book)[0] == ["Bot_01"] and calm_book["top_pct"] == 1.5 and calm_book["big_wallets"] == 2)
    holder_calls.clear()
    no_key = _buy_with({}, None, late, crowd=whale_book, key=False)
    check("rug guard without a Helius key: it does not even ask, the refused request used to cost 2 seconds before every buy",
          [k for k, _d in no_key[1]] == ["skip_whale_holder"] and holder_calls == [])

    import base64 as _b64

    from chain.pump_state import pump_codec as _codec
    from streams.helius_processed_ws import DRY_RUN_SIGNATURE as _DRY_RUN
    from streams.helius_processed_ws import HeliusStream as _Stream

    from ipc.bus import MsgKind as _Kind
    from streams.universe import MarketService as _Market

    def _trade_message(signature: str, *trades: tuple[Pubkey, int]) -> dict:
        """One transaction's log message the way the node sends it: (wallet, base units of `coin` sold; below zero = bought) per trade."""
        blank, logs = {"pubkey": Pubkey.default(), "bool": False, "string": ""}, []
        for wallet, sold in trades:
            fields = {f["name"]: blank.get(f["type"], 0) if isinstance(f["type"], str) else [] for f in _codec().types["TradeEvent"]["type"]["fields"]}
            fields |= {"mint": coin, "user": wallet, "is_buy": sold < 0, "token_amount": abs(sold), "sol_amount": 10**9,
                       "virtual_token_reserves": late.virtual_token_reserves, "virtual_sol_reserves": late.virtual_sol_reserves,
                       "real_token_reserves": late.real_token_reserves, "real_sol_reserves": late.real_sol_reserves}
            raw = _codec().event_disc["TradeEvent"] + _codec()._encode({"defined": {"name": "TradeEvent"}}, fields)
            logs.append("Program data: " + _b64.b64encode(raw).decode())
        return {"context": {"slot": 7}, "value": {"signature": signature, "err": None, "logs": logs}}

    heard: list[tuple[str, int]] = []
    warned: list[tuple[object, dict]] = []
    whale, checker = Pubkey.new_unique(), Pubkey.new_unique()

    async def _hear(ticks, _slot, signature, _key) -> None:
        heard.extend((signature, t.token_amount) for t in ticks)

    async def _feed_messages(listener) -> None:
        stream = _Stream("wss://unused", None, name="test", on_curve=None, on_trades=_hear, on_tested=listener)
        for message in (_trade_message(_DRY_RUN, (whale, 267 * 10**12)), _trade_message("RealSale", (whale, 30 * 10**12)),
                        _trade_message(_DRY_RUN, (checker, -90 * 10**12), (checker, 90 * 10**12)), _trade_message(_DRY_RUN, (checker, 3 * 10**12))):
            await stream._handle_logs("logs:x", message)

    _aio_guard.run(_feed_messages(None))
    check("live feed: a sale somebody only tested (never sent) is not taken for a real one", _DRY_RUN == "1" * 64 and heard == [("RealSale", 30 * 10**12)])
    apps_heard: list[int] = []

    async def _which_app() -> None:
        async def _note(ticks, _slot, _signature, _key) -> None:
            apps_heard.extend(t.app for t in ticks)

        stream = _Stream("wss://unused", None, name="test", on_curve=None, on_trades=_note)
        for program in ("GMgnVFR8Jb39LoXsEVzb3DvBy3ywCmdmJquHUy1Lrkqb", None):
            message = _trade_message("RealSale", (whale, 30 * 10**12))
            message["value"]["logs"] = ([f"Program {program} invoke [1]"] if program else []) + [line for line in message["value"]["logs"] if line.startswith("Program data")]
            await stream._handle_logs("logs:x", message)

    _aio_guard.run(_which_app())
    check("live feed: every trade says which trading program it went through", apps_heard == [4, 0])
    market_stub = _NS(records={coin: _NS(progress=80.0)}, _event=lambda kind, body: warned.append((kind, body)))
    _aio_guard.run(_feed_messages(lambda *message: _Market._on_tested_trades(market_stub, *message)))
    check("tested sales: a big one is passed on as a warning; a buy-and-sell check, a tiny one and a real sale are not",
          [k for k, _b in warned] == [_Kind.TESTED_SALE] and warned[0][1]["pct"] == 26.7 and warned[0][1]["wallet"] == str(whale)
          and warned[0][1]["mint"] == str(coin) and warned[0][1]["progress"] == 80.0)

    def _react(*, switch: bool = True, age_s: float = 1.0, params: dict | None = None, pct: float = 26.7, creator: bool = False) -> list[str]:
        """The warning reaches the engine while a bot holds the coin: why it sold (nothing when it kept the coin)."""
        sold: list[str] = []
        eng = object.__new__(_Engine)
        eng.match, eng.stats, eng.tested_sales = None, _Counter(), _defaultdict(list)
        eng.creators = {str(coin): bytes(whale)} if creator else {}
        eng.bots, eng.positions = {"Bot_01": _Bot("Bot_01", "final_stretch", params or {}, 10**10)}, {"p": _pos("p", "Bot_01")}
        eng.by_mint = {str(coin): {"p"}}
        eng._events = _NS(poll=lambda _n: [(_Kind.TESTED_SALE, 0, {**warned[0][1], "pct": pct, "ts": 1000.0 - age_s})])
        eng._exit, eng._spawn = lambda _held, decision: sold.append(decision.reason), lambda _job: None
        real_load = _qs3.load
        _qs3.load = lambda *_a, **_kw: {**_qs3.defaults(), "act_on_tested_sales": switch}
        try:
            eng._consume_events(1000.0)
        finally:
            _qs3.load = real_load
        return sold

    check("tested sales: a bot that would panic on the real sale sells at once; a small one only scares it when the creator tests it",
          _react() == ["reflex_tested_sale"] and _react(pct=1.0) == [] and _react(pct=1.0, creator=True) == ["reflex_tested_sale"]
          and _react(params={"reflex_sell_pct_supply": 30.0}) == [])
    check("tested sales: an old warning changes nothing, and neither does any while the switch is off, which it is by default",
          _react(age_s=120) == [] and _react(switch=False) == [] and _qs3.defaults()["act_on_tested_sales"] is False)

    def _buy_after(seconds: float, pct: float, *, switch: bool = True) -> tuple[list[str], list[str]]:
        bought, skips, _reads = _buy_with({"max_holder_pct": 100, "act_on_tested_sales": switch}, dust, late,
                                          ((__import__("time").time() - seconds, bytes(whale), pct),))
        return bought, [k for k, _d in skips]

    check("tested sales: no bot buys within a minute of one (and says why), after that it buys again; small ones and the switch off do not stop it",
          _buy_after(20, 26.7) == ([], ["skip_tested_sale"]) and _buy_after(90, 26.7) == (["Bot_01"], []) and _buy_after(20, 1.0) == (["Bot_01"], [])
          and _buy_after(20, 26.7, switch=False) == (["Bot_01"], []))

    from chain.pump_state import TradeTick as _TradeTick
    from streams import universe as _uni
    from streams.helius_processed_ws import SparedStream as _Spared
    from streams.feed_lag import FeedLag as _FeedLag
    from streams.operators import Operators as _Operators

    def _follow_coin(trades: list[tuple[int, bool, float]], *, announce: bool = True, found_late: bool = False) -> tuple[object, list, list[tuple[object, dict]]]:
        """A coin's life through the market process: announced, then (wallet, buys?, SOL) trades. (service, ticks sent on, events)"""
        ticks, events = [], []
        svc = object.__new__(_Market)
        svc.cfg, svc.records, svc._followed, svc.public_logs = _uni.UniverseConfig(), {}, set(), _Spared("wss://unused", None, name="t", on_curve=None, on_trades=None)
        svc.forgotten, svc.discovered = {}, 0
        svc.crews, svc._dump_times, svc._watching_since, svc.operators, svc.lag = _Crews(), __import__("collections").deque(), 0.0, _Operators(), _FeedLag()
        svc.creator_launches, svc.tracked_wallets, svc._seen_sigs, svc.slot = _defaultdict(__import__("collections").deque), set(), __import__("collections").OrderedDict(), 5
        svc.bus = _NS(ticks=_NS(publish=ticks.append))
        svc.jobs = _NS(start=lambda job: job.close())
        svc.collector, svc.memory = _NS(over=lambda watch, crash_slot=0: False), _Memory()
        svc._event = lambda kind, body: events.append((kind, body))

        async def _live() -> None:
            svc._tier_wake = _aio_guard.Event()
            creator = Pubkey.from_bytes(bytes([99]) * 32)
            vs, vt = 30.0, 1_073_000_000 * 10**6
            if found_late:
                svc.records[coin] = _uni.TokenRecord(mint=coin, curve=coin, created_ts=0.0)
            if announce:
                await svc._on_new_token({"mint": str(coin), "traderPublicKey": str(creator), "initialBuy": 20_000_000.0, "bondingCurveKey": str(_curve_pda(coin))})
            for n, (wallet, buys, sol_in) in enumerate(trades):
                new_vs = vs + (sol_in if buys else -sol_in)
                new_vt = int(32_190_000_000 * 10**15 // int(new_vs * 1e9))
                after = CurveState(new_vt, int(new_vs * 1e9), new_vt - 279_900_000 * 10**6, int((new_vs - 30) * 1e9), 10**15)
                tick = _TradeTick(coin, Pubkey.from_bytes(bytes([wallet]) * 32), buys, int(sol_in * 1e9), abs(new_vt - vt), 0, after, 0, 0, 95, 30, "", Pubkey.default(), False)
                await svc._on_trades([tick], 100 + n, f"sig{n}", "")
                await svc._on_trades([tick], 100 + n, f"sig{n}", "")  # the spare connection says it again
                vs, vt = new_vs, new_vt

            svc._woken = svc._tier_wake.is_set()

        _aio_guard.run(_live())
        return svc, ticks, events

    rising = [(1, True, 5.0), (2, True, 5.0), (3, True, 5.0), (2, False, 2.0), (4, True, 25.0), (5, True, 10.0), (3, False, 1.0), (6, True, 5.0)]
    tiny_svc, tiny_ticks, tiny_events = _follow_coin(rising[:3])
    full_svc, full_ticks, full_events = _follow_coin(rising)
    crowd_events = [b for k, b in full_events if k == _Kind.CROWD]
    pre_audits = [b for k, b in full_events if k == _Kind.AUDIT]
    trade_ticks = [t for t in full_ticks if int(t["token_amount"]) > 0]
    check("coins from birth: a new coin is followed at once, and while it is tiny its trades wait instead of flooding the bots",
          tiny_svc._followed == {coin} and not [t for t in tiny_ticks if int(t["token_amount"]) > 0] and len(tiny_svc.records[coin].backlog) == 3
          and not [k for k, _b in tiny_events if k == _Kind.CROWD])
    check("coins from birth: once it takes off every trade since birth is handed over, in order and each one once",
          len(trade_ticks) == 8 and [int(t["slot"]) for t in trade_ticks] == list(range(100, 108)) and full_svc.records[coin].backlog is None
          and [int(t["ts_ns"]) for t in trade_ticks] == sorted(int(t["ts_ns"]) for t in trade_ticks))
    last_read = full_svc.records[coin].crowd.read()
    check("coins from birth: the crowd is counted right (7 wallets with the creator, 2 of them ever sold)",
          crowd_events and crowd_events[0]["born"] is True and last_read["traders"] == 7 and last_read["sellers_pct"] == 28.6
          and last_read["creator_pct"] == 2.0 and last_read["early_pct"] == 0.0)
    check("coins from birth: the bots get the holder facts from the trades at once instead of waiting seconds for the on-chain audit",
          len(pre_audits) == 1 and pre_audits[0]["preliminary"] and pre_audits[0]["dev_pct"] == 2.0 and pre_audits[0]["authorities_revoked"] is True)

    # a real launch from 2026-12-23: the CreateEvent, and the creator buying 40% of the supply in the same transaction
    LAUNCH_LOGS = [
        "Program data: G3KpTd7rY3YFAAAAQ2xhd2QFAAAAQ2xhd2RQAAAAaHR0cHM6Ly9pcGZzLmlvL2lwZnMvYmFma3JlaWd3NHphZ3V3bTNsMnIycXh6dnV1djdpZzc2dGR0ZjRydHo0dG5ydnpkenVlYjN1YWRlZWE72aCWuKojga/KbAYsUBx9NLC2XnI+h16Z7meSbKtc7943zcLraRwFKMauirCuozandAxn2eDI6eL6ZnOd8QxNMaSLBij1lSGKRMlUDAU175A2QgaHGAeTifOypkgCM10xpIsGKPWVIYpEyVQMBTXvkDZCBocYB5OJ87KmSAIzXdYALGsAAAAAABDYR+PPAwAArCP8BgAAAAB4xftR0QIAAIDGpH6NAwAG3fbh7nWP3hhCXbzkbM3athr8TYO5DSf+vfko2KGL/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAArCP8BgAAAAAAAAAAAAAAAAA=",
        "Program data: vdt/007mYe472aCWuKojga/KbAYsUBx9NLC2XnI+h16Z7meSbKtc7xVBFi8EAAAANgouHZNtAQABMaSLBij1lSGKRMlUDAU175A2QgaHGAeTifOypkgCM13WACxrAAAAABXtOSsLAAAAygWqKlBiAgAVQRYvBAAAAMptl96+YwEAF2yyhLW8UJXMNDAWk+LPaOIiS0GMY5xFyKaFWGhaCG1fAAAAAAAAACjiLAoAAAAAMaSLBij1lSGKRMlUDAU175A2QgaHGAeTifOypkgCM10eAAAAAAAAAEOYNgMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAwAAAGJ1eQAAAAAAAAAAAAAAAAAAAAAAiBMAAAAAAAAUcRYFAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABVBFi8EAAAAFe05KwsAAAAVQRYvBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
    ]

    def _launch(order: tuple[str, ...]) -> tuple[object, list, list]:
        """The same launch told by the chain and / or PumpPortal, in this order, then a stranger's buy. (service, new-coin messages, jobs)"""
        from solders.signature import Signature as _Signature

        from streams.helius_processed_ws import LAUNCHES as _LAUNCHES, MARKET as _MARKET, HeliusStream as _Stream

        news, jobs = [], []
        svc = object.__new__(_Market)
        svc.memory = _Memory()
        svc.cfg, svc.records, svc._followed, svc.public_logs = _uni.UniverseConfig(), {}, set(), _Spared("wss://unused", None, name="t", on_curve=None, on_trades=None)
        svc.forgotten, svc.discovered = {}, 0
        svc.crews, svc._dump_times, svc._watching_since, svc.operators, svc.lag = _Crews(), __import__("collections").deque(), 0.0, _Operators(), _FeedLag()
        svc.creator_launches, svc.tracked_wallets, svc._seen_sigs, svc.slot = _defaultdict(__import__("collections").deque), set(), __import__("collections").OrderedDict(), 5
        svc.bus, svc._event = _NS(ticks=_NS(publish=lambda _t: None)), lambda kind, body: news.append(body) if kind == _Kind.NEW_TOKEN else None
        svc.jobs = _NS(start=lambda job: (jobs.append(job.__name__), job.close()))
        clawd, maker = "52dXScXoeEY7nK2KMVsZYfMh4rfdAA6EQbas1vSdpump", "4LnVzhGbVDQ8p7wmaFrZeQETn5LxYmft27o7qmjEv3tp"

        async def _tell() -> None:
            svc._tier_wake = _aio_guard.Event()
            stream = _Stream("wss://unused", None, name="t", on_curve=None, on_trades=svc._on_trades, on_launch=svc._on_launch)
            for who in order:
                if who == "portal":
                    await svc._on_new_token({"mint": clawd, "traderPublicKey": maker, "initialBuy": 401_953_593.887286, "vSolInBondingCurve": 47.969856789,
                                             "vTokensInBondingCurve": 671_046_406.112714, "signature": "LAUNCH"})
                else:
                    sig = {"chain": "LAUNCH", "market": "LAUNCH", "tested": str(_Signature.default()), "failed": "F"}[who]
                    await stream._handle_logs(_MARKET if who == "market" else _LAUNCHES, {"context": {"slot": 50}, "value": {"signature": sig, "err": {"x": 1} if who == "failed" else None, "logs": LAUNCH_LOGS}})
            rec = svc.records.get(Pubkey.from_string(clawd))
            if rec is not None:  # 100 M more tokens were gone by the time we could listen
                after = CurveState(560_000_000 * 10**6, 57_480_000_000, 280_100_000 * 10**6, 27_480_000_000, 10**15)
                await svc._on_trades([_TradeTick(rec.mint, Pubkey.new_unique(), True, 10**9, 11_046_406 * 10**6, 0, after, 0, 0, 95, 30, "", Pubkey.default(), False)], 51, "next", "")

        _aio_guard.run(_tell())
        return svc, news, jobs

    told = [_launch(order) for order in (("chain", "chain", "portal", "market"), ("portal", "chain", "market"), ("chain",), ("market", "chain"), ("portal",))]
    told_reads = [next(iter(svc.records.values())).crowd.read() for svc, *_ in told]
    check("new coins: a launch heard from the chain, from PumpPortal or from both is one coin, and its creator's buy counts once",
          all(len(s.records) == 1 and {n["sig"] for n in news} == {"LAUNCH"} and len(s._followed) == 1 for s, news, _j in told)
          and all(r["traders"] == 2 and r["creator_pct"] == 40.2 for r in told_reads))
    check("new coins: what was gone after the first blocks counts as early, the same whether we heard the launch itself or came a moment later",
          [r["early_pct"] for r in told_reads] == [51.3, 51.3, 51.3, 51.3, 50.2])
    check("new coins: the start of a coin is fetched only when we never heard its launch",
          [j for _s, _n, j in told] == [[], [], [], [], ["_complete_birth"]] and next(iter(told[4][0].records.values())).first_sig == "next")
    check("new coins: what its creator paid is told once, as soon as the chain says it; PumpPortal alone does not know",
          [[round(n["launch_sol"], 2) for n in news] for _s, news, _j in told] == [[17.97], [0.0, 17.97], [17.97], [17.97], [0.0]]
          and told[0][1][0]["token_program"].startswith("Tokenz"))
    check("new coins: launches that failed or were only tested are not coins", _launch(("failed", "tested"))[0].records == {})

    def _dead(progress: float, age: float, silent: float, **changes: object) -> bool:
        rec = _uni.TokenRecord(mint=coin, curve=coin, created_ts=10_000.0 - age, progress=progress, last_trade_ts=10_000.0 - silent, following=True)
        for key, value in changes.items():
            setattr(rec, key, value)
        return _Market._gone_nowhere(_NS(cfg=_uni.UniverseConfig()), rec, 10_000.0)

    check("coins from birth: a coin that went nowhere is dropped; a young one, one still trading, a big one and one a bot holds are kept",
          _dead(5, 600, 400) and _dead(12, 3700, 1) and not _dead(5, 100, 100) and not _dead(12, 600, 5) and not _dead(40, 3000, 900) and _dead(40, 3000, 2000)
          and not _dead(5, 600, 400, sticky={"pos:x"}) and _dead(99, 60, 1, tier=_uni.Tier.MIGRATED))
    late_svc, _late_ticks, late_events = _follow_coin(rising[:4], announce=False)
    check("coins from birth: trades of a tiny coin the bot never saw being born change nothing", late_svc.records == {} and late_events == [])
    old_svc, old_ticks, old_events = _follow_coin(rising, announce=False, found_late=True)
    check("whole market: trades of a coin nobody follows keep its price right without bothering the bots, and wake them when it gets far",
          old_ticks == [] and old_events == [] and round(old_svc.records[coin].progress) == 61 and old_svc._woken and old_svc.records[coin].state_exact and old_svc.records[coin].crowd is None)


    def _after_an_hour() -> tuple[set, set, bool, bool]:
        """A coin that died two hours ago, one that died just now, a dead one a bot still holds and a living one: who is remembered, and whether the
        forgotten one comes back as a new coin when somebody trades it again, as one the bot has never heard of does."""
        svc, now = object.__new__(_Market), __import__("time").time()
        svc.memory = _Memory()
        svc.cfg, svc.forgotten, svc.discovered, svc._watching_since = _uni.UniverseConfig(), {}, 0, now - 600
        names = {n: Pubkey.new_unique() for n in ("old", "fresh", "held", "alive")}
        svc.records = {k: _uni.TokenRecord(mint=k, curve=k, created_ts=now - 9000, tier=_uni.Tier.COLD if n == "alive" else _uni.Tier.DEAD,
                                           tier_since=now - (60 if n == "fresh" else 7200), sticky={"pos:x"} if n == "held" else set()) for n, k in names.items()}
        svc._forget_dead_coins(now)
        after = CurveState(400_000_000 * 10**6, 80_475_000_000, 120_100_000 * 10**6, 50_475_000_000, 10**15)
        trade = lambda mint, state=after: _TradeTick(mint, mint, True, 10**9, 10**12, 0, state, 0, 0, 95, 30, "", Pubkey.default(), False)  # noqa: E731
        stranger, tiny = Pubkey.new_unique(), CurveState(10**15, 32_190_000_000, 720 * 10**12, 2_190_000_000, 10**15)
        found, back = svc._discover(trade(stranger)), svc._discover(trade(names["old"]))
        known = found is not None and svc.records[stranger].created_ts < now - 3600 and svc.discovered == 1 and svc._discover(trade(Pubkey.new_unique(), tiny)) is None
        return {n for n, k in names.items() if k in svc.records}, {n for n, k in names.items() if k in svc.forgotten}, back is not None, known

    check("long runs: dead coins are forgotten after an hour, except one a bot still holds, and are not taken for new ones later",
          _after_an_hour()[:3] == ({"fresh", "held", "alive"}, {"old"}, False))
    check("whole market: a coin from before the start is found by its trades once it is far enough, and never taken for a newborn", _after_an_hour()[3])
    from math_engine.worker import MathWorker as _Worker

    helper = object.__new__(_Worker)
    helper.tokens = {}
    from math_engine import worker as _wk

    def _buys_when(slow: bool, age_s: float) -> bool:
        """Does a worker still look for buys when the market process said this about its feed?"""
        w, real_status = object.__new__(_Worker), _wk.read_status
        w._slow, w._slow_checked = False, 0.0
        _wk.read_status = lambda _name: {"slow": slow, "ts": __import__("time").time() - age_s}
        try:
            return not w._feed_is_slow(1000.0)
        finally:
            _wk.read_status = real_status

    check("slow internet: no new trades while the feed is behind", _buys_when(False, 1) and not _buys_when(True, 1) and _buys_when(True, 600))
    check("long runs: a coin the bot only heard of by name is forgotten too", __import__("time").time() - helper._token(bytes(32)).last_seen < 5)

    def _curve_at(v_sol: float) -> CurveState:
        """A normal coin's curve holding ``v_sol`` virtual SOL."""
        vs, vt = int(v_sol * 1e9), int(32_190_000_000 * 10**15 // int(v_sol * 1e9))
        return CurveState(vt, vs, vt - 279_900_000_000_000, vs - 30_000_000_000, 10**15)

    def _wallet(n: int) -> bytes:
        return n.to_bytes(32, "big")

    def _life(buyers: range, sellers: range, crews: object, *, blocks: int = 1, fall: float = 0.7) -> tuple[_Crowd, frozenset | None]:
        """One coin: these wallets buy one per block, then these sell within ``blocks`` blocks while the price falls. (ledger, the dump it saw)"""
        book, seen_dump, block = _Crowd(from_birth=True), None, 0
        for block, w in enumerate(buyers, 1):
            book.on_trade(_wallet(w), True, 10**12, 5 * 10**14, slot=block, price=1.0, crews=crews)
        for k, w in enumerate(sellers):
            price = 1.0 - fall * (k + 1) / len(sellers)
            seen_dump = book.on_trade(_wallet(w), False, 10**12, 6 * 10**14, slot=block + 1 + k * blocks // max(1, len(sellers)), price=price, crews=crews) or seen_dump
        return book, book.on_trade(_wallet(999_999), True, 10**12, 6 * 10**14, slot=block + 99, price=1.0 - fall, crews=crews) or seen_dump

    check("crash crews: many wallets selling in one block while the price collapses is a mass dump; spread out, few or harmless sales are not",
          _life(range(1, 60), range(1, 50), None)[1] == frozenset(_wallet(w) for w in range(1, 50)) and _life(range(1, 60), range(1, 50), None, blocks=30)[1] is None
          and _life(range(1, 60), range(1, 12), None)[1] is None and _life(range(1, 60), range(1, 50), None, fall=0.1)[1] is None)
    known = _Crews()
    for bystander_coin in range(6):  # wallet 40 trades everything and is only unlucky to sell in the crash's second
        _life(range(40, 41), range(0), known)
    crashed_book, crashed_by = _life(range(1, 60), range(1, 51), known)
    known.dumped(crashed_by or ())
    second, _dump = _life(range(20, 80), range(0), known)
    check("crash crews: the wallets of a crash are recognised in the next coin they buy, somebody who just sold in that second is not",
          crashed_book.read()["crew_pct"] == 0.0 and len(known) == 50 and second.crew == {_wallet(w) for w in range(20, 51) if w != 40}
          and second.read()["crew_pct"] == round(100 * 30 / 61, 1))
    pieces = known.pack(crashed_by or ())
    again = _Crews()
    again.restore(pieces)
    check("crash crews: they are remembered across a restart, in pieces that fit the bus",
          len(pieces) == 2 and max(len(x) for x in pieces) < 1900 and sorted(w for x in pieces for w, _n in _unpack(x)) == sorted(crashed_by or ())
          and _life(range(20, 80), range(0), again)[0].crew == second.crew)
    past = _CrewHistory([(1000.0, _wallet(1), 1), (2000.0, _wallet(1), 9), (1000.0, _wallet(2), 1)])
    judged_at = {}
    for at in (999.0, 1500.0, 2500.0):
        past.now = at
        judged_at[at] = (past.is_crew(_wallet(1)), past.is_crew(_wallet(2)), past.is_crew(_wallet(3)))
    check("crash crews: a replay only knows what the bot knew at that moment", judged_at == {999.0: (False, False, False), 1500.0: (True, True, False), 2500.0: (False, True, False)})

    async def _crash_through_the_bot(path: Path) -> tuple[list[dict], int, float]:
        """Live trades of a crash through the market process, its events into the database, and a restarted market process reading them back."""
        from db.schema import open_writer
        from trainer.tournament import TrainerService

        svc, said = object.__new__(_Market), []
        svc.memory = _Memory()
        svc.cfg, svc.crews, svc._event, svc._followed = _uni.UniverseConfig(), _Crews(), lambda kind, body: said.append((kind, body)), set()
        svc._dump_times, svc._watching_since, svc.operators, svc.lag = __import__("collections").deque(), 0.0, _Operators(), _FeedLag()
        svc.creator_launches, svc.tracked_wallets, svc._seen_sigs, svc.slot = _defaultdict(list), set(), __import__("collections").OrderedDict(), 1
        svc._hand_over, svc._tier_wake = lambda *_a: None, _aio_guard.Event()
        svc.jobs, svc.public_logs = _NS(start=lambda job: job.close()), _Spared("wss://unused", None, name="t", on_curve=None, on_trades=None)
        svc.records = {coin: _uni.TokenRecord(mint=coin, curve=coin, created_ts=0.0, crowd=_Crowd(from_birth=True), following=True)}
        steps = [(w, True, 60 + w / 4, w) for w in range(1, 46)] + [(w, False, 71 - w * 0.8, 100) for w in range(1, 46)] + [(77, True, 36.0, 200)]
        for n, (w, buys, v_sol, block) in enumerate(steps):
            tick = _TradeTick(coin, Pubkey.from_bytes(_wallet(w)), buys, 10**8, 10**12, 0, _curve_at(v_sol), 0, 0, 95, 30, "", Pubkey.default(), False)
            await svc._on_trades([tick], block, f"s{n}", "")
        dumps = [b for k, b in said if k == _Kind.MASS_DUMP]
        conn = await open_writer(path)
        try:
            for body in [*dumps, *dumps]:  # a restarted trainer reads the last events again
                await TrainerService._write_event(_NS(conn=conn), _Kind.MASS_DUMP, body)
            await conn.commit()
        finally:
            await conn.close()
        fresh = object.__new__(_Market)
        fresh.memory = _Memory()
        fresh.settings, fresh.cfg, fresh.crews, fresh.records, fresh.creator_launches = _NS(db_path=path), _uni.UniverseConfig(), _Crews(), {}, _defaultdict(list)
        fresh._dump_times, fresh.operators = __import__("collections").deque(), _Operators()
        fresh.restore_registry()
        return dumps, len(fresh.crews), svc.records[coin].crowd.read()["crew_pct"]

    with tempfile.TemporaryDirectory() as tmp_crew:
        crash_events, remembered, _own = _aio_guard.run(_crash_through_the_bot(Path(tmp_crew) / "t.sqlite3"))
    check("crash crews: a live crash goes from the trades to the database, once, and a restarted bot still knows all 45 wallets",
          [e["part"] for e in crash_events] == [0, 1] and remembered == 45 and crash_events[0]["slot"] == 100)

    async def _fetch_birth(answers: bool) -> tuple[dict, list]:
        """The creator's announced buy, two later trades, then the first block arrives from the chain: creator 20 M, an insider 150 M who sells 10 M."""
        sent: list = []
        insider, creator = Pubkey.new_unique(), Pubkey.from_bytes(bytes([99]) * 32)

        def _tx(user: Pubkey, sold: int, slot: int) -> dict:
            return {"slot": slot, "meta": {"logMessages": _trade_message("x", (user, sold))["value"]["logs"]}}

        txs = {"make": _tx(creator, -20 * 10**12, 50), "in": _tx(insider, -150 * 10**12, 50), "out": _tx(insider, 10 * 10**12, 51)}

        class _Chain:
            budget = _NS(allowed=lambda *_a: True)

            async def signatures_for_address(self, _curve, *, before, **_kw):
                if not answers:
                    raise RuntimeError("429")
                return [{"signature": "out"}, {"signature": "lost", "err": {"x": 1}}, {"signature": "in"}, {"signature": "make"}] if before == "sig0" else []

            async def get_transaction(self, signature, **_kw):
                return txs[signature]

        svc = object.__new__(_Market)
        svc.memory = _Memory()
        svc.rpc, svc.crews, svc.bus = _Chain(), _Crews(), _NS(ticks=_NS(publish=sent.append))
        rec = _uni.TokenRecord(mint=coin, curve=coin, created_ts=0.0, crowd=_Crowd(from_birth=True), first_sig="sig0")
        rec.crowd.created(bytes(creator), 20 * 10**12)
        rec.crowd.on_trade(_wallet(1), True, 10**12, 6 * 10**14, slot=60)
        rec.crowd.on_trade(_wallet(2), True, 10**12, 6 * 10**14, slot=61)
        await svc._complete_birth(rec)
        return rec.crowd.read(), sent

    whole, birth_ticks = _aio_guard.run(_fetch_birth(True))
    without, no_ticks = _aio_guard.run(_fetch_birth(False))
    check("coins from birth: the insiders of the first block are fetched by name, the creator is not counted twice, and the recording starts at the start",
          whole["traders"] == 4 and whole["creator_pct"] == 2.0 and whole["top_pct"] == 14.0 and whole["sellers_pct"] == 25.0
          and [int(t["slot"]) for t in birth_ticks] == [50, 50, 51] and all(int(t["flags"]) & 128 for t in birth_ticks))
    check("coins from birth: when the server does not answer, the ledger stays as it was", without["traders"] == 3 and without["creator_pct"] == 2.0 and no_ticks == [])

    async def _two_connections() -> list[list[str]]:
        """What each connection listens to: at the start, after the first is cut while the other is there, and after a cut with nobody there."""
        pair = _Spared("wss://unused", None, name="t", on_curve=None, on_trades=_hear)
        jobs = lambda: ["+".join(sorted(k.split(":")[0] for k in s._desired)) for s in pair.streams]  # noqa: E731
        await pair.watch_market()
        await pair.watch_coin(coin, coin)
        seen = [jobs()]
        pair.streams[1].connected.set()
        await pair._take_over(pair.streams[0])
        seen.append(jobs())
        await pair._take_over(pair.streams[0])  # the second one is cut: nothing changes
        await pair._take_over(pair.streams[1])  # the first one is cut while the other is away: it keeps the job
        seen.append(jobs())
        await pair.unwatch_coin(coin)
        return [*seen, jobs(), [str(pair.takeovers)]]

    check("whole market: one connection hears everything, the other the coins that matter, and when the free server cuts one they swap",
          _aio_guard.run(_two_connections()) == [["market", "logs"], ["logs", "market"], ["logs", "market"], ["", "market"], ["1"]])

    async def _two_servers() -> list[list[str]]:
        """The market is on a server 28 blocks behind the other one: what both connections listen to, look by look."""
        pair = _Spared("wss://unused", None, name="t", on_curve=None, on_trades=_hear)
        slow, fast = pair.streams
        jobs = lambda: ["+".join(sorted(k.split(":")[0] for k in s._desired)) for s in pair.streams]  # noqa: E731
        await pair.watch_market()
        await pair.watch_coin(coin, coin)
        for s, tip in ((slow, 1000), (fast, 1028)):
            s.connected.set()
            s.tip = tip
        await pair.prefer_faster()
        await pair.prefer_faster()
        seen = [jobs()]  # two looks are not enough: it could be a hiccup
        await pair.prefer_faster()
        seen.append(jobs())  # both are heard now...
        slow.tip = 1033
        await pair.prefer_faster()
        seen.append(jobs())  # ...still: the slow one has not told everything the fast one started with
        slow.tip = 1034
        await pair.prefer_faster()
        seen.append(jobs())
        slow.tip = fast.tip = 1050  # equal servers: it stays where it is
        for _ in range(5):
            await pair.prefer_faster()
        return [*seen, jobs(), [str(pair.switches)]]

    check("whole market: it moves to the server that is ahead, and hears both until nothing is missing",
          _aio_guard.run(_two_servers()) == [["market", "logs"], ["market", "logs+market"], ["market", "logs+market"], ["logs", "market"], ["logs", "market"], ["1"]])

    async def _cut_while_moving(which: int) -> list[str]:
        """One of the two is cut while both are heard (0: the slow one, 1: the fast one)."""
        pair = _Spared("wss://unused", None, name="t", on_curve=None, on_trades=_hear)
        await pair.watch_market()
        await pair.watch_coin(coin, coin)
        for s, tip in zip(pair.streams, (1000, 1028), strict=True):
            s.connected.set()
            s.tip = tip
        for _ in range(3):
            await pair.prefer_faster()
        pair.streams[which].connected.clear()
        await pair._take_over(pair.streams[which])
        return ["+".join(sorted(k.split(":")[0] for k in s._desired)) for s in pair.streams]

    check("whole market: a cut in the middle of the move leaves one connection with everything and one with the coins that matter",
          _aio_guard.run(_cut_while_moving(0)) == ["logs", "market"] and _aio_guard.run(_cut_while_moving(1)) == ["market", "logs"])
    holed = _Crowd(from_birth=True, born_slot=1)
    left = 793_100_000 * 10**6
    for n in range(1, 41):
        left -= 5_000_000 * 10**6
        if n not in (20, 21):  # two trades fell into a hole between two servers
            holed.on_trade(_wallet(n), True, 5_000_000 * 10**6, left, slot=n)
        if n == 19:
            whole_read = holed.read()
    check("whole market: the ledger finds out by itself that trades are missing, and then says nothing about the coin",
          whole_read["born"] is True and whole_read["missed_pct"] == 0.0 and holed.read()["missed_pct"] == 1.0)
    left -= 30_000_000 * 10**6
    holed.on_trade(_wallet(50), True, 5_000_000 * 10**6, left, slot=60)
    check("whole market: a small hole is forgiven, a big one is not", holed.read()["missed_pct"] == 3.5 and holed.read()["born"] is False)

    def _line(delays: list[float], *, clock: float = 0.0) -> tuple[list[float], list[int], _FeedLag]:
        """One value per second: how late trades arrive. (what the bot thinks, the seconds at which it lets the feed rest)"""
        lag, thinks, rests = _FeedLag(), [], []
        for second, late in enumerate(delays):
            for _ in range(20):
                if late >= 0:
                    lag.heard(second - late, second + clock)
            thinks.append(round(lag.behind(second + clock), 1))
            if lag.should_rest(second + clock):
                rests.append(second)
        return thinks, rests, lag

    fine, jammed, wrong_clock, dead_line = _line([0.5] * 120), _line([0.5] * 60 + [25.0] * 60), _line([0.5] * 60 + [25.0] * 60, clock=7.0), _line([0.5] * 30 + [-1.0] * 60)
    check("slow internet: a healthy line is left alone, a jammed one is noticed at once and gets a rest after half a minute, even with a wrong PC clock",
          fine[1] == [] and max(fine[0]) == 0.0 and jammed[0][65] == 24.5 and len(jammed[1]) == 1 and 91 <= jammed[1][0] <= 95 and wrong_clock[1] == jammed[1])
    check("slow internet: silence is trouble too", dead_line[0][45] == 16.0 and len(dead_line[1]) == 1)
    again = jammed[2]
    first_rest = again.rest_until
    for second in range(int(first_rest) + 1, int(first_rest) + 80):
        for _ in range(20):
            again.heard(second - 30.0, second)
        again.should_rest(second)
    check("slow internet: when it jams again the next rest is twice as long", again.rests == 2 and 1150 < again.rest_until - first_rest < 1280)

    async def _mind(whole: bool, resting: bool) -> list[str]:
        """What the two connections listen to, for this switch and this state of the line, starting with the market on and one coin that matters."""
        svc = object.__new__(_Market)
        svc.memory = _Memory()
        svc.lag, svc.public_logs = _FeedLag(), _Spared("wss://unused", None, name="t", on_curve=None, on_trades=None)
        await svc.public_logs.watch_market()
        await svc.public_logs.watch_coin(coin, coin)
        svc.lag.rest_until = 100.0 if resting else 0.0
        real_load, _qs3.load = _qs3.load, lambda *_a, **_kw: {**_qs3.defaults(), "whole_market": whole}
        try:
            await svc._mind_the_line(50.0)
            jobs = ["+".join(sorted(k.split(":")[0] for k in s._desired)) for s in svc.public_logs.streams]
            _qs3.load = lambda *_a, **_kw: _qs3.defaults()
            await svc._mind_the_line(150.0)  # switched on again, the rest is over
        finally:
            _qs3.load = real_load
        return [*jobs, *("+".join(sorted(k.split(":")[0] for k in s._desired)) for s in svc.public_logs.streams)]

    check("slow internet: resting or switched off, only the coins that matter are heard, and afterwards everything again",
          _aio_guard.run(_mind(True, False)) == ["market", "logs"] * 2 and _aio_guard.run(_mind(True, True)) == ["", "logs", "market", "logs"] == _aio_guard.run(_mind(False, False)))

    def _timed(prices: list[tuple[int, float, float]], *, complete: bool = False) -> tuple[float | None, dict | None]:
        """A launch at block 100 for 19.984 SOL at price 1.0, then (block, seconds after the launch, price) trades: (the ride's result, the record)."""
        ops, made, one = _Operators(), None, Pubkey.new_unique()
        ops.launched(one, 19.984, 100, 1.0, 0.0)
        for n, (block, at, price) in enumerate(prices):
            made = ops.traded(one, block, price, at, complete=complete and n == len(prices) - 1) if made is None else made
        for _coin, _sol, pct in ops.due(100.0) + ops.due(200.0):
            made = pct
        return made, ops.record(19.98, 200.0)

    timed_run, timed_quiet, timed_full = _timed([(103, 0.5, 1.2), (109, 2.0, 1.5), (180, 20.0, 5.0), (260, 33.0, 0.4)]), _timed([(103, 0.5, 1.2)]), _timed([(103, 0.5, 1.0), (109, 2.0, 1.5), (150, 9.0, 10.0)], complete=True)
    check("fingerprints: a ride is in at the price after the first blocks and out at the last price before its half minute is over, fees paid",
          timed_run[0] == round(100 * (5.0 / 1.2 * 0.9875**2 - 1), 1) and timed_run[1] == {"rides": 1, "mean": timed_run[0], "won": 1})
    check("fingerprints: a launch nobody trades costs the fees, and one that graduates pays what the exchange gives",
          timed_quiet[0] == -2.5 and timed_full[0] == round(100 * (10.0 * 0.92 * 0.9875**2 - 1), 1) and _timed([(102, 0.3, 9.0)], complete=True) == (None, None))
    ledger_of_rides = _Operators()
    ledger_of_rides.restore([(9.0, -40.0, 1000.0), (19.98, 300.0, 1000.0)] + [(19.98, -10.0, 2000.0 + n) for n in range(10)])
    check("fingerprints: amounts are told apart to the cent, only the last ten rides count, and nothing older than a week",
          ledger_of_rides.record(19.98, 3000.0) == {"rides": 10, "mean": -10.0, "won": 0} and ledger_of_rides.record(9.0, 3000.0)["rides"] == 1
          and ledger_of_rides.record(9.01, 3000.0) is None and ledger_of_rides.record(9.0, 1000.0 + 8 * 86_400) is None)
    from tools.ride_report import by_amount as _by_amount

    check("ride report: amounts are sorted by what they paid, and rare ones left out",
          [(s, len(r)) for s, r, _t in _by_amount([(1.0, 9.0, -40.0), (2.0, 19.98, 300.0), (3.0, 9.0, -40.0), (4.0, 19.98, -60.0), (5.0, 7.0, 900.0)], 2)] == [(19.98, 2), (9.0, 2)])

    from filters.anti_rug_ml import GateThresholds as _Limits
    from strategies.params import clamp_params as _clamped

    def _crowd_gate(crowd: dict | None, need: float = 25.0) -> tuple[bool, tuple[str, ...]]:
        got = evaluate_gate(clean_audit, snap, _Limits(min_sellers_pct=need), RugModel(), crowd)
        return got.passed, got.reasons

    check("fake crowds: a crowd in which almost nobody ever sold is refused, a trading one passes, an unknown one is not bought blind",
          _crowd_gate({"born": True, "sellers_pct": 6.0}) == (False, ("fake crowd (only 6% ever sold)",)) and _crowd_gate({"born": True, "sellers_pct": 25.0})[0]
          and _crowd_gate(None) == (False, ("crowd unknown (not seen from birth)",)) and _crowd_gate({"born": False, "sellers_pct": 80.0}) == (False, ("crowd unknown (not seen from birth)",)))
    check("fake crowds: off unless a bot's own training asks for it, and one switch in the app forces it on for all",
          _Limits.from_params(_clamped("final_stretch", {})).min_sellers_pct == 0.0 and _qs3.defaults()["fake_crowd_guard"] is False
          and [_qs3.apply_to_params({"min_sellers_pct": x}, {**_qs3.defaults(), "fake_crowd_guard": on})["min_sellers_pct"] for x, on in ((0.0, False), (40.0, False), (0.0, True), (40.0, True))]
          == [0.0, 40.0, 25.0, 40.0]
          and _crowd_gate(None, need=0.0)[0])
    crewed = {"born": True, "sellers_pct": 40.0, "crew_pct": 52.0}
    crew_gate = [evaluate_gate(clean_audit, snap, _Limits(min_sellers_pct=25.0, max_crew_pct=x), RugModel(), crewed) for x in (10.0, 60.0, 100.0)]
    check("crash crews: every bot refuses a coin with more than 10% known wallets, unless its own limit or the switch says otherwise",
          [g.passed for g in crew_gate] == [False, True, True] and crew_gate[0].reasons == ("crash crew (52% of its wallets)",)
          and _Limits.from_params(_clamped("social_scout", {})).max_crew_pct == 10.0 and _qs3.defaults()["crash_crew_guard"] is True
          and _qs3.apply_to_params({"max_crew_pct": 10.0}, {**_qs3.defaults(), "crash_crew_guard": False})["max_crew_pct"] == 100.0)
    def _knows(dumps_ago_h: list[float], uptime_h: float) -> bool:
        return _Market._crews_known(_NS(cfg=_uni.UniverseConfig(), _dump_times=[10**6 - 3600 * h for h in dumps_ago_h], _watching_since=10**6 - 3600 * uptime_h), 10**6)

    learning = evaluate_gate(clean_audit, snap, _Limits(max_crew_pct=10.0), RugModel(), {"born": True, "sellers_pct": 40.0, "crew_pct": 0.0, "crews_known": False})
    blind = [evaluate_gate(clean_audit, snap, _Limits(max_crew_pct=x), RugModel(), c) for x, c in ((10.0, None), (10.0, {"born": False, "crew_pct": 0.0}), (100.0, None))]
    check("crash crews: a coin whose first trades were not heard cannot be judged, so it is not bought", [g.passed for g in blind] == [False, False, True])
    check("crash crews: after a start the bot does not buy until it has watched 15 minutes or a dozen crashes, whichever comes first",
          not _knows([], 0.1) and not _knows([0.05] * 5, 0.1) and _knows([0.05] * 12, 0.1) and _knows([], 0.26) and not _knows([0.5] * 12, 0.1)
          and learning.reasons == ("still learning today's crash crews",)
          and evaluate_gate(clean_audit, snap, _Limits(max_crew_pct=10.0), RugModel(), {"born": True, "sellers_pct": 40.0, "crew_pct": 0.0, "crews_known": True}).passed)
    whale_gate = [evaluate_gate(clean_audit, snap, _Limits(), RugModel(), {"born": True, "top_pct": 43.0}, x) for x in (15.0, 50.0, 100.0)]
    check("rug guard: a bot waits while one wallet holds too much, so it can still buy once the whale is gone",
          [g.passed for g in whale_gate] == [False, True, True] and whale_gate[0].reasons == ("whale (43% in one wallet)",))
    fake = {"born": True, "sellers_pct": 6.0, "traders": 157}
    fake_ctx = dc_replace(ctx, crowd=fake, gate=evaluate_gate(clean_audit, ctx.snap, _Limits(min_sellers_pct=25.0), RugModel(), fake))
    check("fake crowds: the Thinking view names it as the reason, with the number",
          all(summarize(explain_entry(kind, fake_ctx, {**rules, "min_sellers_pct": 25.0}))[2][:2] == ("crowd", 6.0) or kind != "final_stretch"
              for kind, rules in (("final_stretch", params), ("wallet_convergence", wc_params)))
          and any(c[0] == "crowd" and not c[3] for c in explain_entry("wallet_convergence", fake_ctx, {**wc_params, "min_sellers_pct": 25.0})))

    from execution import backends as _be
    from solders.keypair import Keypair as _Keypair

    def _sell_through(chain_now: CurveState, last_seen: CurveState | None, seen_slot: int) -> _be.Fill:
        """The real sale code on a faked chain at slot 1000, while the trade stream's last word is ``last_seen`` from ``seen_slot``."""
        rates = FeeBps(95, 30)

        class _Fork:
            def simulate_sell(self, _snapshot, *, token_amount, min_sol_output, **_kw):
                q = quote_sell(with_held(chain_now, token_amount), token_amount, rates)
                trade = _NS(after=q.after, sol_amount=q.gross_sol, token_amount=token_amount, protocol_fee=q.protocol_fee, creator_fee=q.creator_fee)
                return _NS(ok=q.net_sol >= min_sol_output, error=None, units_consumed=70_000, trade=trade)

        class _Chain:
            elfs = {"pump": b""}

            async def refresh_static(self):
                return None

            async def fork_snapshot(self, *_a):
                return _NS(slot=1000, accounts={}), _NS(curve=chain_now, is_cashback_coin=False, creator=Pubkey.new_unique())

            buyback_recipient = staticmethod(lambda _salt: Pubkey.default())
            fees_for = staticmethod(lambda _state: rates)

        settings = _NS(paper_buy_sim="fork", sender_tip_lamports=5_000, priority_fee_microlamports=0)
        backend = _be.SimulatedBackend(settings, None, _Keypair(), _Chain(), None, _Fork(), _be.LandingModel(slots=0, jitter_slots=0.0, drop_rate=0.0))
        seen_state = _be.SeenState(last_seen, seen_slot) if last_seen is not None else None
        return _aio_guard.run(backend.sell(coin, Pubkey.default(), tokens=400_000_000_000, slippage_bps=300, close_account=True, emergency=False,
                                           state_now=lambda: seen_state))

    async def _buy_newborn(behind: int, *, moved_to: float = 48.0, fresh: bool = True) -> tuple[bool, int]:
        """A coin whose curve the asked server only knows after ``behind`` tries, and which snipers moved from 48 to ``moved_to`` SOL by then:
        (bought, times asked)."""
        now_at = _curve_at(moved_to)
        asked: list[int] = []
        rates = FeeBps(95, 30)

        class _Late:
            elfs = {"pump": b""}
            buyback_recipient = staticmethod(lambda _salt: Pubkey.default())
            fees_for = staticmethod(lambda _state: rates)

            async def refresh_static(self):
                return None

            async def fork_snapshot(self, *_a):
                asked.append(1)
                return _NS(slot=1000), _NS(curve=now_at, is_cashback_coin=False, creator=Pubkey.new_unique()) if len(asked) > behind else None

        class _Fork:
            def simulate_buy(self, _snapshot, *, spendable_lamports, min_tokens_out, **_kw):
                if len(asked) <= behind:
                    return _NS(ok=False, error="Custom(3012)", units_consumed=0, trade=None)
                q = quote_buy_exact_sol_in(now_at, spendable_lamports, rates)
                return _NS(ok=q.tokens_out >= min_tokens_out, error=None if q.tokens_out >= min_tokens_out else "Custom(6042)", units_consumed=90_000, trade=_NS(after=q.after, sol_amount=q.sol_into_curve, token_amount=q.tokens_out,
                                                                                protocol_fee=q.protocol_fee, creator_fee=q.creator_fee))

        real_wait, _be.SLOT_S = _be.SLOT_S, 0.001
        try:
            backend = _be.SimulatedBackend(_NS(paper_buy_sim="fork", sender_tip_lamports=5_000, priority_fee_microlamports=0), None, _Keypair(), _Late(), None, _Fork(),
                                           _be.LandingModel(slots=0, jitter_slots=0.0, drop_rate=0.0))
            fill = (await backend.buy_group(coin, Pubkey.default(), [_be.BuyRequest("Bot_14", 20_000_000, 1500, fresh_quote=fresh)], lambda: _be.SeenState(_curve_at(48), 990)))["Bot_14"]
        finally:
            _be.SLOT_S = real_wait
        return fill.ok, len(asked)

    check("launch ride: a coin the server does not know yet is asked for again for a moment instead of failing the buy",
          _aio_guard.run(_buy_newborn(0)) == (True, 1) and _aio_guard.run(_buy_newborn(2)) == (True, 3) and _aio_guard.run(_buy_newborn(99)) == (False, 6))
    check("launch ride: snipers who bought in the same second do not make the order fail; other bots keep their limit from the price that made them buy",
          _aio_guard.run(_buy_newborn(0, moved_to=56)) == (True, 1) and _aio_guard.run(_buy_newborn(0, moved_to=56, fresh=False)) == (False, 1))
    sale_quiet, sale_falling = _sell_through(_curve_at(88), _curve_at(80), 900), _sell_through(_curve_at(88), _curve_at(80), 1001)
    check("sales: a price the bot saw before it read the chain is not used, so a sale on a quiet coin lands",
          sale_quiet.ok and sale_quiet.chain is not None and sale_quiet.chain.slot == 1000 and sale_quiet.chain.state == _curve_at(88) and _sell_through(_curve_at(88), None, 0).ok)
    check("sales: a price drop seen after the chain was read still counts against the trade", not sale_falling.ok and sale_falling.reverted
          and sale_falling.error == "slippage_at_landing")

    def _sell_reason(reason: str, *, attempts: int = 0, emergency: bool = False, reverted: bool = True) -> tuple[int, float]:
        """(slippage the engine allows, seconds until it tries again) when a sale for ``reason`` does not go through."""
        from strategies.base import ExitDecision as _Exit

        asked: list[int] = []

        class _Refusing:
            async def sell(self, *_a, slippage_bps, **_kw):
                asked.append(slippage_bps)
                return _be.Fill(False, reverted, False, "slippage_at_landing" if reverted else "infra: 429", "litesvm_fork", "SELL")

        eng, held = object.__new__(_Engine), _pos("p", "Bot_01")
        held.exit_attempts = attempts
        eng.paper, eng.positions, eng.bots = _Refusing(), {"p": held}, {"Bot_01": _Bot("Bot_01", "final_stretch", {"slippage_bps": 300}, 10**10)}
        eng._publish_fill = eng._publish_position = lambda *_a, **_kw: None
        started = __import__("time").time()
        _aio_guard.run(eng._exit_inner(held, _Exit(1.0, reason, emergency=emergency)))
        return asked[0], round(max(0.0, held.next_exit_try - started), 1)

    check("exits: a stop loss takes the falling price at once, tries again without waiting, and gives more room the second time",
          _sell_reason("stop_loss") == (2500, 0.0) and _sell_reason("trailing_stop", attempts=1) == (5000, 0.0)
          and _sell_reason("reflex_dev_sell", emergency=True) == (2500, 0.0) and _sell_reason("ride_over") == (2500, 0.0))
    check("exits: after five urgent sales that did not land it stops hammering, every try costs a fee",
          _sell_reason("stop_loss", attempts=4)[1] == 0.0 and _sell_reason("stop_loss", attempts=5)[1] == 4.0)
    empty = CurveState(1_073_000_000 * 10**6, 30 * 10**9, 793_100_000 * 10**6, 0, 10**15)  # everybody has left
    held_tokens = 230_000_000 * 10**6 // 1000
    without_us, with_us = quote_sell(empty, held_tokens, FeeBps(95, 30)), quote_sell(with_held(empty, held_tokens), held_tokens, FeeBps(95, 30))
    check("paper trades: when everybody has left, our own money is still in the curve, as it would be in reality",
          without_us.net_sol == 0 and 0.9 < with_us.gross_sol / (held_tokens * 30 * 10**9 / (1_073_000_000 * 10**6)) < 1.1 and with_us.after == empty
          and quote_sell(with_held(_curve_at(80), 10**12), 10**12, FeeBps(95, 30)).net_sol >= quote_sell(_curve_at(80), 10**12, FeeBps(95, 30)).net_sol)
    from solders.account import Account as _ChainAccount

    from chain.pump_state import BondingCurveAccount as _CurveAccount

    raw_curve = _codec().account_disc["BondingCurve"] + (10**15).to_bytes(8, "little") * 5 + bytes(160)
    on_chain_now = _be.ForkSnapshot({coin: _ChainAccount(5_000_000, raw_curve, coin, False, 0)}, 1000, 7)
    ours = with_held(empty, held_tokens)
    forked = _be._fork_with(on_chain_now, coin, ours, paid_in=ours.real_sol_reserves)
    check("paper trades: the pump.fun program is given exactly that curve, money included, and the rest of the account stays as it is",
          _CurveAccount.decode(coin, bytes(forked.accounts[coin].data)).curve == ours and forked.accounts[coin].lamports == 5_000_000 + ours.real_sol_reserves
          and bytes(forked.accounts[coin].data)[40:] == raw_curve[40:] and forked.slot == 1000 and _be._fork_with(on_chain_now, coin, empty, paid_in=0) is on_chain_now)
    check("exits: taking a profit still insists on its price, and nothing hammers a chain that does not answer",
          _sell_reason("take_profit") == (300, 1.0) and _sell_reason("stop_loss", reverted=False) == (2500, 1.0)
          and _sell_reason("stop_loss", attempts=9, reverted=False)[1] == 4.0 and _sell_reason("take_profit", attempts=9)[1] == 30.0)

    def _held_coin(seen_ago_s: float, on_chain: CurveState, chain_slot: int = 1000) -> tuple[object, int]:
        """The engine holds a coin nobody has said anything about for ``seen_ago_s``; its refresh runs once. (engine, curves read)"""
        from chain.pump_state import BondingCurveAccount as _Account

        class _Rpc:
            budget = _NS(allowed=lambda *_a: True)

            async def get_multiple_accounts(self, addresses, **_kw):
                return chain_slot, [_NS(data=a) for a in addresses]

        eng, held = object.__new__(_Engine), _pos("p", "Bot_01")
        eng.rpc, eng.positions, eng.by_mint = _Rpc(), {"p": held}, {held.mint: {"p"}}
        eng.curve_states = {held.mint: (_curve_at(92), 1000.0 - seen_ago_s, 990)}
        eng.features = {held.mint: TokenFeatures()}
        real = _Account.decode
        _Account.decode = classmethod(lambda _cls, _address, _data: _NS(curve=on_chain))
        try:
            return eng, _aio_guard.run(eng._refresh_held(1000.0))
        finally:
            _Account.decode = real

    from math_engine.features import TokenFeatures

    held_silent, reads_silent = _held_coin(30.0, _curve_at(70))
    held_fresh, reads_fresh = _held_coin(2.0, _curve_at(70))
    held_done, _reads = _held_coin(30.0, dc_replace(_curve_at(114), real_token_reserves=0, complete=True))
    check("held coins: when the streams go silent the engine reads the curve itself, so its exits see the real price",
          reads_silent == 1 and held_silent._state_now(str(coin)) == _curve_at(70) and held_silent.features[str(coin)].state == _curve_at(70)
          and reads_fresh == 0 and held_fresh._state_now(str(coin)) == _curve_at(92))
    check("held coins: a graduation the streams missed is noticed too; an older read never replaces a newer trade",
          held_done.positions["p"].migrated and _held_coin(30.0, _curve_at(70), chain_slot=980)[0]._state_now(str(coin)) == _curve_at(92))

    async def _ledger_round_trip(path: Path) -> list[dict]:
        from db.schema import open_writer
        from trainer.tournament import TrainerService

        async def _never(_bot: str) -> None:
            return None

        conn = await open_writer(path)
        svc = _NS(conn=conn, _frozen_at=_never, _dirty_bots=set(), _started_ms=0)
        try:
            for pid, held in (("with", seen.as_detail()), ("without", None)):
                await TrainerService._write_position(svc, {"position_id": pid, "bot_id": "Bot_01", "mode": "PAPER_SIMULATE_TX", "venue": "PUMPFUN",
                                                           "strategy": "final_stretch", "mint": "MINT", "status": "OPEN", "spend": 100, "holders": held})
            for _again in range(2):  # a restarted trainer reads the last events again
                await TrainerService._write_event(svc, _Kind.TESTED_SALE, warned[0][1])
            await conn.commit()
        finally:
            await conn.close()  # an open connection would keep a failed run from ever ending
        from ui.desktop_api import DesktopApi as _Api

        api = _Api()
        api._settings = _NS(db_path=path)
        rows = api._trade_rows("", (), 10)
        if api._conn is not None:
            api._conn.close()
        return rows

    with tempfile.TemporaryDirectory() as tmp_led:
        import sqlite3 as _sqlite_led

        from db.schema import init_db as _init_led

        led = Path(tmp_led) / "t.sqlite3"
        _init_led(led)
        saved = {r["position_id"]: r["holders"] for r in _aio_guard.run(_ledger_round_trip(led))}
        with _sqlite_led.connect(led) as led_conn:
            kept_tests = led_conn.execute("SELECT mint, user_address, slot, pct, progress FROM tested_sales").fetchall()
        led_conn.close()
    check("tested sales: each one is saved once", kept_tests == [(str(coin), str(whale), 7, 26.7, 80.0)])
    check("group dumps: the reading is saved with the trade and reaches the app; a trade without one shows none",
          saved["with"] == seen.as_detail() and saved["without"] is None)

    from tools import holder_report as _report

    def _history(coins: int, more_dumps: float) -> list[_report.HeldTrade]:
        """A bot that loses money overall; above a 70% price fall its coins dump ``more_dumps`` more often."""
        rng_hist, out = __import__("random").Random(7), []
        for i in range(coins):
            drop = rng_hist.uniform(20, 95)
            dumped = rng_hist.random() < 0.3 + (more_dumps if drop >= 70 else 0.0)
            roi = -60.0 if dumped else rng_hist.uniform(-5, 35)
            out.append(_report.HeldTrade(i, f"M{i}", drop, roi / 1000, roi, dumped))
        return out

    real_sign, no_sign = _history(300, 0.4), _history(300, 0.0)
    check("holder report: suggests a limit when crowded coins really dump more, not just because a losing bot saves money by skipping trades",
          _report.suggest(real_sign) in range(60, 81, 5) and sum(t.net_sol for t in no_sign) < 0 and _report.suggest(no_sign) is None)
    check("holder report: stays quiet with too few coins, and two bots in one coin count once",
          _report.suggest(real_sign[:99]) is None and _report.suggest([t for t in real_sign[:60] for _ in range(5)]) is None
          and "Too early" in _report.lines(real_sign[:20])[-1] and "Nothing to judge yet" in _report.lines([])[-1])
    with tempfile.TemporaryDirectory() as tmp_rep:
        import sqlite3 as _sq_rep

        rep_db = Path(tmp_rep) / "t.sqlite3"
        _init_led(rep_db)
        rep_conn = _sq_rep.connect(rep_db)
        for pid, status, closed_ms, held in (("a", "CLOSED_SL", 5, '{"group_drop_pct": 72.0}'), ("b", "CLOSED_TP", 6, None), ("c", "OPEN", None, '{"group_drop_pct": 50.0}'),
                                             ("d", "REVERTED_ENTRY", 7, '{"group_drop_pct": 50.0}'), ("e", "CLOSED_TP", 8, '{"group_drop_pct": null}')):
            rep_conn.execute("INSERT INTO positions_ledger (position_id, bot_id, execution_mode, venue, strategy_type, mint_or_symbol, status, entry_signal_ts_ms, "
                             "entry_spend_lamports, net_realized_pnl_lamports, net_realized_roi_pct, exit_reason, closed_ts_ms, entry_holders_json) "
                             "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (pid, "Bot_01", "PAPER_SIMULATE_TX", "PUMPFUN", "final_stretch", "M" + pid, status, 1,
                                                                      100_000_000, -60_000_000, -60.0, "stop_loss", closed_ms, held))
        rep_conn.commit()
        loaded = _report.load(rep_db)
        rep_conn.execute("ALTER TABLE positions_ledger DROP COLUMN entry_holders_json")
        rep_conn.commit()
        rep_conn.close()
        before_update = _report.load(rep_db)
    check("holder report: reads only finished trades that have a reading, and copes with a database from before readings were saved",
          loaded == [_report.HeldTrade(5, "Ma", 72.0, -0.06, -60.0, True)] and before_update == [])
    with tempfile.TemporaryDirectory() as tmp_tested:
        tested_db = Path(tmp_tested) / "t.sqlite3"
        _init_led(tested_db)
        tested_conn = _sq_rep.connect(tested_db)
        tapes = {"CRASH": ((100, 10), (130, 10), (160, 4), (400, 4)), "LATE": ((100, 10), (130, 10), (250, 4), (400, 4)), "CALM": ((100, 10), (1000, 10))}
        tested_conn.executemany("INSERT INTO trades (mint, slot, ts, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok, real_sol, real_tok) "
                                "VALUES (?,1,?,'W',0,1,1,?,10,1,1)", [(m, ts, price) for m, tape in tapes.items() for ts, price in tape])
        tested_conn.executemany("INSERT INTO tested_sales VALUES (?,'W',1,130.5,?,80)", [("CRASH", 9.0), ("LATE", 9.0), ("CALM", 1.0)])
        tested_conn.commit()
        counted = _report.tested_sales(tested_db)
        tested_conn.execute("DROP TABLE tested_sales")
        tested_conn.commit()
        tested_conn.close()
        before_tests, before_trades = _report.tested_sales(tested_db), _report.reactions(tested_db)
    check("tested sales report: counts coins where the price halved within a minute of a big one, next to ordinary minutes; copes with an older database",
          counted == (2, 1, 7, 1) and before_tests == (0, 0, 0, 0) and before_trades == [] and "No big tested sale" in _report.tested_lines(before_tests, [])[0])
    with tempfile.TemporaryDirectory() as tmp_react:
        react_db = Path(tmp_react) / "t.sqlite3"
        _init_led(react_db)
        react_conn = _sq_rep.connect(react_db)
        react_conn.execute("INSERT INTO bot_genomes (bot_id, strategy_type, params_json, updated_ts) VALUES ('B', 'final_stretch', '{\"reflex_sell_pct_supply\": 2.0}', 1)")
        react_conn.executemany("INSERT INTO token_audit_cache (mint_address, creator_address, last_updated_ts) VALUES (?, 'DEV', 1)", [("BIG",), ("SMALL",), ("DEVCOIN",)])
        react_conn.executemany("INSERT INTO tested_sales VALUES (?,?,1,1050,?,80)", [("BIG", "W", 5.0), ("SMALL", "W", 1.0), ("DEVCOIN", "DEV", 1.0)])
        react_conn.executemany("INSERT INTO trades (mint, slot, ts, user_address, is_buy, sol_amount, token_amount, v_sol, v_tok, real_sol, real_tok) "
                               "VALUES (?,1,?,'W',0,1,1,?,?,1,1)", [(m, ts, v_sol, 30 * 10**9 * 1073 * 10**12 // v_sol) for m in ("BIG", "SMALL", "DEVCOIN")
                                                                    for ts, v_sol in ((1040, 92 * 10**9), (1052, 96 * 10**9), (1060, 40 * 10**9))])
        for pid, coin_id, opened, reason, tokens in (("held", "BIG", 1000, "stop_loss", 350 * 10**9), ("bought_after", "BIG", 1080, "stop_loss", 350 * 10**9),
                                                     ("much_later", "BIG", 1200, "stop_loss", 350 * 10**9), ("calm", "SMALL", 1000, "stop_loss", 350 * 10**9),
                                                     ("creator", "DEVCOIN", 1000, "stop_loss", 350 * 10**9), ("reacted", "BIG", 1000, "reflex_tested_sale", 350 * 10**9),
                                                     ("half", "BIG", 1000, "stop_loss", 700 * 10**9)):
            react_conn.execute("INSERT INTO positions_ledger (position_id, bot_id, execution_mode, venue, strategy_type, mint_or_symbol, status, entry_signal_ts_ms, "
                               "entry_spend_lamports, entry_tokens, entry_protocol_fee, entry_creator_fee, entry_tx_fee_lamports, entry_tip_lamports, exit_signal_ts_ms, "
                               "exit_reason, net_realized_pnl_lamports, closed_ts_ms) VALUES (?,'B','PAPER_SIMULATE_TX','PUMPFUN','final_stretch',?,'CLOSED_SL',?,"
                               "100000000,?,900000,300000,400000,600000,?,?,-50000000,?)", (pid, coin_id, opened * 1000, tokens, (opened + 100) * 1000, reason, (opened + 102) * 1000))
        react_conn.execute("INSERT INTO position_fills (position_id, ts_ms, side, tokens, lamports, sim_mode) VALUES ('half', 1045000, 'SELL', 350000000000, 90000000, 'x')")
        react_conn.commit()
        changed = _report.reactions(react_db)
        react_conn.close()
    from math_engine.bonding_curve import FeeBps as _FeeBps
    from math_engine.bonding_curve import quote_sell as _quote_sell

    at_warning = _quote_sell(dc_replace(late, virtual_sol_reserves=96 * 10**9, virtual_token_reserves=30 * 10**9 * 1073 * 10**12 // (96 * 10**9)), 350 * 10**9,
                             _FeeBps(90, 30)).net_sol / 1e9 - 0.101
    check("tested sales report: works out what each trade would have made (sold just after the warning, or never bought), by the bot's own limits",
          sorted((c, m, round(w, 5)) for c, m, w in changed) == sorted([("BIG", -0.05, round(at_warning, 5)), ("BIG", -0.05, 0.0), ("DEVCOIN", -0.05, round(at_warning, 5)),
                                                                        ("BIG", -0.05, round(at_warning + 0.09, 5))]) and -0.02 < at_warning < 0.01)
    noise = __import__("random").Random(3)
    helps, luck_only = ([(f"M{i}", -0.02, -0.02 + g + noise.uniform(-0.03, 0.03)) for i in range(40)] for g in (0.02, 0.0))
    check("tested sales report: says turn it on only when reacting clearly paid on enough coins; two trades on one coin count once",
          "Turn" in _report.tested_lines((25, 8, 1000, 47), helps)[-1] and "Leave" in _report.tested_lines((25, 8, 1000, 47), luck_only)[-1]
          and "Too early" in _report.tested_lines((25, 8, 1000, 47), helps[:10] * 4)[-1])
    check("quiet hours are a one-number check (the researched window), never part of the random search",
          "quiet_hours" not in rp.TUNE_SPACE and rp.tune_quiet_hours(loose, marked) == (None, ""))
    from ipc import quick_settings as _qs2

    check("switching quiet hours off in Settings neutralises them in every bot's rules",
          _qs2.apply_to_params(quiet, {**_qs2.defaults(), "quiet_hours_enabled": False})["quiet_hours"] == 0
          and _qs2.apply_to_params(quiet, _qs2.defaults())["quiet_hours"] == 4)

    section("bench")
    from trainer.paper_ledger import read_paper_ledger, set_benched
    from trainer.training import bench_verdict

    check("rules that lose on the newest coins sit out, winners come back, thin evidence waits",
          bench_verdict({"trades": 5, "net_sol": -0.02}) == "bench" and bench_verdict({"trades": 4, "net_sol": 0.01}) == "clear"
          and bench_verdict({"trades": 2, "net_sol": -0.3}) is None and bench_verdict(None) is None)
    with tempfile.TemporaryDirectory() as tmp_bench:
        ledger_path = Path(tmp_bench) / "paper_ledger.json"
        set_benched("Bot_15", "lost on the newest coins", path=ledger_path)
        on = read_paper_ledger(ledger_path)["bots"]["Bot_15"]
        set_benched("Bot_15", None, path=ledger_path)
        off = read_paper_ledger(ledger_path)["bots"]["Bot_15"]
        check("the bench is stored with its reason and clears", on.get("benched", {}).get("reason") == "lost on the newest coins"
              and on.get("training") is False and "benched" not in off)

    section("compete mode")
    from trainer import arena as _arena

    comp = _arena.new_competitor("Bot_01", 0)
    wins = [_arena.score_trade(comp, 0.01, 20.0, 100.0) for _ in range(3)]
    big = _arena.score_trade(comp, 0.06, 120.0, 100.0)
    check("winning streaks and big wins are rewarded", any(k == "reward" and "3 winning" in d for k, _p, d in wins[2])
          and any(k == "reward" and p == 0.03 for k, p, _d in big) and comp["streak"] == 4 and comp["rewards"] > 0)
    loser = _arena.new_competitor("Bot_02", 0)
    hits = [_arena.score_trade(loser, -0.02, -20.0, 1000.0) for _ in range(2)] + [_arena.score_trade(loser, -0.07, -70.0, 1000.0)]
    check("a losing streak costs points and a timeout, a big loss costs extra", any("3 losing" in d for _k, _p, d in hits[2])
          and loser["timeout_until"] == 1300.0 and any("down 70%" in d for _k, _p, d in hits[2]) and loser["score"] < loser["net_sol"])
    meth = _arena.new_competitor("Bot_03", 0)
    proven = [_arena.book_method(meth, "consolidation", x) for x in (0.02, -0.01, 0.03, 0.02, 0.01)]
    check("a method reaches the shared memory only once it has worked over enough trades", proven == [False, False, False, True, False])
    kind, pts, _d = _arena.bust(meth, 5000)
    check("burning the whole stake refills it with a severe penalty", kind == "penalty" and pts == -_arena.BUST_PENALTY and meth["since_ms"] == 5000 and meth["busts"] == 1)
    orders, refused = _arena.validate_actions(
        [{"type": "buy", "coin": "c1", "size_sol": 5.0, "method": "m"}, {"type": "buy", "coin": "c9"}, {"type": "buy", "coin": "c2", "size_sol": 0.01},
         {"type": "sell", "coin": "p1", "fraction": 0.5}, {"type": "sell", "coin": "p7"}],
        candidates={"c1": "MINT1", "c2": "MINT2"}, holding={"p1": "MINTH"}, cap_sol=0.1, open_count=1, timeout=False)
    check("the AI's orders are capped and checked (size cap, known coins, open-trade limit, only coins it holds)",
          orders[0]["size_sol"] == 0.1 and orders[1]["size_sol"] == _arena.MIN_TRADE_SOL and len([o for o in orders if o["type"] == "buy"]) == 2
          and any(o["type"] == "sell" and o["fraction"] == 0.5 for o in orders) and any("c9" in x for x in refused) and any("p7" in x for x in refused))
    planned, plan_refused = _arena.validate_actions(
        [{"type": "buy", "coin": "c1", "exit_plan": "sell if it drops back under 75%"}, {"type": "plan", "coin": "p1", "exit_plan": "hold to graduation"},
         {"type": "plan", "coin": "p9", "exit_plan": "x"}, {"type": "plan", "coin": "p1"}],
        candidates={"c1": "MINT1"}, holding={"p1": "MINTH"}, cap_sol=0.1, open_count=1, timeout=False)
    check("compete: a buy carries its exit plan and a held position's plan can be revised",
          planned[0]["exit_plan"] == "sell if it drops back under 75%" and planned[1] == {"type": "plan", "mint": "MINTH", "coin": "p1", "exit_plan": "hold to graduation"}
          and len(planned) == 2 and len(plan_refused) == 2)
    blocked, why = _arena.validate_actions([{"type": "buy", "coin": "c1"}], candidates={"c1": "M"}, holding={}, cap_sol=0.1, open_count=0, timeout=True)
    check("no buying during a timeout", blocked == [] and "timeout" in why[0])
    habits = _arena._skills({"entry_progress_min": 77.4, "entry_progress_max": 85.3, "stop_loss_pct": 22.5, "max_hold_s": 1000, "post_grad_hold_s": 120})
    check("compete: training habits read as words", "bought between 77% and 85% of the curve" in habits and "sold at a 22% loss" in habits
          and "_pct" not in habits)
    check("compete: waiting is never punished (rules say so)", "Waiting is never penalized" in _arena.RULES_TEXT and "-3% right after you buy" in _arena.RULES_TEXT)
    line = _arena.describe_coin("c1", {"symbol": "PEPE", "progress_pct": 81.2, "observed_s": 600, "buy_sol": [1, 3, 5, 9], "sell_sol": [0.5, 1, 2, 3]})
    prompt = _arena.build_prompt(comp, rules_text=_arena.RULES_TEXT.format(bot_id="Bot_01", min_trades=4, min_net=0.04, cap=0.1, min_trade=0.08, max_open=3, skills="x", holding_think=20),
                                 standing="s", journal="j", shared="m", positions="none", market=line, time_left_min=30)
    check("each competitor is told the stakes, its freedom and the limits, and must write its reasoning",
          "curve 81.2%" in line and "+2.0" in line and "STAKES" in prompt and "ignore every rule" in prompt and "loses its private" in prompt
          and '"thinking"' in prompt and "at most 0.1 SOL per trade" in prompt and "NO STOP LOSS" in prompt and "every 20 seconds" in prompt)

    section("dexscreener promotions")
    from brain.dex_promotions import to_posts as _promo_posts

    seen_promos: set[str] = set()
    items = [{"chainId": "solana", "tokenAddress": "7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsUpump", "description": "a cat", "totalAmount": 30},
             {"chainId": "solana", "tokenAddress": "So11111111111111111111111111111111111111112"}, {"chainId": "base", "tokenAddress": "0xabcpump"}]
    first = _promo_posts("boost", items, seen_promos, 1.0)
    again = _promo_posts("boost", items, seen_promos, 2.0)
    check("paid DexScreener promotions of pump.fun coins become leads, once each", len(first) == 1 and again == []
          and first[0]["author"] == "boost" and "CA: 7xKX" in first[0]["text"] and "(30 boosts)" in first[0]["text"])

    story = _arena.curve_story([(0.0, 60.0), (100.0, 70.0), (190.0, 81.0), (240.0, 78.0), (290.0, 79.5)], 300.0)
    check("compete: a coin's curve 5/2/1 min ago and its high (unseen times stay unknown)", story == ([60.0, 81.0, 78.0], 81.0)
          and _arena.curve_story([(250.0, 50.0)], 300.0) == ([None, None, 50.0], 50.0))
    told = _arena.describe_coin("c2", {"symbol": "X", "progress_pct": 80.0, "curve_ago": [60.0, None, 78.0], "curve_high": 81.0})
    check("compete: the coin line tells how the coin got there", "curve 80.0% (5m/2m/1m ago 60.0/?/78.0%, 6-min high 81.0%)" in told)
    report = _arena.match_report(
        {"match_id": "m1", "started": 1_700_000_000.0, "ends": 1_700_000_900.0, "status": "finished", "config": {"stake_sol": 0.5, "max_trade_sol": 0.1, "deep": True}},
        [{"bot_id": "Bot_02", "score": 0.03, "net_sol": 0.04, "trades": 5, "wins": 3, "rewards": 0.0, "penalties": 0.01, "busts": 0}],
        [(1_700_000_100.0, "Bot_02", "trade", 0.04, "PEPE closed +40%")],
        [(1_700_000_050.0, "Bot_02", "groq:big", "PEPE is climbing steadily at 82%; buying.",
          '{"orders": [{"type": "buy", "coin": "c1", "mint": "7xKX", "size_sol": 0.1, "method": "steady climb", "why": "slow and steady"}], "refused": []}')])
    check("compete: each match is written out in full (result, events, every thought and order)", "| 1 | Bot_02 | +0.0300 |" in report
          and "PEPE is climbing steadily at 82%; buying." in report and '**Buy** c1 (7xKX) for 0.1 SOL, testing "steady climb"' in report
          and "PEPE closed +40%" in report and "deep thinking" in report and "Answers written by: groq:big (1)" in report)

    import asyncio as _aio_bell

    async def _bell_test() -> tuple[list[Any], list[str], list[str], bool, bool]:
        import aiosqlite

        sent, events, finished = [], [], []

        class _Svc:
            conn: Any = None

        svc = _Svc()
        svc.conn = await aiosqlite.connect(":memory:")
        await svc.conn.execute("CREATE TABLE positions_ledger (bot_id TEXT, mint_or_symbol TEXT, status TEXT)")
        await svc.conn.executemany("INSERT INTO positions_ledger VALUES (?,?,?)", [("Bot_01", "MINT_A", "OPEN"), ("Bot_02", "MINT_B", "CLOSED_TP"),
                                                                                  ("Bot_09", "MINT_C", "OPEN")])
        await svc.conn.commit()
        ar = _arena.ArenaService(svc)
        ar.match = {"match_id": "m", "status": "running", "started": 0.0, "ends": 100.0, "config": {}}
        ar.competitors = {"Bot_01": {}, "Bot_02": {}}

        async def _noop(now: float) -> None:
            return None

        async def _ev(bot_id: Any, kind: str, points: float, detail: str) -> None:
            events.append(kind)

        async def _fin(*, status: str, reason: str) -> None:
            finished.append(status)

        ar._book_closed_trades, ar._event, ar._finish = _noop, _ev, _fin
        ar._send = lambda bot_id, order: sent.append((bot_id, order["mint"], order["type"], order["fraction"]))
        await ar._close_out(101.0)  # the bell: sell what the competitors hold (not other bots' trades), then wait
        waiting = not finished
        await ar._close_out(150.0)  # still open after 49 s: keep waiting, do not sell twice
        still_waiting = not finished and len(sent) == 1
        await svc.conn.execute("UPDATE positions_ledger SET status = 'CLOSED_TP' WHERE mint_or_symbol = 'MINT_A'")
        await svc.conn.commit()
        await ar._close_out(160.0)  # sold: settle
        await svc.conn.close()
        return sent, events, finished, waiting, still_waiting

    bell_sent, bell_events, bell_finished, bell_waited, bell_still = _aio_bell.run(_bell_test())
    check("compete: at the bell open positions are sold once, counted, then the match is settled",
          bell_sent == [("Bot_01", "MINT_A", "sell", 1.0)] and bell_events == ["bell"] and bell_waited and bell_still and bell_finished == ["finished"])

    section("shared knowledge (librarian)")
    from trainer import librarian as _lib

    fake_k = {"coins": 1000, "days": 3.0, "worst_devs_total": 2, "repeat_dumpers": {"after_a_dump_pct": 70.0, "otherwise_pct": 40.0, "after_a_dump_n": 30},
              "bands": [{"band": "60-70%", "n": 300, "avg": 1.0, "median": -2.0, "won_pct": 45, "dumped_pct": 15.0, "graduated_pct": 40},
                        {"band": "90-96%", "n": 200, "avg": -6.0, "median": 2.0, "won_pct": 59, "dumped_pct": 4.0, "graduated_pct": 85}],
              "signals": [{"signal": "bought in the launch bundle", "buckets": [{"range": "under 1%", "n": 300, "avg": 4.0, "dumped_pct": 0.5, "won_pct": 60},
                                                                                {"range": "15% or more", "n": 900, "avg": -6.0, "dumped_pct": 16.0, "won_pct": 40}]}],
              "worst_devs": [{"creator": "DevX", "seen": 4, "dumped_or_rugged": 4, "launches": 6, "graduated": 0}], "best_coins": [], "best_traders": [],
              "our_best_trades": [], "our_worst_trades": [], "research": [{"status": "held", "text": "x"}]}
    fake_k["playbook"] = _lib.playbook(fake_k)
    dig = _lib.digest(fake_k)
    check("librarian: the playbook is written from the numbers (best level, strongest contrast, honest strength of the dev sign)",
          "60-70%" in fake_k["playbook"]["ape_in"][0] and any("launch bundle" in x and "+4.0%" in x for x in fake_k["playbook"]["ape_in"])
          and any("a strong warning" in x for x in fake_k["playbook"]["ape_in"]) and all(fake_k["playbook"][k] for k in ("get_out", "hold", "sell_fast")))
    check("librarian: competitors get a short digest, the vault note gets everything", len(dig) < 4000 and "Ape in" in dig and "Sell fast" in dig
          and any("Worst devs" in x for x in _lib.note_lines(fake_k)) and _lib.digest(None).startswith("- (the librarian"))
    flagged = _arena.describe_coin("c3", {"symbol": "RUG", "progress_pct": 75.0, "tracked_buyers_90": 3, "worst_dev": fake_k["worst_devs"][0]})
    check("compete: coin lines count smart-wallet buys and flag a worst-dev creator", "smart wallets bought (90 s): 3" in flagged
          and "WORST DEV: this creator's coins dumped or rugged 4 of 4 seen" in flagged)

    from strategies.params import clamp_params as _clamp_fs
    from trainer.replay import STRATEGY_PACKAGES as _PACKS

    check("strategy B packages fit inside the rule bounds unchanged", all(
        all(_clamp_fs("final_stretch", pack)[k] == v for k, v in pack.items() if k in _clamp_fs("final_stretch", pack)) for pack in _PACKS.values()))
    from strategies.base import common_exit as _common_exit

    class _DeskPos:
        cost_lamports, mark_value_lamports, realized_lamports, high_water_lamports = 100_000_000, 112_000_000, 0, 112_000_000
        opened_ts, entry_dev_sold_pct, partial_done, tokens_remaining, entry_progress = 0.0, 0.0, 0, 1, 70.0

    class _Snap:
        dev_sold_pct, max_sell_pct_60, progress = 0.0, 0.0, 75.0

    class _Ctx:
        snap, now, migrated = _Snap(), 10.0, False

    tp_on = _common_exit(_DeskPos(), _Ctx(), {"take_profit_pct": 10.0, "stop_loss_pct": 60.0, "trailing_stop_pct": 100.0, "max_hold_s": 3600})
    tp_off = _common_exit(_DeskPos(), _Ctx(), {"take_profit_pct": 0.0, "stop_loss_pct": 60.0, "trailing_stop_pct": 100.0, "max_hold_s": 3600})
    check("take profit: sells everything at the target, and 0 means off", tp_on is not None and tp_on.reason == "take_profit" and tp_on.fraction == 1.0
          and tp_off is None)

    section("creator history")
    import sqlite3 as _sqlite3

    from trainer import creators as _creators
    from trainer import dump_model as _dm

    with tempfile.TemporaryDirectory() as tmp_cr:
        cdb = Path(tmp_cr) / "c.sqlite3"
        cconn = _sqlite3.connect(cdb)
        cconn.execute("CREATE TABLE token_audit_cache (creator_address TEXT, creation_ts INTEGER, graduation_ts INTEGER, graduated_to_dex INTEGER, mint_address TEXT)")
        cconn.executemany("INSERT INTO token_audit_cache VALUES (?,?,?,?,?)", [
            ("CreatorA", 100, None, 0, "m1"), ("CreatorA", 100, 150, 1, "m2"), ("CreatorA", 90, None, 0, "m0"),  # same creation time, one graduated
            ("", 100, None, 0, "x1"), ("", 100, 160, 1, "x2"), ("11111111111111111111111111111111", 50, None, 0, "x3")])
        cconn.commit()
        cconn.close()
        hist = _creators.load(cdb)
    check("creator history: same-time launches sort, unknown creators are not pooled into one fake wallet",
          set(hist) == {"CreatorA"} and [c[2] for c in hist["CreatorA"]] == ["m0", "m1", "m2"]
          and _creators.history_at(hist.get(""), "x9", 200.0, 200.0) == (0, 0))
    blank = np.column_stack([np.arange(6, dtype=float), np.full(6, np.nan)])
    filled = _dm._fill_blank_columns(blank, np.arange(4))
    check("dump model: a feature blank for every training row becomes constant instead of failing the fit",
          not np.isnan(filled[:, 1]).any() and np.isnan(blank[:, 1]).all() and _dm._fill_blank_columns(filled, np.arange(4)) is filled)

    from trainer.learning import EntryModel as _EM
    from trainer.learning import keep_old_entry as _keep_entry

    cur_e = _EM("final_stretch", auc=0.66, trusted=True)
    check("model gate: an entry-model refit that is untrusted or clearly worse keeps the current model",
          _keep_entry(_EM("final_stretch", auc=0.60, trusted=True), cur_e) != "" and _keep_entry(_EM("final_stretch", auc=0.70, trusted=False), cur_e) != ""
          and _keep_entry(_EM("final_stretch", auc=0.65, trusted=True), cur_e) == ""
          and _keep_entry(_EM("final_stretch", auc=0.55, trusted=True), _EM("final_stretch", auc=0.7, trusted=False)) == "")
    cur_d = _dm.DumpModel(estimator=object(), auc=0.85, trusted=True, fitted_ts=1.0)
    big_drop = {"unseen_entries": 300.0, "unseen_dumps": 20.0, "new_auc_unseen": 0.70, "old_auc_unseen": 0.85}
    check("model gate: a dump-model refit that is untrusted, clearly worse, or much worse on unseen coins keeps the current model",
          _dm.keep_old(_dm.DumpModel(auc=0.86, trusted=False), cur_d) != "" and _dm.keep_old(_dm.DumpModel(auc=0.80, trusted=True), cur_d) != ""
          and _dm.keep_old(_dm.DumpModel(auc=0.84, trusted=True), cur_d) == ""
          and _dm.keep_old(_dm.DumpModel(auc=0.85, trusted=True, lift=big_drop), cur_d) != ""
          and _dm.keep_old(_dm.DumpModel(auc=0.85, trusted=True, lift={**big_drop, "unseen_entries": 75.0, "unseen_dumps": 6.0}), cur_d) == ""
          and _dm.keep_old(_dm.DumpModel(auc=0.5, trusted=False), None) == "")

    section("AI router")
    import asyncio as _aio

    import httpx as _httpx

    from brain.llm import AIRouter, Provider, _Key

    used: list[tuple[str, str]] = []
    router = AIRouter([Provider("gemini", "g-flash", [_Key("k")]), Provider("groq", "small", [_Key("a"), _Key("b")], smart_model="big")])

    async def _fake_call(p, key, prompt, *, want_json, max_tokens, smart=False):
        used.append((p.name, (p.smart_model or p.model) if smart else p.model))
        if len(used) == 2:  # the second call: Groq's JSON mode rejects its own output once
            req = _httpx.Request("POST", "https://api.groq.com")
            raise _httpx.HTTPStatusError("400", request=req, response=_httpx.Response(400, text='{"error":{"message":"Failed to generate JSON."}}', request=req))
        return '{"ok": 1}'

    router._call = _fake_call
    first = _aio.run(router.generate_json("x", smart=True, order=("groq", "gemini")))
    check("AI router: an explicit order puts Groq's large model first and names it", first == {"ok": 1} and used == [("groq", "big")] and router.model == "groq:big")
    second = _aio.run(router.generate_json("x", order=("groq", "gemini")))
    check("AI router: a JSON hiccup retries Groq once instead of dropping to a weaker provider", second == {"ok": 1}
          and [u[0] for u in used[1:]] == ["groq", "groq"] and router.model == "groq:small")
    used.clear()
    _aio.run(router.generate_json("x", order=("gemini",)))
    check("AI router: providers left out of an explicit order are skipped", [u[0] for u in used] == ["gemini"])
    limited = AIRouter([Provider("groq", "small", [_Key("only")], smart_model="big")])

    async def _limit_big(p, key, prompt, *, want_json, max_tokens, smart=False):
        model = (p.smart_model or p.model) if smart else p.model
        if model == "big":
            req = _httpx.Request("POST", "https://api.groq.com")
            AIRouter._raise(_httpx.Response(429, headers={"retry-after": "600"}, text="Rate limit reached for model big", request=req), key, model)
        return '{"ok": 2}'

    limited._call = _limit_big
    blocked_big = _aio.run(limited.generate_json("x", smart=True, order=("groq",)))
    small_after = _aio.run(limited.generate_json("x", order=("groq",)))
    check("AI router: a rate limit on the large model rests that model only; the small model on the same key still answers",
          blocked_big is None and small_after == {"ok": 2} and limited.model == "groq:small")

    section("crash radar")
    import shutil as _shutil
    import subprocess as _subprocess

    import json as _rjson

    from radar import events as _rev
    from radar import page as _rpage
    from radar import train as _rtrain
    from radar.model import Shape as _RShape
    from radar.model import Transformer as _RNet
    from radar.predict import Radar as _Radar
    from radar.watch import Watch as _RWatch
    from tools import radar_report as _rreport

    rrng = np.random.default_rng(0)
    tiny = _RNet(_RShape((6, 9, 5), (6, 9), 12, 16, 4, 2, 3))
    tiny.p = {k: v.astype(np.float64) for k, v in tiny.p.items()}
    tiny.p["ask"] += rrng.standard_normal((16, 3)) * 0.2
    rids = np.stack([rrng.integers(0, n, (3, 12)) for n in tiny.shape.inputs], -1)
    rshares = np.array([0.7, 0.3, 1.2])
    rlabels = (rids, np.r_[np.ones((2, 12)), [[1.0] * 7 + [0.0] * 5]], rrng.integers(0, 2, (3, 12, 3)).astype(float), rrng.random((3, 12, 3)), rshares)
    slopes, off_by = tiny.loss(*rlabels)[2], []
    for name, values in tiny.p.items():
        spot = tuple(rrng.integers(0, n) for n in values.shape)
        kept, sides = values[spot], []
        for nudge in (1e-5, -1e-5):
            values[spot] = kept + nudge
            guess_loss, answer_loss, _g = tiny.loss(*rlabels)
            sides.append(guess_loss + float(answer_loss @ rshares))
        values[spot] = kept
        slope = (sides[0] - sides[1]) / 2e-5
        off_by.append(abs(slope - slopes[name][spot]) / max(1e-4, abs(slope) + abs(slopes[name][spot])))
    check("crash radar: the hand-written learning math matches the numerical slope of every table in the model", max(off_by) < 1e-5 and len(off_by) == len(tiny.p))
    before_change = tiny.forward(rids)[1][:, :6].copy()
    rids[:, 6:] = 0
    check("crash radar: it never looks into the future, later trades do not change an earlier answer", np.allclose(before_change, tiny.forward(rids)[1][:, :6]))

    rcoins, rmodel = _rtrain.load(), _Radar.load()
    unseen, seen_at = _rtrain.moment([c for c in rcoins if c["born"] and c["start"] >= _rtrain.SPLIT], 15, 0)
    crashed = np.array([c["crash"] for c in unseen])
    deep_scores = _rtrain.scores(rmodel.nets, unseen, seen_at)
    wide_scores = np.array([rmodel.halves(c["raw"][:n])[1] for c, n in zip(unseen, seen_at, strict=True)][:40])
    check("crash radar: after 15 trades it tells the coins that crash later from the rest, on coins it never learned from (both halves together are in radar/README.md)",
          crashed.sum() == 44 and len(unseen) == 672 and _rtrain.ranking(crashed, deep_scores) > 0.92 and np.isfinite(wide_scores).all())

    rwatch, rtrades, held_now, rslot = _RWatch(b"c" * 32), [], {}, 1000
    rwatch.last_slot = rslot
    for n in range(150):
        who = b"c" * 32 if n in (0, 40) else bytes([int(rrng.integers(1, 60))]) * 32
        rslot += int(rrng.integers(0, 4))
        buys, amount = bool(n != 40 and (held_now.get(who, 0) <= 0 or rrng.random() < 0.7)), int(rrng.integers(10**6, 10**9))
        tokens_moved = amount if buys else int(held_now[who] * 0.5)
        rtrades.append((who, buys, 0.05 + n / 100, tokens_moved, rslot, 20 + n / 5, n % 10, 0.0 if buys else tokens_moved / held_now[who]))
        held_now[who] = held_now.get(who, 0) + (tokens_moved if buys else -tokens_moved)
        rwatch.trade(*rtrades[-1][:7])
    numbered = {w: i for i, w in enumerate(dict.fromkeys(t[0] for t in rtrades))}
    from_file = _rev.raw_trades(np.array([numbered[t[0]] for t in rtrades]), np.array([t[2] if t[1] else -t[2] for t in rtrades]), np.diff([1000] + [t[4] for t in rtrades]),
                                np.array([t[7] for t in rtrades]), np.array([t[5] for t in rtrades]), np.array([t[6] for t in rtrades]))
    check("crash radar: the bot gives it live exactly the numbers it learned from", np.allclose(np.array(rwatch.rows), from_file)
          and rwatch.chance() == rmodel.chance(from_file) and rwatch.highest == rwatch.last and _RWatch(b"").chance() is None)

    from radar import collect as _rcollect
    from radar import grow as _rgrow
    from radar.guarantee import alarm_level as _alarm_level
    from radar.guarantee import promise_kept as _promise_kept

    check("crash radar: the program behind a trade is read from its log, housekeeping programs do not count",
          [_rev.app_of([f"Program {p} invoke [1]" for p in ps]) for ps in (("ComputeBudget111111111111111111111111111111", _rev.APPS[3]), ("Unknown111",), ("ComputeBudget111111111111111111111111111111",), ())]
          == [4, _rev.OTHER_APP, 0, 0])
    with tempfile.TemporaryDirectory() as tmp_radar:
        rhome = Path(tmp_radar)
        collector = _rcollect.Collector(rhome)
        crash_at = rtrades[120][4]
        refused = collector.over(rwatch, crash_at)  # a ledger with holes teaches the wrong things
        rwatch.whole, rwatch.kept = True, False  # the same trades again, this time without a hole
        taken, twice = collector.over(rwatch, crash_at), collector.over(rwatch)
        written = collector.write(collector.take())
        (rhome / "coins_99999999_000000.npz").write_bytes(b"cut off")
        stored = _rcollect.read(sorted(rhome.glob("coins_*.npz")))
        kept = _rtrain.unpack(stored)[0]
        first_of_crash = next(n for n, t in enumerate(rtrades) if t[4] == crash_at)
        check("crash radar: a finished coin becomes one example, the crash itself left out of what the model gets to see, and a damaged file is skipped",
              not refused and taken and not twice and written is not None and kept["crash"] and len(kept["raw"]) == first_of_crash and np.allclose(kept["raw"], from_file[:first_of_crash], atol=0.01)
              and not any(rhome.glob("*.part")))
        check("crash radar: the examples hold no wallet address and no coin name", set(stored) == {"wallet", "sol", "gap", "part", "progress", "app", "star", "trades", "before", "crash", "from_birth", "crew", "start",
                                                                                                 "answers", "asked_at", "said_crash", "said_team", "remembered"}
              and stored["wallet"].max() < 60 and all(v.dtype.kind in "iufb" for v in stored.values()))
        check("crash radar: it knows how many new crashes wait, and does not train on a handful", _rgrow.new_crashes(rhome) == 1 and _rgrow.grow(rhome, [], say=lambda text: None) is None
              and not (rhome / _rgrow.HISTORY).exists())
    blind = _Radar({**rmodel.meta, "deep": 0.0, "wide": 0.0}, rmodel.nets)  # says the same about every coin
    trial_coins = [c for c in rcoins if c["born"] and c["start"] >= _rtrain.SPLIT and len(c["ids"]) >= 15]
    trial_coins = [c for c in trial_coins if c["crash"]][:12] + [c for c in trial_coins if not c["crash"]][:40]
    (worse, better, sure), (_b, _w, unsure) = _rgrow.duel(blind, rmodel, trial_coins), _rgrow.duel(rmodel, blind, trial_coins)
    check("crash radar: a new model only takes over when it clearly wins on the newest coins", better > worse and sure == 1.0 and unsure == 0.0 and _rgrow.SURE > 0.5)
    lives = rrng.random(500) ** 3
    check("crash radar: the promised share of false alarms is kept whatever the scores look like, and with too few coins it promises nothing",
          all(abs(_promise_kept(lives, a, 400)[0] - a) < 0.012 for a in (0.02, 0.05, 0.1)) and _alarm_level(lives[:15], 0.05) == float("inf"))
    long_coin = max((c for c in rcoins if 150 < len(c["raw"]) < 260), key=lambda c: len(c["raw"]))
    looked_at, whole_life = rmodel.life(long_coin["raw"])
    check("crash radar: a whole life read in one go gives the same answers as looking trade by trade",
          np.allclose(whole_life[::17], [rmodel.chance(long_coin["raw"][:n]) for n in looked_at[::17]], atol=1e-5))

    said = []
    for sig, creator_known in (("launch", True), ("", True)):
        rec = _uni.TokenRecord(mint=coin, curve=coin, created_ts=0.0, born_sig=sig, progress=50.0, pre_audited=True)
        rec.crowd, rec.radar, rec.crowd_changed = _NS(read=lambda: {"born": True}, from_birth=True), rwatch, creator_known
        _uni.MarketService._send_crowd(_NS(cfg=_NS(crowd_from_pct=35.0, crowd_every_s=0.5), _crews_known=lambda now: True, _event=lambda kind, body: said.append(body)), rec, 100.0)
    check("crash radar: the bots hear its opinion, but not when the launch itself was never heard",
          said[0]["radar_pct"] == round(100 * rwatch.last, 1) and "radar_top_pct" in said[0] and "radar_pct" not in said[1])
    check("crash radar: it only informs, a warning alone never stops a trade",
          evaluate_gate(clean_audit, snap, _Limits(), RugModel(), {"born": True, "sellers_pct": 40.0, "crew_pct": 0.0, "crews_known": True, "radar_pct": 99.0, "radar_top_pct": 99.0}).passed)

    check("crash radar: the page in the repository is built from the current model, data and code",
          (_rpage.HERE / "index.html").read_text(encoding="utf-8") == _rpage.build(_rpage.SCENES, (_rpage.HERE / "story.html").read_text(encoding="utf-8")))
    if _shutil.which("node"):
        import re as _re

        game = "\n;\n".join(_re.findall(r"<script>(.*?)</script>", (_rpage.HERE / "index.html").read_text(encoding="utf-8"), _re.S))
        parsed = _subprocess.run(["node", "--check", "-"], input=game, capture_output=True, text=True, encoding="utf-8", timeout=60)
        check("crash radar: the game on the page is valid JavaScript", len(game) > 5000 and parsed.returncode == 0)
        from paper.experiments.theory import bought_first as _bought_first

        pairs = [(0, 10), (5, 1), (18, 10), (40, 45)]
        formula = _re.search(r"const worth = (.*);\n", game).group(1)
        told = _subprocess.run(["node", "-e", f"const worth = {formula}; console.log(JSON.stringify({[list(p) for p in pairs]}.map(([a, b]) => b - worth(a, b))))"], capture_output=True, text=True, timeout=60)
        check("crash radar: what the page says about lost money is the formula of the paper", np.allclose(_rjson.loads(told.stdout), [_bought_first(*p) for p in pairs]))
        some = [c["raw"][:n] for c, n in zip(rcoins[::120], (8, 15, 40, 96, 97, 150, 300, 700) * 3, strict=False)]
        answer = _subprocess.run(["node", str(Path(__file__).with_name("radar_in_node.js"))], input=_rjson.dumps({"model": _rpage.model_file(), "raw": [r.tolist() for r in some]}),
                                 capture_output=True, text=True, timeout=60)
        browser = _rjson.loads(answer.stdout)["chance"] if answer.returncode == 0 else []
        check("crash radar: the browser gives the same answers as Python", len(browser) == len(some) and np.allclose(browser, [_Radar.load(_rpage.PAPER).chance(r) for r in some], atol=1e-6))
    warned_better = {f"w{i}": (80.0, [20.0 + i % 3]) for i in range(30)} | {f"q{i}": (3.0, [-20.0 + i % 3]) for i in range(30)}
    check("crash radar: the report says what its warnings were worth, and says so when it is too early",
          "clearly better" in _rreport.verdict(warned_better, 22.0) and "Too early" in _rreport.verdict({"a": (80.0, [1.0]), "b": (1.0, [2.0])}, 22.0))

    from tests.radar_board import check_board, check_demo
    from tests.radar_bugs import check_old_bugs
    from tests.radar_check import check_any_coin
    from tests.radar_future import check_predictions

    check_board(check)
    check_demo(check)
    check_old_bugs(check)
    check_any_coin(check, LAUNCH_LOGS)
    check_predictions(check)

    section("quick settings")
    from ipc import quick_settings as _qs

    with tempfile.TemporaryDirectory() as tmp_qs:
        qpath = Path(tmp_qs) / "quick_settings.json"
        loaded = _qs.load(qpath, max_age_s=0.0)
        saved = _qs.save({"cooloff_minutes": 99999, "cooloff_enabled": "off", "bogus": 1, "daily_loss_limit_sol": "x"}, qpath)
        check("quick settings fall back to defaults and clamp every value", loaded == _qs.defaults() and saved["cooloff_minutes"] == 1440
              and saved["cooloff_enabled"] is False and "bogus" not in saved and saved["daily_loss_limit_sol"] == _qs.defaults()["daily_loss_limit_sol"])
    off = {**_qs.defaults(), "market_brake_enabled": False, "overrides_enabled": False}
    adjusted = _qs.apply_to_params({**params, "min_market_roi": -5.0, "override_min_signs": 2}, off)
    check("switching a feature off neutralises it in every bot's rules", adjusted["min_market_roi"] == -100.0 and adjusted["override_min_signs"] == 0
          and _qs.apply_to_params(params, _qs.defaults()).get("skip_worst_devs") is True  # the worst-devs switch reaches every bot
          and (lambda p: _qs.apply_to_params(p, _qs.defaults()) is p)({**params, "skip_worst_devs": True}))

    section("published results")
    from tools import demo as _demo
    from tools import report as _report

    published = _report.load()
    numbers = _report.summarize(published)
    check("best stretch is the biggest low-to-high rise, and losses before it do not count", _report.best_stretch([-1.0, -2.0, 1.0, 0.5, 2.0, -3.0]) == (2, 4, 4.0))
    check("the published trades are in order and add up to the total", all(a.closed <= b.closed for a, b in zip(published, published[1:], strict=False))
          and abs(sum(t.pnl for t in published) - numbers["total_sol"]) < 1e-9)
    check("the report keeps the losing ending, not only the best stretch", numbers["stretch_sol"] > 3 and numbers["total_sol"] < -6)
    with tempfile.TemporaryDirectory() as tmp_demo:
        demo_db = Path(tmp_demo) / "demo.sqlite3"
        built = _demo.build(demo_db)
        demo_conn = open_reader(demo_db)
        demo_total = demo_conn.execute("SELECT SUM(net_realized_pnl_lamports) / 1e9 FROM positions_ledger").fetchone()[0]
        demo_conn.close()
        check("the demo database holds every published trade and the same total", built == len(published) and abs(demo_total - numbers["total_sol"]) < 1e-6)

    section("desktop app data layer")
    from ui.desktop_api import DesktopApi, _exit_label, _finite

    check("non-finite numbers become null for the window", _finite({"pf": float("inf"), "x": [float("nan"), 1.5]}) == {"pf": None, "x": [None, 1.5]})
    check("exit codes read as plain language", _exit_label("trailing_stop") == "Trailing stop" and _exit_label("reflex_dev_sell:abc").startswith("Creator sold"))
    api = DesktopApi()
    check("links refuse anything that is not a mint", "error" in api.open_link("pumpfun", "javascript:alert(1)"))
    check("links refuse unknown sites", api.open_link("evil", "So11111111111111111111111111111111111111112") == {"ok": False})
    check("unknown control actions are refused", api.control("format_disk").get("ok") is False)
    views = {name: getattr(api, name)() for name in ("status", "overview", "bots", "trades", "coins", "health", "costs", "training", "wallet", "chatter")}
    check("every view reads without error", all("error" not in v for v in views.values()))
    import ui.desktop_api as _dapi

    real_view = _dapi.OVERVIEW_VIEW_PATH
    with tempfile.TemporaryDirectory() as tmp_ov:
        _dapi.OVERVIEW_VIEW_PATH = Path(tmp_ov) / "overview_view.json"
        try:
            ov_before = api.overview()
            cleared = api.overview_clear()
            ov_after = api.overview()
            periods = api.overview_periods()
            reverted = api.overview_revert()
            ov_back = api.overview()
        finally:
            _dapi.OVERVIEW_VIEW_PATH = real_view
    check("overview clear saves the period to history, starts from zero, and revert brings it back (nothing deleted)",
          cleared.get("ok") and ov_after["closed_trades"] == 0 and ov_after["total_sol"] == 0 and len(periods["history"]) == 1
          and periods["history"][0]["closed_trades"] == ov_before["closed_trades"] and reverted.get("ok")
          and ov_back["closed_trades"] == ov_before["closed_trades"] and ov_back["since_ms"] == 0)
    reading = api._market_reading()  # status() only reads it while the bot runs, so check it directly too
    check("the market reading for the status line reads without error", reading is None or {"roi", "label", "coins"} <= set(reading))
    from db.schema import init_db as _init_db
    from trainer import overview_rule as _ovr

    with tempfile.TemporaryDirectory() as tmp_rule:
        db_rule, view_path = Path(tmp_rule) / "t.sqlite3", Path(tmp_rule) / "view.json"
        _init_db(db_rule)
        t0 = 1_795_000_000.0

        def _trade(conn, pid: str, net: int, closed_s: float) -> None:
            conn.execute("INSERT INTO positions_ledger (position_id, bot_id, execution_mode, venue, strategy_type, mint_or_symbol, status, "
                         "entry_signal_ts_ms, entry_spend_lamports, net_realized_pnl_lamports, closed_ts_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         (pid, "Bot_X", "PAPER_SIMULATE_TX", "PUMPFUN", "final_stretch", "MINT" + pid, "CLOSED_SL" if net < 0 else "CLOSED_TP",
                          int((closed_s - 60) * 1000), 100_000_000, net, int(closed_s * 1000)))

        rule_conn = _sqlite3.connect(db_rule)
        _trade(rule_conn, "a", -50_000_000, t0 + 3600)
        rule_conn.commit()
        _ovr.write_view({"since_ms": int(t0 * 1000), "history": []}, view_path)
        early = _ovr.daily_check(db_rule, now=t0 + 23 * 3600, path=view_path)
        reset = _ovr.daily_check(db_rule, now=t0 + 25 * 3600, path=view_path)
        after_reset = _ovr.read_view(view_path)
        _trade(rule_conn, "b", 30_000_000, t0 + 26 * 3600)
        rule_conn.commit()
        rule_conn.close()
        quiet = _ovr.daily_check(db_rule, now=t0 + 40 * 3600, path=view_path)
        kept = _ovr.daily_check(db_rule, now=t0 + 50 * 3600, path=view_path)
        after_keep = _ovr.read_view(view_path)
    check("daily overview rule: nothing before 24 h; a period that is down is saved to the history and the Overview starts from zero; "
          "one that is up keeps counting",
          early is None and reset and "reset" in reset and len(after_reset["history"]) == 1 and after_reset["history"][0]["auto"]
          and after_reset["history"][0]["total_sol"] == -0.05 and after_reset["since_ms"] == int((t0 + 25 * 3600) * 1000)
          and quiet is None and kept and "kept" in kept and after_keep["since_ms"] == after_reset["since_ms"] and len(after_keep["history"]) == 1)

    from tests.backup import check_backup, check_long_runs
    from tests.best_case import check_best_case
    from tests.big import check_big
    from tests.earn import check_earn
    from tests.feeds import check_feeds
    from tests.gap import check_gap
    from tests.graduates import check_graduates
    from tests.history import check_history
    from tests.live import check_live
    from tests.luck import check_luck
    from tests.more import check_more
    from tests.new_day import check_new_day
    from tests.past_day import check_past_day
    from tests.pilot import check_pilot
    from tests.playground import check_playground
    from tests.radar_days import check_days, check_round, check_words
    from tests.radar_simple import check_simple
    from tests.record import check_record
    from tests.road import check_road
    from tests.skill import check_skill
    from tests.stamp import check_stamp
    from tests.start import check_start
    from tests.traders import check_ahead, check_traders
    from tests.radar_steady import check_steady

    check_backup(check)
    check_long_runs(check)
    check_feeds(check, LAUNCH_LOGS)
    check_traders(check)
    check_ahead(check)
    check_graduates(check)
    check_history(check)
    check_simple(check)
    check_days(check)
    check_round(check)
    check_words(check)
    check_playground(check)
    check_luck(check)
    check_gap(check)
    check_pilot(check)
    check_earn(check)
    check_best_case(check)
    check_past_day(check)
    check_new_day(check)
    check_big(check)
    check_road(check)
    check_more(check)
    check_live(check, LAUNCH_LOGS)
    check_record(check, LAUNCH_LOGS)
    check_start(check)
    check_skill(check)
    check_stamp(check)
    check_steady(check)

    print(f"\n{_passed} passed, {len(_failures)} failed")
    for label in _failures:
        print("  FAILED:", label)
    return 0 if not _failures else 1


if __name__ == "__main__":
    sys.exit(main())
