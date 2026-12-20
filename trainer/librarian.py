"""The librarian: the team's shared knowledge, rebuilt every hour from the bot's own records.

Everything here is measured on our recorded coins and trades, or (the research section) a claim that was tested on them:
- the math: what an entry at each curve level did with neutral exits (graduated, dumped, average, median);
- signals: how entries did by the flow they showed (buy/sell ratio, net buying, buyers, time watched, holders, bundles, creator);
- the best coins of the last 24 h and how each looked when a bot could have bought it;
- the worst devs: creators whose coins keep dumping or rugging;
- the best traders: the tracked wallets whose buys were most worth following;
- our own best and worst trades of the last 24 h;
- a playbook (when to ape in, when to get out, when to hold, when to sell fast) written from those numbers.

Competitors read a short digest in every prompt plus per-coin flags (a worst-dev creator, smart wallets buying); the Team view and
memory/Shared memory.md show all of it. Nothing here trades: it is memory, and every number says how many coins it rests on.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import DATA_DIR
from db.filters import not_arena

KNOWLEDGE_PATH = DATA_DIR / "arena" / "knowledge.json"
PLATFORM_LAUNCHES = 150  # a "creator" with this many launches on record is a launch platform or deploy bot, not one dev
BANDS = ((60.0, 70.0), (70.0, 80.0), (80.0, 90.0), (90.0, 96.0))
PLAY_LO, PLAY_HI = 60.0, 96.0
# (feature, label, bucket edges, unit) for the signal tables; buckets are [-inf, e0), [e0, e1), ... [eN, inf)
SIGNALS = (
    ("bs30", "buy/sell ratio, last 30 s", (0.8, 1.3, 2.2), ""),
    ("in30", "net buying, last 30 s", (0.0, 4.0, 12.0), " SOL"),
    ("u60", "distinct buyers, last 60 s", (10.0, 20.0, 30.0), ""),
    ("obs", "time the coin was watched", (120.0, 300.0, 900.0), " s"),
    ("top10", "top-10 holders' share", (20.0, 30.0, 40.0), "%"),
    ("bundler", "bought in the launch bundle", (1.0, 5.0, 15.0), "%"),
    ("creator_prior", "creator's earlier launches", (1.0, 3.0, 10.0), ""),
)
# claims from outside research and from our own experiments, each with what our data said (memory/Notes/*research*.md)
RESEARCH = (
    ("held", "Consolidation beats chasing: at 70% of the curve, coins with more sells than buys for a moment did best; a one-sided spike "
             "(4+ buys per sell, 10+ SOL net in 30 s) is a dump warning (those entries dumped 10% of the time vs 5.5%)."),
    ("held", "Slow, steady coins beat fast fills: coins that took 30+ min to reach 85% graduated 87% of the time vs 69% for coins that got "
             "there within 5 min; the bots' own entries after 5-15 min of watching averaged +14% vs +4%."),
    ("held", "Hot and cold markets persist for 1-2 hours: after a cold 2 h the next coins averaged -10%, after a warm one +7%. Sitting out a "
             "cold market is a valid decision."),
    ("held", "After graduation the BOOST buying lifts the pool price for about 3 minutes (median x1.12 at +3 min, x0.75 at +10, x0.35 at "
             "+30): live holds of 2 minutes made +45% vs +23% when sold at graduation."),
    ("held", "Graduation sells at about 93% of the final curve price after the token account's rent refund; a round trip costs about 2.5%."),
    ("held", "A creator with an earlier graduate is the best positive sign we have (inside 75-92% of the curve 64-66% won and none dumped), "
             "but it is rare."),
    ("held", "Coordinated dumps: a bundle of wallets sells 2-3% of the supply each in the same second and the price falls about 90%; no exit "
             "is fast enough, so the lever is not buying them (the dump-risk model's safest fifth had no dumps)."),
    ("rejected", "Buying a 40-50% pullback (the scalper's dip buy) lost on every variant and every day (-5% to -19% on average)."),
    ("rejected", "Fast fills / 'if it has not bonded in 10 minutes the odds drop': the opposite held on our coins."),
    ("rejected", "Time of day: no stable effect over 3.5 days."),
    ("rejected", "Crowds: 30+ buyers in a minute averaged -8.6% vs -1.4%; heavy buying is not a buy signal."),
    ("rejected", "AI hype scores and most social mentions: not predictive before graduation (most mentions name coins that already graduated)."),
    ("partly", "Copying smart wallets: out of sample 7 points better than comparable entries but still -3.7% on average; a sign, not a strategy."),
)


def _bucket_label(edges: tuple[float, ...], i: int, unit: str) -> str:
    def f(x: float) -> str:
        return f"{x:g}"

    if i == 0:
        return f"under {f(edges[0])}{unit}"
    if i == len(edges):
        return f"{f(edges[-1])}{unit} or more"
    return f"{f(edges[i - 1])}-{f(edges[i])}{unit}"


def _stats(roi: np.ndarray, dump_pct: float) -> dict[str, Any]:
    if not len(roi):
        return {"n": 0}
    return {"n": int(len(roi)), "avg": round(float(np.mean(roi)), 1), "median": round(float(np.median(roi)), 1),
            "won_pct": round(100.0 * float(np.mean(roi > 0)), 0), "dumped_pct": round(100.0 * float(np.mean(roi <= dump_pct)), 1)}


def _creators(db_path: Path, mints: list[str]) -> dict[str, tuple[str, str]]:
    """mint -> (creator, symbol)."""
    out: dict[str, tuple[str, str]] = {}
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        for i in range(0, len(mints), 900):
            part = mints[i:i + 900]
            for mint, creator, symbol in conn.execute(
                    f"SELECT mint_address, creator_address, symbol FROM token_audit_cache WHERE mint_address IN ({','.join('?' * len(part))})", part):
                out[mint] = (str(creator or ""), str(symbol or "")[:16])
    finally:
        conn.close()
    return out


def build(db_path: Path) -> dict[str, Any]:
    """The whole knowledge base from the replay corpus and the database (seconds; run it in the process pool)."""
    from trainer import creators as cr
    from trainer import dump_model as dm
    from trainer import replay as rp
    from trainer.training import recent_tapes

    from trainer import calibration

    calibration.ensure_applied()
    tapes = recent_tapes()
    try:
        rp.add_creator_history(tapes, db_path)
    except Exception:  # the knowledge still builds without the creator columns
        pass
    corpus = rp.Corpus.build(tapes)
    data = dm.samples(corpus)
    ok = ~np.isnan(data["roi"])
    X, roi, coins = data["X"][ok], data["roi"][ok], data["coins"][ok]
    col = {name: i for i, name in enumerate(dm.FEATURES)}
    prog = X[:, col["progress"]]
    dump = dm.DUMP_ROI_PCT
    now = time.time()
    newest = max((t.first_ts for t in corpus.tapes), default=now)
    graduated = np.array([not math.isnan(t.complete_t) or not math.isnan(t.graduated_ts) for t in corpus.tapes], dtype=bool)

    # ---------------------------------------------------------------- the math: each band, a bot's first chance per coin
    bands = []
    for lo, hi in BANDS:
        m = (prog >= lo) & (prog < hi)
        idx = np.flatnonzero(m)
        _, first = np.unique(coins[idx], return_index=True)
        pick = idx[first]
        st = _stats(roi[pick], dump)
        st.update({"band": f"{lo:.0f}-{hi:.0f}%", "graduated_pct": round(100.0 * float(np.mean(graduated[coins[pick]])), 0) if len(pick) else None})
        bands.append(st)

    # ---------------------------------------------------------------- signals inside the playable zone
    zone = (prog >= PLAY_LO) & (prog < PLAY_HI)
    signals = []
    for feat, label, edges, unit in SIGNALS:
        if feat not in col:
            continue
        v = X[:, col[feat]]
        rows = []
        for i in range(len(edges) + 1):
            lo_e = -math.inf if i == 0 else edges[i - 1]
            hi_e = math.inf if i == len(edges) else edges[i]
            m = zone & ~np.isnan(v) & (v >= lo_e) & (v < hi_e)
            st = _stats(roi[m], dump)
            if st["n"] >= 20:
                rows.append({"range": _bucket_label(edges, i, unit), **st})
        if len(rows) >= 2:
            signals.append({"signal": label, "buckets": rows})

    # ---------------------------------------------------------------- per coin: best entry, dumped, creator
    mints = [t.mint for t in corpus.tapes]
    owners = _creators(db_path, mints)
    rugs = set()
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=30)
        rugs = {r[0] for r in conn.execute("SELECT DISTINCT mint FROM feature_snapshots WHERE label = 'rug'")}
        conn.close()
    except sqlite3.Error:
        pass
    coin_best: dict[int, int] = {}
    coin_dumped = np.zeros(corpus.coins, dtype=bool)
    for j in np.flatnonzero(zone):
        k = int(coins[j])
        if roi[j] <= dump:
            coin_dumped[k] = True
        if k not in coin_best or roi[j] > roi[coin_best[k]]:
            coin_best[k] = j
    bad = np.array([coin_dumped[k] or mints[k] in rugs for k in range(corpus.coins)], dtype=bool)

    # ---------------------------------------------------------------- the best coins of the last 24 h
    best_coins = []
    recent = [k for k in coin_best if corpus.tapes[k].first_ts >= newest - 86_400]
    for k in sorted(recent, key=lambda k: -roi[coin_best[k]])[:10]:
        j = coin_best[k]
        if roi[j] <= 0:
            break
        creator, symbol = owners.get(mints[k], ("", ""))
        best_coins.append({"symbol": symbol or mints[k][:6], "mint": mints[k], "entry_pct": round(float(prog[j]), 1), "roi": round(float(roi[j]), 1),
                           "graduated": bool(graduated[k]), "bs30": round(float(X[j, col["bs30"]]), 2), "in30": round(float(X[j, col["in30"]]), 1),
                           "u60": int(X[j, col["u60"]]), "watched_min": round(float(X[j, col["obs"]]) / 60.0, 1)})

    # ---------------------------------------------------------------- the worst devs (and what an earlier dump predicts)
    by_creator: dict[str, list[int]] = {}
    for k, mint in enumerate(mints):
        creator = owners.get(mint, ("", ""))[0]
        if creator and creator not in cr.NOT_A_CREATOR:
            by_creator.setdefault(creator, []).append(k)
    history = {}
    try:
        history = cr.load(db_path)
    except Exception:
        history = {}
    worst = []
    for creator, ks in by_creator.items():
        launches = len(history.get(creator) or ks)
        if launches >= PLATFORM_LAUNCHES:
            continue
        n_bad = int(bad[ks].sum())
        if n_bad >= 2 and n_bad * 2 >= len(ks):
            grads = sum(1 for c in history.get(creator) or [] if c[1] is not None)
            worst.append({"creator": creator, "launches": launches, "seen": len(ks), "dumped_or_rugged": n_bad, "graduated": grads,
                          "last": max(corpus.tapes[k].first_ts for k in ks)})
    worst.sort(key=lambda w: (-w["dumped_or_rugged"], -w["last"]))
    # does an earlier dump by the same creator predict the next one? (only coins with an earlier coin by that creator on tape)
    seen_before, dumped_before = [], []
    for ks in by_creator.values():
        order = sorted(ks, key=lambda k: corpus.tapes[k].first_ts)
        for i, k in enumerate(order[1:], start=1):
            seen_before.append(bool(bad[k]))
            dumped_before.append(bool(bad[order[:i]].any()))
    seen_before_a, dumped_before_a = np.array(seen_before, dtype=bool), np.array(dumped_before, dtype=bool)
    repeat = {"coins": int(len(seen_before_a)),
              "after_a_dump_pct": round(100.0 * float(seen_before_a[dumped_before_a].mean()), 0) if dumped_before_a.sum() >= 10 else None,
              "after_a_dump_n": int(dumped_before_a.sum()),
              "otherwise_pct": round(100.0 * float(seen_before_a[~dumped_before_a].mean()), 0) if (~dumped_before_a).sum() >= 10 else None,
              "base_pct": round(100.0 * float(bad.mean()), 0) if len(bad) else None}

    # ---------------------------------------------------------------- the best traders and our own trades
    traders, ours_best, ours_worst = [], [], []
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=30)
        for w, n, wr, avg, hold, src in conn.execute(
                "SELECT wallet_address, total_observed_trades, follower_2s_win_rate, follower_2s_avg_roi_pct, median_hold_seconds, discovery_source "
                "FROM tracked_wallets WHERE is_blacklisted = 0 AND total_observed_trades >= 5 AND follower_2s_avg_roi_pct IS NOT NULL "
                "AND last_updated_ts >= ? ORDER BY follower_2s_avg_roi_pct * MIN(total_observed_trades, 20) DESC LIMIT 12", (int(now) - 72 * 3600,)):
            traders.append({"wallet": w, "trades": int(n or 0), "follower_win_pct": round(100.0 * float(wr or 0), 0),
                            "follower_avg_pct": round(float(avg or 0), 1), "median_hold_s": int(hold or 0), "source": src})
        since_ms = int((now - 86_400) * 1000)
        rows = conn.execute(
            "SELECT p.bot_id, p.mint_or_symbol, COALESCE(a.symbol, ''), p.entry_progress, p.net_realized_pnl_lamports, p.net_realized_roi_pct, p.exit_reason "
            "FROM positions_ledger p LEFT JOIN token_audit_cache a ON a.mint_address = p.mint_or_symbol "
            f"WHERE p.closed_ts_ms >= ? AND p.status != 'REVERTED_ENTRY' AND p.net_realized_pnl_lamports IS NOT NULL AND {not_arena('p')} "
            "ORDER BY p.net_realized_pnl_lamports DESC",
            (since_ms,)).fetchall()
        conn.close()

        def trade(r: tuple[Any, ...]) -> dict[str, Any]:
            return {"bot": r[0], "symbol": r[2] or str(r[1])[:6], "entry_pct": round(float(r[3] or 0), 1), "sol": round(int(r[4] or 0) / 1e9, 4),
                    "roi": round(float(r[5] or 0), 1), "exit": str(r[6] or "")}

        ours_best = [trade(r) for r in rows[:5] if int(r[4] or 0) > 0]
        ours_worst = [trade(r) for r in rows[::-1][:5] if int(r[4] or 0) < 0]
    except sqlite3.Error:
        pass

    knowledge = {"built_ts": now, "coins": int(corpus.coins), "entries": int(len(roi)), "days": round((newest - min((t.first_ts for t in corpus.tapes),
                 default=newest)) / 86_400, 1), "dump_threshold_pct": dump, "bands": bands, "signals": signals, "best_coins": best_coins,
                 "worst_devs": worst[:40], "worst_devs_total": len(worst), "repeat_dumpers": repeat, "best_traders": traders,
                 "our_best_trades": ours_best, "our_worst_trades": ours_worst,
                 "research": [{"status": s, "text": t} for s, t in RESEARCH]}
    knowledge["playbook"] = playbook(knowledge)
    return knowledge


def _band(k: dict[str, Any], name: str) -> dict[str, Any] | None:
    return next((b for b in k.get("bands") or [] if b.get("band") == name and b.get("n", 0) >= 20), None)


def _bucket(k: dict[str, Any], signal: str, rng: str) -> dict[str, Any] | None:
    sig = next((s for s in k.get("signals") or [] if s["signal"] == signal), None)
    return next((b for b in (sig or {}).get("buckets") or [] if b["range"] == rng), None)


def playbook(k: dict[str, Any]) -> dict[str, list[str]]:
    """When to ape in, get out, hold and sell fast, in plain sentences with the numbers they rest on."""
    ape_in, out, hold, fast = [], [], [], []
    bands = [b for b in k.get("bands") or [] if b.get("n", 0) >= 20]
    if bands:
        best = max(bands, key=lambda b: b["avg"])
        worst = min(bands, key=lambda b: b["avg"])
        ape_in.append(f"Best entry level on {k.get('coins')} recorded coins: {best['band']} of the curve (average {best['avg']:+.1f}%, median "
                      f"{best['median']:+.1f}%, {best['dumped_pct']:.0f}% dumped, {best['n']} coins). Worst: {worst['band']} ({worst['avg']:+.1f}%).")
    # the strongest contrasts in the signal tables, best bucket against worst (only buckets with 100+ entries)
    contrasts = []
    for sig in k.get("signals") or []:
        rows = [b for b in sig["buckets"] if b["n"] >= 100]
        if len(rows) < 2:
            continue
        good, poor = max(rows, key=lambda b: b["avg"]), min(rows, key=lambda b: b["avg"])
        contrasts.append((good["avg"] - poor["avg"] + 0.5 * (poor["dumped_pct"] - good["dumped_pct"]), sig["signal"], good, poor))
    for _score, label, good, poor in sorted(contrasts, key=lambda c: -c[0])[:4]:
        ape_in.append(f"{label[0].upper()}{label[1:]}: {good['range']} averaged {good['avg']:+.1f}% ({good['dumped_pct']:.0f}% dumped, {good['n']} entries) vs "
                      f"{poor['avg']:+.1f}% ({poor['dumped_pct']:.0f}% dumped) at {poor['range']}.")
    rep = k.get("repeat_dumpers") or {}
    if rep.get("after_a_dump_pct") is not None and rep.get("otherwise_pct") is not None:
        gap = rep["after_a_dump_pct"] - rep["otherwise_pct"]
        strength = "a strong warning" if gap >= 15 else "a warning" if gap >= 7 else "only a weak sign"
        ape_in.append(f"A creator whose earlier coin dumped or rugged is {strength}: the next coin did too {rep['after_a_dump_pct']:.0f}% of the time vs "
                      f"{rep['otherwise_pct']:.0f}% otherwise ({rep['after_a_dump_n']} cases). {k.get('worst_devs_total', 0)} creators are on the worst-devs list.")
    # 2026-11-20 deep dive (tools/research/deep_*.py, calibrated replay of every recorded coin, judged day by day)
    ape_in.append("Sit out when the coins of the last 2 hours lost 15%+: the best bot's rules averaged -10.9% a trade there (worse on 3 of 4 days) "
                  "vs +6% to +16% in every other mood.")
    ape_in.append("Skip 07-11 UTC (midnight to 4 am Mountain): the weakest window for every rule set tested, every day (Bot_02's rules -8.5% a "
                  "trade there vs +16.6% at other hours).")
    out += ["Don't panic-sell. Replayed on every recorded coin, selling when one wallet dumps 2% of the supply, a tight -20% stop, a stall "
            "exit or a curve-drop exit each made LESS money than holding, for the best bot's rules and the take-profit strategy alike: they "
            "sell coins that would have recovered. The dumps that hurt are instant (-85% in seconds); no exit catches them, so avoid them at entry.",
            "Keep one wide catastrophe stop (about -55% to -60%); tighter stops cut coins that would have graduated.",
            "Get out at a target or at graduation, not in between: a +30% target was the steadiest (63% won, +8.0% a trade, every day +5.5% "
            "or better); +10% wins more often (79%) but makes only +4.8% a trade."]
    late = _band(k, "90-96%")
    hold.append("Hold a graduated coin about 2 minutes: live, 57 coins held 2 min past graduation averaged +44% vs +19% for 54 sold at graduation.")
    hold.append("Riding to graduation from an early entry made the most money: the best bot's rules +13.9% a trade, positive every day, but "
                "only 43% of trades win. A high win rate and the most profit are different strategies.")
    if late:
        hold.append(f"Late entries rarely pay: {late['graduated_pct']:.0f}% of coins bought at 90-96% graduated, yet they averaged {late['avg']:+.1f}% "
                    "after costs and the graduation haircut. Hold to graduation only what you bought earlier on the curve.")
    fast += ["Sell a graduated coin within 5 minutes: x1.12 at +3 min, then x0.75 at +10 and x0.35 at +30.",
             "Treat a one-sided spike (4+ buys per sell, 10+ SOL net in 30 s) as a skip signal: those entries dumped about twice as often.",
             "At a target, sell everything: taking just the stake back and letting the rest ride did worse (+50% target: +7.9% vs +9.0% a trade)."]
    return {"ape_in": ape_in, "get_out": out, "hold": hold, "sell_fast": fast}


def digest(k: dict[str, Any] | None) -> str:
    """The short version every competitor reads before each decision."""
    if not k:
        return "- (the librarian has not built the knowledge base yet)"
    pb = k.get("playbook") or {}
    bands = "; ".join(f"{b['band']} avg {b['avg']:+.1f}% ({b['dumped_pct']:.0f}% dumped, {b.get('graduated_pct') or 0:.0f}% graduated)"
                      for b in k.get("bands") or [] if b.get("n", 0) >= 20)
    lines = [f"Measured on {k.get('coins')} recorded coins over {k.get('days')} days (rebuilt hourly):", f"- Entry levels with neutral exits: {bands}."]
    for title, key, n in (("Ape in", "ape_in", 4), ("Get out", "get_out", 2), ("Hold", "hold", 2), ("Sell fast", "sell_fast", 2)):
        for text in (pb.get(key) or [])[:n]:
            lines.append(f"- {title}: {text}")
    lines.append("- Coin lines flag WORST DEV creators (their coins kept dumping) and count smart-wallet buys (the best tracked traders).")
    return "\n".join(lines)


def save(k: dict[str, Any], path: Path = KNOWLEDGE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(k), encoding="utf-8")
    tmp.replace(path)


def load(path: Path = KNOWLEDGE_PATH) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def job_build(db_path: str) -> dict[str, Any]:
    """Process-pool job: build and save; returns a one-line summary."""
    k = build(Path(db_path))
    save(k)
    return {"coins": k["coins"], "worst_devs": k["worst_devs_total"], "best_traders": len(k["best_traders"]), "best_coins": len(k["best_coins"])}


def note_lines(k: dict[str, Any] | None) -> list[str]:
    """The knowledge as Markdown for memory/Shared memory.md."""
    if not k:
        return []
    built = time.strftime("%Y-%m-%d %H:%M", time.localtime(k.get("built_ts") or 0))
    out = ["", "## What the team knows", "", f"Rebuilt {built} from {k.get('coins')} recorded coins ({k.get('days')} days) and the bots' own trades. "
           "Each number says how many coins it rests on.", ""]
    pb = k.get("playbook") or {}
    for title, key in (("When to ape in", "ape_in"), ("When to get out", "get_out"), ("When to hold", "hold"), ("When to sell fast", "sell_fast")):
        out += [f"### {title}", ""] + [f"- {t}" for t in pb.get(key) or []] + [""]
    out += ["### The math: buying at each curve level (first chance per coin, neutral exits)", "",
            "| Bought at | Coins | Graduated | Dumped | Average | Median | Won |", "|---|---|---|---|---|---|---|"]
    for b in k.get("bands") or []:
        if b.get("n"):
            out.append(f"| {b['band']} | {b['n']} | {b.get('graduated_pct') or 0:.0f}% | {b['dumped_pct']:.0f}% | {b['avg']:+.1f}% | {b['median']:+.1f}% | {b['won_pct']:.0f}% |")
    for sig in k.get("signals") or []:
        out += ["", f"### Signal: {sig['signal']}", "", "| Range | Entries | Average | Dumped | Won |", "|---|---|---|---|---|"]
        out += [f"| {b['range']} | {b['n']} | {b['avg']:+.1f}% | {b['dumped_pct']:.0f}% | {b['won_pct']:.0f}% |" for b in sig["buckets"]]
    out += ["", "### Best coins of the last 24 hours (best moment to buy, neutral exits)", "",
            "| Coin | Bought at | Result | Graduated | Buy/sell 30 s | Net buying 30 s | Buyers 60 s | Watched |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| {c['symbol']} ({c['mint'][:6]}) | {c['entry_pct']}% | {c['roi']:+.0f}% | {'yes' if c['graduated'] else 'no'} | {c['bs30']} | "
            f"{c['in30']:+.1f} SOL | {c['u60']} | {c['watched_min']} min |" for c in k.get("best_coins") or []] or ["| none yet |"]
    rep = k.get("repeat_dumpers") or {}
    out += ["", f"### Worst devs ({k.get('worst_devs_total', 0)} creators whose coins mostly dumped or rugged)", ""]
    if rep.get("after_a_dump_pct") is not None:
        out.append(f"After one of a creator's coins dumped or rugged, the next dumped {rep['after_a_dump_pct']:.0f}% of the time vs "
                   f"{rep.get('otherwise_pct')}% otherwise ({rep['after_a_dump_n']} cases; base rate {rep.get('base_pct')}%).")
        out.append("")
    out += ["| Creator | Launches on record | Seen | Dumped or rugged | Graduated |", "|---|---|---|---|---|"]
    out += [f"| {w['creator']} | {w['launches']} | {w['seen']} | {w['dumped_or_rugged']} | {w['graduated']} |" for w in (k.get("worst_devs") or [])[:25]]
    out += ["", "### Best traders (tracked wallets; following their buys 2 s later)", "", "| Wallet | Trades | Followers won | Followers averaged | Median hold |",
            "|---|---|---|---|---|"]
    out += [f"| {t['wallet']} | {t['trades']} | {t['follower_win_pct']:.0f}% | {t['follower_avg_pct']:+.1f}% | {t['median_hold_s']} s |" for t in k.get("best_traders") or []]
    for title, key in (("Our best trades (24 h)", "our_best_trades"), ("Our worst trades (24 h)", "our_worst_trades")):
        out += ["", f"### {title}", ""] + [f"- {t['bot']} {t['symbol']}: bought at {t['entry_pct']}%, {t['roi']:+.0f}% ({t['sol']:+.4f} SOL), exit {t['exit']}"
                                            for t in k.get(key) or []]
    out += ["", "### Research claims and what our data said", ""] + [f"- **{r['status']}**: {r['text']}" for r in k.get("research") or []]
    return out
