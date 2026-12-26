"""SQLite schema, pragmas and migrations.

Design rules:
* **One writer process** (the tournament). SQLite serialises writers, so letting several processes
  write would just produce ``SQLITE_BUSY`` stalls; other processes open the file read-only.
* **Integers for money.** Every SOL amount is stored in lamports (INTEGER) so PnL never drifts
  through float rounding. Ratios/percentages are REAL.
* Every simulation, AI call, credit and paid-API spend is logged, because the live gate and the
  nightly audit are only as honest as this ledger.
* Schema changes go through ``MIGRATIONS`` keyed by ``PRAGMA user_version``.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import aiosqlite

PRAGMAS: tuple[str, ...] = (
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA temp_store=MEMORY",
    "PRAGMA mmap_size=268435456",  # 256 MiB is plenty; the blueprint's 30 GB value buys nothing
    # Fills and positions arrive as independent bus messages (a fill can precede its position row),
    # so referential order is not enforced; every write is idempotent instead.
    "PRAGMA foreign_keys=OFF",
    "PRAGMA busy_timeout=5000",
)

SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS tracked_wallets (
    wallet_address          TEXT PRIMARY KEY,
    label                   TEXT NOT NULL,
    discovery_source        TEXT NOT NULL,              -- 'manual_seed' | 'auto_harvester' | 'cex_fresh_cluster'
    funding_parent_address  TEXT,
    first_seen_ts           INTEGER NOT NULL,
    total_observed_trades   INTEGER NOT NULL DEFAULT 0,
    open_market_buy_ratio   REAL NOT NULL DEFAULT 0.0,  -- share of buys made with own SOL on the curve/AMM
    follower_2s_win_rate    REAL NOT NULL DEFAULT 0.0,  -- would a copier entering 2 s later have profited?
    follower_2s_avg_roi_pct REAL NOT NULL DEFAULT 0.0,
    median_hold_seconds     REAL NOT NULL DEFAULT 0.0,
    early_dump_count        INTEGER NOT NULL DEFAULT 0, -- sells < 45 s after buy
    is_blacklisted          INTEGER NOT NULL DEFAULT 0,
    blacklist_reason        TEXT,
    last_updated_ts         INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS token_audit_cache (
    mint_address            TEXT PRIMARY KEY,
    symbol                  TEXT,
    name                    TEXT,
    metadata_uri            TEXT,
    metadata_hash           TEXT,       -- sha256 of the metadata JSON
    image_hash              TEXT,       -- sha256 of the image bytes (copycat detection)
    twitter_url             TEXT,
    token_program           TEXT,       -- SPL Token or Token-2022
    quote_mint              TEXT,       -- '' for SOL-paired coins
    is_mayhem               INTEGER NOT NULL DEFAULT 0,
    is_holder_reward        INTEGER NOT NULL DEFAULT 0,
    creator_address         TEXT,
    deployer_address        TEXT,
    deployer_parent_address TEXT,
    creation_slot           INTEGER,
    creation_ts             INTEGER,
    dev_initial_buy_tokens  INTEGER,
    mint_auth_revoked       INTEGER,
    freeze_auth_revoked     INTEGER,
    dangerous_extensions    TEXT,       -- Token-2022 extensions that allow seizure / transfer hooks
    top10_holder_pct        REAL,
    dev_holder_pct          REAL,
    slot0_bundler_pct       REAL,
    unique_signer_ratio     REAL,
    trade_size_gini         REAL,
    inter_arrival_cv        REAL,
    deployer_rugs_72h       INTEGER,
    rug_probability_score   REAL,
    ai_viral_score          REAL,
    ai_narrative_category   TEXT,
    graduated_to_dex        INTEGER NOT NULL DEFAULT 0,
    graduation_ts           INTEGER,
    pool_address            TEXT,
    outcome_label           TEXT,       -- filled later: 'rug' | 'dump' | 'graduated' | 'runner' | 'dead'
    last_updated_ts         INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS bot_genomes (
    bot_id                  TEXT PRIMARY KEY,           -- 'Bot_01' .. 'Bot_20'
    generation              INTEGER NOT NULL DEFAULT 1,
    parent_a                TEXT,
    parent_b                TEXT,
    strategy_type           TEXT NOT NULL,              -- 'final_stretch' | 'wallet_convergence' | 'second_leg' | 'cex_momentum'
    params_json             TEXT NOT NULL,
    frozen_at_ts            INTEGER,                    -- start of the out-of-sample window
    total_trades            INTEGER NOT NULL DEFAULT 0,
    winning_trades          INTEGER NOT NULL DEFAULT 0,
    reverted_simulations    INTEGER NOT NULL DEFAULT 0,
    gross_profit_lamports   INTEGER NOT NULL DEFAULT 0,
    gross_loss_lamports     INTEGER NOT NULL DEFAULT 0,
    total_costs_lamports    INTEGER NOT NULL DEFAULT 0, -- fees + tips + priority + net rent
    net_pnl_lamports        INTEGER NOT NULL DEFAULT 0,
    profit_factor           REAL NOT NULL DEFAULT 0.0,
    max_drawdown_pct        REAL NOT NULL DEFAULT 0.0,
    sharpe_ratio            REAL NOT NULL DEFAULT 0.0,
    oos_trades              INTEGER NOT NULL DEFAULT 0,
    oos_profit_factor       REAL NOT NULL DEFAULT 0.0,
    oos_pf_lower_95         REAL NOT NULL DEFAULT 0.0,  -- bootstrap lower bound
    oos_revert_rate         REAL NOT NULL DEFAULT 0.0,
    oos_max_drawdown_pct    REAL NOT NULL DEFAULT 0.0,
    oos_expectancy_lamports INTEGER NOT NULL DEFAULT 0,
    eligible_for_live       INTEGER NOT NULL DEFAULT 0, -- passed every out-of-sample check
    is_alive                INTEGER NOT NULL DEFAULT 1,
    updated_ts              INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS positions_ledger (
    position_id                 TEXT PRIMARY KEY,
    bot_id                      TEXT NOT NULL,
    execution_mode              TEXT NOT NULL,          -- 'PAPER_SIMULATE_TX'
    venue                       TEXT NOT NULL,          -- 'PUMPFUN' | 'PUMPSWAP' | 'JUPITER' | 'ALPACA' | 'ROBINHOOD'
    strategy_type               TEXT NOT NULL,
    mint_or_symbol              TEXT NOT NULL,
    signal_id                   INTEGER,
    status                      TEXT NOT NULL,          -- 'OPEN' | 'PARTIAL' | 'CLOSED_TP' | 'CLOSED_SL' | 'CLOSED_TIME' | 'CLOSED_ANTIRUG' | 'CLOSED_MIRROR' | 'REVERTED_ENTRY'
    entry_signal_ts_ms          INTEGER NOT NULL,
    entry_spend_lamports        INTEGER NOT NULL,
    entry_tokens                INTEGER NOT NULL DEFAULT 0,
    entry_sim_rtt_ms            REAL,
    entry_sim_units             INTEGER,
    entry_sim_err               TEXT,
    entry_landing_delay_ms      REAL,
    entry_landing_tokens        INTEGER,                -- fill recomputed at landing state
    entry_protocol_fee          INTEGER NOT NULL DEFAULT 0,
    entry_creator_fee           INTEGER NOT NULL DEFAULT 0,
    entry_tx_fee_lamports       INTEGER NOT NULL DEFAULT 0, -- base + priority
    entry_tip_lamports          INTEGER NOT NULL DEFAULT 0,
    entry_rent_lamports         INTEGER NOT NULL DEFAULT 0,
    tokens_remaining            INTEGER NOT NULL DEFAULT 0,
    high_water_mark_lamports    INTEGER,                -- best mark-to-market value of the remaining tokens
    exit_signal_ts_ms           INTEGER,
    exit_reason                 TEXT,
    exit_proceeds_lamports      INTEGER NOT NULL DEFAULT 0,
    exit_protocol_fee           INTEGER NOT NULL DEFAULT 0,
    exit_creator_fee            INTEGER NOT NULL DEFAULT 0,
    exit_tx_fee_lamports        INTEGER NOT NULL DEFAULT 0,
    exit_tip_lamports           INTEGER NOT NULL DEFAULT 0,
    exit_rent_refund_lamports   INTEGER NOT NULL DEFAULT 0,
    net_realized_pnl_lamports   INTEGER NOT NULL DEFAULT 0,
    net_realized_roi_pct        REAL NOT NULL DEFAULT 0.0,
    is_out_of_sample            INTEGER NOT NULL DEFAULT 0,
    closed_ts_ms                INTEGER
);
CREATE INDEX IF NOT EXISTS ix_positions_bot ON positions_ledger(bot_id, status);
CREATE INDEX IF NOT EXISTS ix_positions_mint ON positions_ledger(mint_or_symbol);

CREATE TABLE IF NOT EXISTS position_fills (          -- partial exits (scale-out ladders)
    fill_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    position_id         TEXT NOT NULL REFERENCES positions_ledger(position_id),
    ts_ms               INTEGER NOT NULL,
    side                TEXT NOT NULL,               -- 'BUY' | 'SELL'
    tokens              INTEGER NOT NULL,
    lamports            INTEGER NOT NULL,            -- net to/from the wallet for this fill
    reason              TEXT,
    sim_mode            TEXT NOT NULL,               -- 'mainnet_simulate' | 'litesvm_fork'
    reverted            INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS signals (
    signal_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms               INTEGER NOT NULL,
    mint                TEXT NOT NULL,
    strategy_type       TEXT NOT NULL,
    side                TEXT NOT NULL,
    reason              TEXT,
    bot_mask            INTEGER NOT NULL,
    score               REAL,
    features_json       TEXT
);

CREATE TABLE IF NOT EXISTS sim_events (
    sim_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms               INTEGER NOT NULL,
    kind                TEXT NOT NULL,               -- 'buy' | 'sell'
    mode                TEXT NOT NULL,               -- 'mainnet_simulate' | 'litesvm_fork'
    mint                TEXT NOT NULL,
    slot                INTEGER,
    err                 TEXT,
    error_name          TEXT,
    units_consumed      INTEGER,
    rtt_ms              REAL,
    tokens              INTEGER,
    lamports            INTEGER
);

CREATE TABLE IF NOT EXISTS trades (                  -- decoded TradeEvents for hot tokens (retention-pruned)
    signature           TEXT,
    mint                TEXT NOT NULL,
    slot                INTEGER,
    ts                  INTEGER NOT NULL,
    user_address        TEXT NOT NULL,
    is_buy              INTEGER NOT NULL,
    sol_amount          INTEGER NOT NULL,
    token_amount        INTEGER NOT NULL,
    v_sol               INTEGER NOT NULL,
    v_tok               INTEGER NOT NULL,
    real_sol            INTEGER NOT NULL,
    real_tok            INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_trades_mint_ts ON trades(mint, ts);
CREATE INDEX IF NOT EXISTS ix_trades_user ON trades(user_address, ts);

CREATE TABLE IF NOT EXISTS feature_snapshots (       -- training data for the rug model
    mint                TEXT NOT NULL,
    ts_ms               INTEGER NOT NULL,
    progress_pct        REAL,
    features_json       TEXT NOT NULL,
    label               TEXT,
    PRIMARY KEY (mint, ts_ms)
);

CREATE TABLE IF NOT EXISTS wallet_edges (            -- SOL funding graph for sybil / deployer-cluster checks
    src                 TEXT NOT NULL,
    dst                 TEXT NOT NULL,
    lamports            INTEGER NOT NULL,
    slot                INTEGER NOT NULL,
    signature           TEXT,
    PRIMARY KEY (src, dst, slot)
);
CREATE INDEX IF NOT EXISTS ix_wallet_edges_dst ON wallet_edges(dst);

CREATE TABLE IF NOT EXISTS genome_history (
    generation          INTEGER NOT NULL,
    bot_id              TEXT NOT NULL,
    params_json         TEXT NOT NULL,
    metrics_json        TEXT NOT NULL,
    ts                  INTEGER NOT NULL,
    PRIMARY KEY (generation, bot_id)
);

CREATE TABLE IF NOT EXISTS param_sets (              -- "known-good" store 
    param_set_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    source              TEXT NOT NULL,               -- 'genetic_optimizer' | 'claude_audit' | 'manual'
    params_json         TEXT NOT NULL,
    provenance          TEXT,
    status              TEXT NOT NULL,               -- 'proposed' | 'promoted' | 'retired'
    created_ts          INTEGER NOT NULL,
    promoted_ts         INTEGER,
    retired_ts          INTEGER
);

CREATE TABLE IF NOT EXISTS landing_delay_samples (   -- live sends: calibrates the paper landing delay
    ts_ms               INTEGER NOT NULL,
    send_slot           INTEGER NOT NULL,
    land_slot           INTEGER,
    delay_ms            REAL,
    landed              INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS credit_ledger (
    day                 TEXT NOT NULL,               -- UTC date
    subsystem           TEXT NOT NULL,
    credits             REAL NOT NULL DEFAULT 0,
    ws_bytes            INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, subsystem)
);

CREATE TABLE IF NOT EXISTS spend_ledger (            -- paid APIs with hard caps (xAI, PumpPortal, Groq)
    day                 TEXT NOT NULL,
    service             TEXT NOT NULL,
    usd                 REAL NOT NULL DEFAULT 0,
    sol_lamports        INTEGER NOT NULL DEFAULT 0,
    units               INTEGER NOT NULL DEFAULT 0,  -- posts fetched, messages, tokens ...
    PRIMARY KEY (day, service)
);

CREATE TABLE IF NOT EXISTS ai_calls (
    call_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms               INTEGER NOT NULL,
    tier                TEXT NOT NULL,               -- 'groq' | 'grok' | 'ollama' | 'claude'
    model               TEXT NOT NULL,
    mint                TEXT,
    latency_ms          REAL,
    tokens_in           INTEGER,
    tokens_out          INTEGER,
    cost_usd            REAL,
    ok                  INTEGER NOT NULL,
    result_json         TEXT
);
"""

SCHEMA_V2 = """
ALTER TABLE positions_ledger ADD COLUMN token_program TEXT;
ALTER TABLE positions_ledger ADD COLUMN entry_progress REAL;
ALTER TABLE positions_ledger ADD COLUMN sim_mode TEXT;
ALTER TABLE positions_ledger ADD COLUMN realized_lamports INTEGER NOT NULL DEFAULT 0;
ALTER TABLE position_fills ADD COLUMN fill_uid TEXT;
ALTER TABLE position_fills ADD COLUMN mint TEXT;
ALTER TABLE position_fills ADD COLUMN error TEXT;
ALTER TABLE position_fills ADD COLUMN dropped INTEGER NOT NULL DEFAULT 0;
CREATE UNIQUE INDEX IF NOT EXISTS ux_position_fills_uid ON position_fills(fill_uid);
ALTER TABLE sim_events ADD COLUMN sim_uid TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS ux_sim_events_uid ON sim_events(sim_uid);
CREATE TABLE IF NOT EXISTS kv_state (
    key     TEXT PRIMARY KEY,
    value   TEXT NOT NULL
);
"""

SCHEMA_V3 = """
CREATE TABLE IF NOT EXISTS alerts (
    alert_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms       INTEGER NOT NULL,
    source      TEXT NOT NULL,
    title       TEXT NOT NULL,
    detail      TEXT
);
CREATE INDEX IF NOT EXISTS ix_feature_snapshots_label ON feature_snapshots(label, ts_ms);
"""

SCHEMA_V4 = """
CREATE TABLE IF NOT EXISTS decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms       INTEGER NOT NULL,
    source      TEXT NOT NULL,              -- 'math' (coin checked against every bot) | 'engine' (signal skipped)
    kind        TEXT NOT NULL,              -- 'check' | 'signal' | 'skip'
    mint        TEXT,
    bot_id      TEXT,
    title       TEXT NOT NULL,
    body_json   TEXT
);
CREATE INDEX IF NOT EXISTS ix_decisions_ts ON decisions(ts_ms);
CREATE INDEX IF NOT EXISTS ix_decisions_mint ON decisions(mint, ts_ms);
"""

SCHEMA_V5 = """
ALTER TABLE tracked_wallets ADD COLUMN twitter TEXT;
ALTER TABLE tracked_wallets ADD COLUMN wallet_type TEXT;
ALTER TABLE tracked_wallets ADD COLUMN external_pnl_sol REAL;
ALTER TABLE tracked_wallets ADD COLUMN external_win_rate REAL;
"""

SCHEMA_V6 = """
CREATE TABLE IF NOT EXISTS rule_changes (        -- every rule change a training session made, with its evidence
    change_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms         INTEGER NOT NULL,
    bot_id        TEXT NOT NULL,
    source        TEXT NOT NULL,                 -- 'training:<kind>'
    session_id    TEXT,
    old_json      TEXT NOT NULL,
    new_json      TEXT NOT NULL,
    evidence_json TEXT
);
CREATE INDEX IF NOT EXISTS ix_rule_changes_bot ON rule_changes(bot_id, ts_ms);
CREATE INDEX IF NOT EXISTS ix_decisions_kind_ts ON decisions(kind, ts_ms);
"""

SCHEMA_V7 = """
CREATE TABLE IF NOT EXISTS social_leads (        -- first mention of a coin by each social source, and what the coin did next
    lead_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    mint         TEXT NOT NULL,
    source_key   TEXT NOT NULL,                  -- dexscreener:<kind> | tg:<chat>
    site         TEXT,
    author       TEXT,
    ts           REAL NOT NULL,
    text         TEXT,
    outcome      TEXT,                           -- graduated | pumped | dumped | flat | unknown (NULL until labelled)
    progress_at  REAL,
    best_gain    REAL,                           -- best price after the post / price at the post
    worst_drop   REAL,
    labelled_ts  REAL,
    UNIQUE (mint, source_key)
);
CREATE INDEX IF NOT EXISTS ix_social_leads_source ON social_leads(source_key, ts);
CREATE INDEX IF NOT EXISTS ix_social_leads_outcome ON social_leads(outcome, ts);
"""

SCHEMA_V8 = """
CREATE TABLE IF NOT EXISTS dex_snapshots (       -- price path of graduated coins (when to bow out after graduation)
    mint        TEXT NOT NULL,
    ts          REAL NOT NULL,
    dex         TEXT,
    price_sol   REAL,
    mcap_usd    REAL,
    liquidity_usd REAL,
    buys_5m     INTEGER,
    sells_5m    INTEGER,
    change_5m   REAL,
    pair_created_ms INTEGER,
    PRIMARY KEY (mint, ts)
);
CREATE TABLE IF NOT EXISTS council_votes (       -- every specialist's vote on a coin a sniper wanted, and what the coin did next
    vote_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    mint        TEXT NOT NULL,
    progress    REAL,
    votes_json  TEXT NOT NULL,                   -- {agent: [vote, reason]}
    decisions_json TEXT,                         -- {councilor: approve 1 / veto 0}
    outcome     TEXT,                            -- graduated | pumped | dumped | flat | unknown (NULL until labelled)
    best_gain   REAL,
    worst_drop  REAL,
    labelled_ts REAL
);
CREATE INDEX IF NOT EXISTS ix_council_votes_ts ON council_votes(ts);
CREATE INDEX IF NOT EXISTS ix_council_votes_mint ON council_votes(mint, ts);
"""

SCHEMA_V9 = """
CREATE TABLE IF NOT EXISTS arena_matches (      -- compete mode: timed matches between AI traders (trainer/arena.py)
    match_id    TEXT PRIMARY KEY,
    started_ts  REAL NOT NULL,
    ends_ts     REAL NOT NULL,
    ended_ts    REAL,
    status      TEXT NOT NULL,                   -- 'running' | 'finished' | 'stopped'
    config_json TEXT NOT NULL,
    result_json TEXT
);

CREATE TABLE IF NOT EXISTS arena_thoughts (     -- every decision of every competitor, with its full written reasoning
    thought_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id     TEXT NOT NULL,
    bot_id       TEXT NOT NULL,
    ts           REAL NOT NULL,
    model        TEXT,
    thinking     TEXT,
    actions_json TEXT,
    context_json TEXT
);
CREATE INDEX IF NOT EXISTS ix_arena_thoughts ON arena_thoughts(match_id, bot_id, ts);

CREATE TABLE IF NOT EXISTS arena_events (       -- rewards, penalties, busts, proven methods
    event_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id  TEXT NOT NULL,
    bot_id    TEXT,
    ts        REAL NOT NULL,
    kind      TEXT NOT NULL,
    points    REAL NOT NULL DEFAULT 0,
    detail    TEXT
);
CREATE INDEX IF NOT EXISTS ix_arena_events ON arena_events(match_id, ts);
"""

SCHEMA_V10 = """
CREATE TABLE IF NOT EXISTS grad_samples (       -- a graduated coin's PumpSwap pool read on-chain at fixed seconds after graduation
    mint          TEXT NOT NULL,                 -- (streams/universe.py): the price path the replay needs to value a post-graduation hold
    grad_ts       REAL,                          -- coin by coin (Dexscreener lists a new pool ~3.7 min late, after the hold is over)
    t_rel         INTEGER NOT NULL,              -- seconds after graduation
    ts            REAL,
    slot          INTEGER,
    base_reserve  INTEGER,                       -- token base units in the pool
    quote_reserve INTEGER,                       -- lamports (WSOL) in the pool
    PRIMARY KEY (mint, t_rel)
);
"""

# What the coin's big holders had when the bot bought it (filters/holder_groups.py), so the rug guard's limits can be checked
# against how those trades ended.
SCHEMA_V11 = """
ALTER TABLE positions_ledger ADD COLUMN entry_holders_json TEXT;
"""

# Big sales somebody tried out without sending them (streams/universe.py), at times seconds before the real one. Kept as long as the trades,
# so tools/holder_report.py can check how often the price really crashed afterwards.
SCHEMA_V12 = """
CREATE TABLE IF NOT EXISTS tested_sales (
    mint          TEXT NOT NULL,
    user_address  TEXT NOT NULL,
    slot          INTEGER NOT NULL,
    ts            REAL NOT NULL,
    pct           REAL NOT NULL,                 -- of the supply
    progress      REAL,                          -- % of the curve at that moment
    PRIMARY KEY (mint, user_address, slot)
);
"""

# Mass dumps the bot watched: the wallets that sold one coin in one block (streams/crowd.py packs them, a few dozen per piece). The next coin
# these wallets buy is recognised within seconds, also after a restart.
SCHEMA_V13 = """
CREATE TABLE IF NOT EXISTS mass_dumps (
    mint      TEXT NOT NULL,
    part      INTEGER NOT NULL,
    ts        REAL NOT NULL,
    slot      INTEGER,
    progress  REAL,                              -- % of the curve before the crash
    wallets   TEXT NOT NULL,
    PRIMARY KEY (mint, part)
);
CREATE INDEX IF NOT EXISTS ix_mass_dumps_ts ON mass_dumps (ts);
"""

SCHEMA_V14 = """
CREATE TABLE IF NOT EXISTS launch_rides (          -- what riding each launch would have made (streams/operators.py)
    mint      TEXT PRIMARY KEY,
    ts        REAL NOT NULL,
    sol       REAL NOT NULL,                     -- the creator's buy in the launch, to the cent: the operator's fingerprint
    pct       REAL NOT NULL                      -- result in %, fees paid
);
CREATE INDEX IF NOT EXISTS ix_launch_rides_ts ON launch_rides (ts);
"""

# What a coin looked like when it graduated. Its pool path is in grad_samples; together they answer who gets emptied (tools/after_report.py).
SCHEMA_V15 = """
CREATE TABLE IF NOT EXISTS grad_facts (
    mint      TEXT PRIMARY KEY,
    ts        REAL NOT NULL,
    facts     TEXT NOT NULL                      -- JSON: wallets, holders, average purchase, what the crash radar thought
);
CREATE INDEX IF NOT EXISTS ix_grad_facts_ts ON grad_facts (ts);
CREATE INDEX IF NOT EXISTS ix_grad_samples_ts ON grad_samples (ts);
"""

MIGRATIONS: dict[int, str] = {1: SCHEMA_V1, 2: SCHEMA_V2, 3: SCHEMA_V3, 4: SCHEMA_V4, 5: SCHEMA_V5, 6: SCHEMA_V6, 7: SCHEMA_V7, 8: SCHEMA_V8, 9: SCHEMA_V9,
                              10: SCHEMA_V10, 11: SCHEMA_V11, 12: SCHEMA_V12, 13: SCHEMA_V13, 14: SCHEMA_V14, 15: SCHEMA_V15}
LATEST_VERSION = max(MIGRATIONS)


def _apply(conn: sqlite3.Connection) -> int:
    for pragma in PRAGMAS:
        conn.execute(pragma)
    current = int(conn.execute("PRAGMA user_version").fetchone()[0])
    for version in sorted(v for v in MIGRATIONS if v > current):
        conn.executescript(MIGRATIONS[version])
        conn.execute(f"PRAGMA user_version={version}")
        current = version
    conn.commit()
    return current


def init_db(path: Path) -> int:
    """Create/migrate the database synchronously. Returns the schema version."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)  # `with sqlite3.connect()` only commits - it never closes the handle
    try:
        return _apply(conn)
    finally:
        conn.close()


async def open_writer(path: Path) -> aiosqlite.Connection:
    """The single read-write connection (tournament process)."""
    init_db(path)
    conn = await aiosqlite.connect(path)
    for pragma in PRAGMAS:
        await conn.execute(pragma)
    conn.row_factory = aiosqlite.Row
    return conn


def open_reader(path: Path) -> sqlite3.Connection:
    """Read-only connection for the dashboard and other processes (never blocks the writer under WAL)."""
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    return conn
