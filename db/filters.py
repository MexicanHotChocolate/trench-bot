"""SQL filters shared by the engine, the trainer and the app.

Compete-match trades are the AI's decisions, not the bot's rules: they must not drain the training wallet, count in a bot's record
(evolution, the live gate, the leaderboard) or in the Overview's training result. A trade belongs to a match when its bot was a
competitor and it was entered while that match ran (until two minutes after its end, for the bell's sales).
"""

from __future__ import annotations


def not_arena(alias: str = "positions_ledger") -> str:
    """A WHERE condition (no leading AND) that keeps only trades made outside compete matches."""
    return (f"NOT EXISTS (SELECT 1 FROM arena_matches am WHERE {alias}.entry_signal_ts_ms BETWEEN CAST(am.started_ts * 1000 AS INTEGER) "
            f"AND CAST((COALESCE(am.ended_ts, am.ends_ts) + 120) * 1000 AS INTEGER) AND instr(am.config_json, '\"' || {alias}.bot_id || '\"') > 0)")


def only_arena(alias: str = "positions_ledger") -> str:
    """The opposite: only compete-match trades."""
    return f"NOT ({not_arena(alias)})"
