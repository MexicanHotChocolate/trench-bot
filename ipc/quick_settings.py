"""Quick settings: switches you change from the app (Settings view) while the bot runs, no restart needed.

One JSON file (data/quick_settings.json). The engine, the math workers and the trainer re-read it within a few
seconds of a change. Every value is checked against its range, so a bad edit can never break the bot: anything
missing or out of range falls back to a safe value. Paper trading only; nothing here touches keys.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from config import DATA_DIR

QUICK_SETTINGS = DATA_DIR / "quick_settings.json"

# key: (kind, default, low, high, label, what it does)
SPECS: dict[str, tuple[str, Any, float | None, float | None, str, str]] = {
    "cooloff_enabled": ("bool", True, None, None, "Cool off after a losing streak",
                        "After a run of losses a bot stops opening new trades for a while, so one bad stretch cannot drain its share."),
    "cooloff_after_losses": ("int", 3, 1, 20, "Losses in a row before cooling off", "How many losing trades in a row trigger the pause."),
    "cooloff_minutes": ("int", 30, 1, 1440, "Cool-off length (minutes)", "How long the pause lasts. Open trades are still managed."),
    "daily_loss_limit_enabled": ("bool", True, None, None, "Daily loss limit per bot",
                                 "A bot that has lost this much today stops opening trades until the next UTC day."),
    "daily_loss_limit_sol": ("float", 0.15, 0.01, 10.0, "Daily loss limit (SOL)", "The most one bot may lose in one UTC day."),
    "max_open_per_bot": ("int", 3, 1, 20, "Open trades per bot", "The most trades one bot may hold at the same time."),
    "max_bots_per_coin": ("int", 2, 1, 20, "Bots per coin", "The most bots that may hold the same coin, so one dump cannot hit the whole team."),
    "one_bot_per_signal": ("bool", True, None, None, "Twins don't double up",
                           "When several bots of the same strategy want the same coin at the same moment, only one (picked at random) takes it."),
    "max_holder_pct": ("int", 15, 5, 100, "Rug guard: biggest holder limit (% of supply)",
                       "Before buying, and every 90 s while holding a coin on the curve, the bot reads the coin's holders on-chain. If one wallet "
                       "holds this share of the supply or more (rug setups: 40-60%; normal coins stay under ~4%), it does not buy, or sells at once. "
                       "100 = off."),
    "max_group_drop_pct": ("int", 100, 20, 100, "Rug guard: group dump limit (% price fall)",
                           "The same holder read, for groups: how far would the price fall if every wallet with 1% of the supply or more sold at "
                           "once? At this limit or above the bot does not buy. While either limit is on, the reading is saved with every trade. 100 = off."),
    "fake_crowd_guard": ("bool", False, None, None, "Rug guard: skip fake crowds",
                         "Real people take profits on the way up. When almost none of a coin's wallets has ever sold, they could all belong to one person. On: "
                         "no bot buys unless a quarter of its wallets have sold at least once. Off by default, because on the coins recorded after this rule was "
                         "found it skipped the better ones: then only bots whose own training found that it pays use it. python -m tools.crowd_report checks "
                         "it on your coins."),
    "radar_learns": ("bool", True, None, None, "Crash radar: keep learning",
                     "The bot keeps the trades of every coin it watched (no wallet addresses) and trains the crash radar on them when 40 new crashes have come "
                     "together, a few minutes on two processor cores with low priority. A new model is only used if it beats the old one on the newest coins."),
    "crash_crew_guard": ("bool", True, None, None, "Rug guard: skip known crash crews",
                         "Many coins are run by one person with a hundred or more wallets who sells them all in the same second. They use the same wallets "
                         "again and again. The bot remembers every wallet it saw in such a crash and does not buy a coin when more than 10% of its "
                         "wallets are known (training may change that per bot)."),
    "skip_worst_devs": ("bool", True, None, None, "Skip worst devs",
                        "Do not buy coins from creators on the worst-devs list (their earlier coins kept dumping or rugging; rebuilt every hour)."),
    "act_on_tested_sales": ("bool", False, None, None, "Rug guard: react to tested sales",
                            "Some wallet apps and bots try a sale out before they send it, and the free public server shows that. On: when a wallet "
                            "tries one that would make a bot panic-sell, the bot sells at once and does not buy that coin for a minute. Off: they are "
                            "only recorded, and tools/holder_report.py works out if reacting would have paid."),
    "whole_market": ("bool", True, None, None, "Listen to all of pump.fun",
                     "The bot hears every trade of every coin, which takes 0.5 to 1 GB of internet an hour. That is how it knows who is behind a coin. When your "
                     "connection cannot keep up it stops buying and rests this feed for a while on its own. Off: it only listens to launches and to the "
                     "coins it holds or watches closely, and skips most coins because it cannot judge them."),
    "stay_awake": ("bool", True, None, None, "Keep the PC awake",
                   "While the bot runs, Windows does not go to sleep on its own (the screen may still turn off, and closing a laptop's lid still puts it to "
                   "sleep). Only when it is plugged in. No setting of your PC is changed: when the bot stops, everything is as before."),
    "prove_first": ("bool", True, None, None, "Prove it first",
                    "A bot bets a fifth of the normal size until its trades with its current rules show a profit that luck can't explain (without an "
                    "edge at most 1 bot in 100 ever gets there). On the 1,847 published trades no bot ever got that far: betting this way they would have lost 1.27 SOL instead of 6.33."),
    "stars_first": ("bool", True, None, None, "Stars go first",
                    "A bot with a star record (making money since its last rule change) gets first pick when bots of its strategy want the same "
                    "coin, and a losing streak, the daily loss limit or a wallet-wide retrain does not pause it. Paper only: a live bot keeps every limit."),
    "bench_enabled": ("bool", True, None, None, "Bench losing bots",
                      "A bot that used up its share sits out (instead of getting fresh money) while its rules lose on the newest coins."),
    "market_brake_enabled": ("bool", True, None, None, "Cold-market brake",
                             "Bots set to it sit out while the coins of the last 2 hours have been losing (training sets the level per bot)."),
    "quiet_hours_enabled": ("bool", True, None, None, "Quiet hours",
                            "Bots set to it open no new trades in their quiet hours (training sets them per bot; 07-11 UTC, midnight to 4 am Mountain, was the weakest window for every rule set tested)."),
    "post_grad_hold_enabled": ("bool", True, None, None, "Ride the buying after graduation",
                               "Bots set to it hold a graduated coin a few minutes before selling, to catch the BOOST buying."),
    "overrides_enabled": ("bool", True, None, None, "Overrides",
                          "Bots set to it may bend one near-miss rule when a coin shows strong signs (smart wallets, a good caller, a proven creator, clean holders)."),
}

REAL_CROWD_PCT = 25.0  # share of a coin's wallets that must have sold at least once while "skip fake crowds" is on

_cache: dict[str, Any] = {"checked": 0.0, "mtime": None, "values": None}


def defaults() -> dict[str, Any]:
    return {k: spec[1] for k, spec in SPECS.items()}


def _clean(key: str, value: Any) -> Any:
    kind, default, low, high = SPECS[key][:4]
    try:
        if kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        number = float(value)
        if number != number:  # NaN
            return default
        if low is not None:
            number = max(float(low), number)
        if high is not None:
            number = min(float(high), number)
        return int(round(number)) if kind == "int" else round(number, 4)
    except (TypeError, ValueError):
        return default


def validate(values: Mapping[str, Any] | None) -> dict[str, Any]:
    """Defaults for anything missing or unknown; every value checked against its range."""
    out = defaults()
    for key, value in (values or {}).items():
        if key in SPECS:
            out[key] = _clean(key, value)
    return out


def load(path: Path = QUICK_SETTINGS, max_age_s: float = 2.0) -> dict[str, Any]:
    """The current settings (re-read at most every ``max_age_s`` seconds, and only when the file changed)."""
    now = time.monotonic()
    if _cache["values"] is not None and now - _cache["checked"] < max_age_s and _cache.get("path") == str(path):
        return _cache["values"]
    _cache["checked"], _cache["path"] = now, str(path)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = None
    if _cache["values"] is None or mtime != _cache["mtime"]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8")) if mtime is not None else {}
        except (OSError, ValueError):
            raw = {}
        _cache["values"], _cache["mtime"] = validate(raw if isinstance(raw, dict) else {}), mtime
    return _cache["values"]


def save(values: Mapping[str, Any], path: Path = QUICK_SETTINGS) -> dict[str, Any]:
    clean = validate({**load(path, max_age_s=0.0), **dict(values)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(clean, indent=1), encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    _cache["values"], _cache["checked"] = None, 0.0
    return load(path, max_age_s=0.0)


def describe(path: Path = QUICK_SETTINGS) -> list[dict[str, Any]]:
    """For the app: every setting with its label, explanation, kind, range, default and current value."""
    current = load(path, max_age_s=0.0)
    return [{"key": k, "kind": s[0], "default": s[1], "min": s[2], "max": s[3], "label": s[4], "help": s[5], "value": current[k]}
            for k, s in SPECS.items()]


def apply_to_params(params: Mapping[str, Any], settings: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
    """A bot's rules with the switched-off features neutralised (the math workers use this for entries and explanations alike)."""
    qs = settings or load()
    changes: dict[str, Any] = {}
    if not qs["market_brake_enabled"] and float(params.get("min_market_roi", -100.0)) > -100.0:
        changes["min_market_roi"] = -100.0
    if not qs["overrides_enabled"] and int(params.get("override_min_signs", 0) or 0) > 0:
        changes["override_min_signs"] = 0
    if not qs["quiet_hours_enabled"] and int(params.get("quiet_hours", 0) or 0) > 0:
        changes["quiet_hours"] = 0
    if qs["fake_crowd_guard"] and float(params.get("min_sellers_pct", REAL_CROWD_PCT) or 0.0) < REAL_CROWD_PCT:
        changes["min_sellers_pct"] = REAL_CROWD_PCT
    if not qs["crash_crew_guard"] and float(params.get("max_crew_pct", 100.0)) < 100.0:
        changes["max_crew_pct"] = 100.0
    if qs["skip_worst_devs"] and not params.get("skip_worst_devs"):
        changes["skip_worst_devs"] = True
    return {**params, **changes} if changes else params
