"""Genome parameter spaces for the four strategies.

Every tunable threshold is a :class:`ParamSpec` with bounds; the genetic optimizer mutates within
the bounds and crossover mixes values between genomes of the *same* strategy. Defaults are the
source blueprint's numbers (heuristics to start from - the tournament decides what survives).
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

ParamKind = Literal["float", "int", "bool"]
STRATEGIES: tuple[str, ...] = ("final_stretch", "wallet_convergence", "second_leg", "cex_momentum", "social_scout", "launch_ride", "pilot")


@dataclass(frozen=True, slots=True)
class ParamSpec:
    name: str
    default: float | int | bool
    low: float = 0.0
    high: float = 1.0
    kind: ParamKind = "float"
    sigma: float = 0.15  # mutation std as a fraction of (high - low)

    def clamp(self, value: Any) -> float | int | bool:
        if self.kind == "bool":
            return bool(value)
        number = min(self.high, max(self.low, float(value)))
        return int(round(number)) if self.kind == "int" else round(number, 6)

    def sample_near(self, center: Any, rng: random.Random, scale: float = 1.0) -> float | int | bool:
        if self.kind == "bool":
            return (not bool(center)) if rng.random() < 0.15 * scale else bool(center)
        return self.clamp(float(center) + rng.gauss(0.0, self.sigma * scale * (self.high - self.low)))


def _p(name: str, default: float | int | bool, low: float = 0.0, high: float = 1.0, kind: ParamKind = "float", sigma: float = 0.15) -> ParamSpec:
    return ParamSpec(name, default, low, high, kind, sigma)


def _wide(name: str, default: float | int, usual: tuple[float, float], *, low: float | None = None, high: float | None = None, kind: ParamKind = "float") -> ParamSpec:
    """A limit that a package or the rule search may also switch off (``low`` / ``high`` beyond the usual range). Evolution still moves it in
    steps of the usual size."""
    bottom, top = usual[0] if low is None else low, usual[1] if high is None else high
    return ParamSpec(name, default, bottom, top, kind, 0.15 * (usual[1] - usual[0]) / (top - bottom))


_COMMON_GATE: tuple[ParamSpec, ...] = (
    # On 2026-12-23 these let through 2 of the 41 coins that got past 60%, and blocked half of the ones that graduated: most of those had a
    # creator or a launch bundle above the old maximum. So the maximum is "not checked" now, and training decides (trainer/replay.py).
    _wide("max_top10_pct", 40.0, (15.0, 70.0), high=100.0),
    _wide("max_dev_pct", 10.0, (2.0, 25.0), high=100.0),
    _wide("max_bundler_pct", 20.0, (3.0, 45.0), high=100.0),
    _wide("min_signer_ratio", 0.45, (0.2, 0.85), low=0.0),
    _wide("max_trade_gini", 0.82, (0.55, 0.97), high=1.0),
    _wide("min_inter_arrival_cv", 0.25, (0.05, 0.7), low=0.0),
    _wide("max_creator_launches_72h", 3, (1, 10), high=1000, kind="int"),
    _p("allow_metadata_reuse", False, kind="bool"),
    _wide("max_p_rug", 0.25, (0.05, 0.6), high=1.0),
    _p("min_ai_score", 0.0, 0.0, 9.0),
    _p("min_p_win", 0.40, 0.0, 0.8),  # learned win odds; only applies once the entry model is trusted
    # a real crowd takes profits: at least this share of a coin's wallets must have sold at least once (streams/crowd.py; 0 = not checked)
    # (off since 2026-12-25: on newer coins it skipped the better ones. The rule search may still switch it on for a bot if it pays on unseen coins)
    _p("min_sellers_pct", 0.0, 0.0, 60.0, sigma=0.0),
    # at most this share of them may be known from earlier mass dumps (100 = not checked)
    _p("max_crew_pct", 10.0, 0.0, 100.0, sigma=0.0),
    _p("allow_mayhem", False, kind="bool"),
    _p("councilor", 0, 0, 3, "int", sigma=0.0),  # 0 none (control), 1 majority, 2 track record, 3 cautious (strategies/council.py)
)

_SIZING_EXITS: tuple[ParamSpec, ...] = (
    _p("position_size_pct", 10.0, 3.0, 25.0),
    _p("slippage_bps", 300, 100, 1200, "int"),
    # wide enough for "hold for graduation": on the bots' real entries a -60% catastrophe stop with no panic sells made +2.3 SOL on
    # the calibrated replay vs +0.04 for their rules (tools/research/exp_exit_policies.py, 2026-11-19)
    _p("stop_loss_pct", 18.0, 6.0, 70.0),
    _p("trailing_stop_pct", 20.0, 5.0, 100.0),
    _p("max_hold_s", 900, 120, 7200, "int"),
    _p("reflex_sell_pct_supply", 2.0, 0.5, 25.0),  # 25% of the supply in one sell = practically never
    _p("take_profit_pct", 0.0, 0.0, 300.0, sigma=0.0),  # sell everything at this profit (0 = off); set by the rule search and trials
    _p("exit_on_dev_sell", True, kind="bool"),
    _p("loss_streak_pause", 3, 2, 8, "int"),  # losses in a row before the bot cools off
    _p("cooloff_min", 30, 5, 240, "int"),
    _p("dd_size_cut_pct", 15.0, 5.0, 50.0),  # below this drawdown from its start, the bot halves its size
)

PARAM_SPACES: dict[str, tuple[ParamSpec, ...]] = {
    "final_stretch": (
        # 65% floor (2026-11-20): live, entries at 60-63% of the curve lost -1.89 SOL over 97 trades (26% won) and 63-65% -0.20 over 33,
        # on both days they ran and for every bot that used them, while 65-68% made +0.75. The replay rates them +12% a trade (it picks
        # different coins there than live does), so neither training nor evolution may go below 65 until that is explained.
        # 73% floor (2026-11-29, out of sample 11-21..11-28): 67-73% entries lost -4.66 SOL over 378 trades across every bot (dumps);
        # entries at 73%+ on coins under 5 min old made +2.79 SOL over 178
        _p("entry_progress_min", 78.0, 73.0, 92.0),
        _p("entry_progress_max", 89.0, 75.0, 97.0),
        _wide("min_net_inflow_30s_sol", 4.0, (-2.0, 20.0), low=-200.0),
        _wide("min_buy_sell_ratio_30s", 2.0, (0.5, 5.0), low=0.0),
        _wide("min_unique_buyers_60s", 18, (2, 50), low=0, kind="int"),
        _wide("min_unique_buyer_ratio_60s", 0.70, (0.2, 0.95), low=0.0),
        _wide("min_velocity_pct_s", 0.0, (-0.1, 0.5), low=-100.0),
        _p("min_observed_s", 30, 0, 1800, "int"),  # up to 30 min: slow, steady coins did better (memory/Notes/Trenching research)
        # upper bounds learned from losses: late, crowded, spiking entries lose (defaults are wide open)
        _wide("max_net_inflow_30s_sol", 40.0, (1.0, 40.0), high=200.0),
        _wide("max_unique_buyers_60s", 250, (8, 250), high=5000, kind="int"),
        _p("max_observed_s", 7200, 60, 7200, "int"),
        _wide("max_velocity_pct_s", 3.0, (0.05, 3.0), high=100.0),
        _p("max_dev_sold_pct", 1.0, 0.0, 100.0, sigma=0.0),  # skip a coin whose creator has sold more than this share of the supply (100 = not checked)
        _p("max_p_dump", 1.0, 0.02, 1.0),  # learned dump risk (trainer/dump_model.py); 1.0 = not used
        _p("fresh_creator_ok", True, kind="bool"),  # False: skip coins from creators with no earlier launch on record
        # set by trials and the replay rule search only (sigma 0: nightly evolution never mutates them)
        _p("override_min_signs", 0, 0, 7, "int", sigma=0.0),  # strong signs needed to bend one soft rule (0 = never; strategies/overrides.py)
        _p("override_size_factor", 0.7, 0.3, 1.0, sigma=0.0),  # an override buys this share of the usual size
        _p("tp_initials_at_pct", 0.0, 0.0, 300.0, sigma=0.0),  # at this profit sell just enough to get the stake back (0 = off)
        # 30 s (2026-11-29): on-chain pool prices of 2,825 graduations: +30 s beat +120 s in 58% of coins, geometric mean x1.49; the
        # graduation pump peaks early and fades within two minutes
        # At most 4 minutes: 48 of 136 graduates were emptied, 42 of them after minute 4 (paper/results.md)
        _p("post_grad_hold_s", 30, 0, 240, "int", sigma=0.0),  # ride the buying after graduation this long, then sell (0 = at once)
        # -5% at the loosest for every bot (2026-11-29): cold-market entries lost -4.44 SOL over 259 trades out of sample, 205 of them
        # by bots whose brake evolution had loosened. The Settings switch still turns the brake off for everyone (apply_to_params)
        _p("min_market_roi", -5.0, -5.0, 20.0, sigma=0.0),
        # coins at most this old (s since launch) at entry: under 5 min +15.7 mSOL a trade at 73%+, 5-60 min -8.6 (out of sample)
        _p("max_age_s", 300, 60, 7200, "int", sigma=0.0),  # sit out while the last 2 h of coins averaged below this % (-100 = off; trainer/regime.py)
        # quiet hours (2026-11-20): no new trades for quiet_hours from quiet_utc_from (UTC). 07-11 UTC was the weakest window for every rule
        # set tested, on 4 of 4 days for Bot_02 (-8.5% a trade vs +16.6% at other hours); training switches it on per bot only if it pays
        _p("quiet_utc_from", 7, 0, 23, "int", sigma=0.0),
        _p("quiet_hours", 0, 0, 12, "int", sigma=0.0),  # 0 = off
        _p("partial_exit_progress", 97.5, 90.0, 99.8),
        _p("partial_exit_fraction", 0.6, 0.2, 1.0),
        _p("stop_progress_drop", 10.0, 2.0, 60.0),
        _p("stagnation_s", 90, 30, 3600, "int"),
        _p("stagnation_min_gain", 3.0, 0.0, 12.0),
        _p("hold_through_migration", False, kind="bool"),
        *_COMMON_GATE,
        *_SIZING_EXITS,
    ),
    "wallet_convergence": (
        _p("min_wallets", 3, 2, 6, "int"),
        _p("window_s", 90, 20, 600, "int"),
        _p("min_wallet_win_rate", 0.54, 0.4, 0.8),
        _p("min_wallet_median_hold_s", 120, 30, 1800, "int"),
        _p("min_mcap_sol", 140.0, 30.0, 400.0),
        _p("max_mcap_sol", 4200.0, 800.0, 15000.0),
        _p("max_price_impact_pct", 2.5, 0.5, 6.0),
        _p("mirror_exit_wallets", 2, 1, 4, "int"),
        _p("tp1_pct", 50.0, 15.0, 200.0),
        _p("tp1_fraction", 0.5, 0.2, 0.9),
        _p("tp2_pct", 120.0, 50.0, 500.0),
        _p("tp2_fraction", 0.25, 0.1, 0.8),
        _p("wc_min_inflow_30s_sol", 0.5, -2.0, 10.0),  # smart money alone is not enough: the chart must agree
        _p("wc_min_hype", 4.0, 0.0, 9.0),  # ...and so must the crowd (hype score 0-10)
        *_COMMON_GATE,
        *_SIZING_EXITS,
    ),
    "second_leg": (
        _p("grad_age_min_s", 600, 120, 3600, "int"),
        _p("grad_age_max_s", 7200, 1800, 21600, "int"),
        _p("min_peak_mcap_sol", 1700.0, 600.0, 6000.0),
        _p("pullback_min_pct", 48.0, 25.0, 65.0),
        _p("pullback_max_pct", 68.0, 50.0, 85.0),
        _p("min_buy_sell_ratio_5m", 1.6, 1.0, 3.5),
        _p("require_higher_lows", True, kind="bool"),
        _p("tp_retest_fraction", 0.5, 0.2, 1.0),
        _p("stop_below_low_pct", 20.0, 5.0, 40.0),
        *_COMMON_GATE,
        *_SIZING_EXITS,
    ),
    "social_scout": (
        _p("min_mentions", 2, 1, 10, "int"),  # posts naming the coin on Telegram / DEX Screener in the last 30 minutes
        _p("min_voices", 1, 1, 6, "int"),  # distinct authors among them
        _p("max_mention_age_s", 600, 60, 1800, "int"),
        _p("min_hype", 3.0, 0.0, 9.0),
        _p("min_source_score", 0.0, 0.0, 0.8),  # best track record among the sources posting it (0 = not used)
        _p("entry_progress_min", 55.0, 30.0, 90.0),
        _p("entry_progress_max", 92.0, 60.0, 97.0),
        _p("min_net_inflow_30s_sol", 0.5, -2.0, 15.0),
        _p("min_buy_sell_ratio_30s", 1.2, 0.5, 5.0),
        _p("min_unique_buyers_60s", 6, 2, 50, "int"),
        _p("partial_exit_progress", 97.0, 90.0, 99.8),
        _p("partial_exit_fraction", 0.5, 0.2, 1.0),
        _p("stop_progress_drop", 10.0, 2.0, 30.0),
        _p("stagnation_s", 300, 30, 1200, "int"),
        _p("stagnation_min_gain", 2.0, 0.0, 12.0),
        _p("hold_through_migration", False, kind="bool"),
        _p("max_p_dump", 1.0, 0.02, 1.0),
        *_COMMON_GATE,
        *_SIZING_EXITS,
    ),
    # Found on every normal launch of 2026-12-23 (strategies/launch_ride.py). The average ride keeps rising for 30-45 s; a stop under -30% only
    # throws winners away, so by default there is none.
    "launch_ride": (
        _p("min_creator_buy_sol", 17.0, 5.0, 60.0),  # the creator's own buy in the launch transaction
        _p("min_operator_rides", 0, 0, 10, "int", sigma=0.0),  # the same amount must have been seen in this many earlier launches (0 = not checked)...
        _p("min_operator_mean_pct", 20.0, 0.0, 200.0),  # ...and riding the last ten of them must have made this much on average
        _p("max_launch_age_s", 4.0, 1.0, 10.0, sigma=0.0),  # too late is too late
        _p("hold_s", 30, 15, 60, "int"),
        _p("stop_loss_pct", 95.0, 30.0, 95.0),
        _p("position_size_pct", 10.0, 3.0, 25.0),
        _p("slippage_bps", 1500, 300, 3000, "int"),  # the price runs while the order is on its way
        _p("exit_on_dev_sell", False, kind="bool", sigma=0.0),  # the crash is one block: reacting to it changes nothing
        _p("reflex_sell_pct_supply", 25.0, 2.0, 25.0, sigma=0.0),
        _p("dd_size_cut_pct", 15.0, 5.0, 50.0),
    ),
    # The AI decides (strategies/pilot.py). Evolution must not touch what it learned with: how long it holds, and that there is no tight stop
    "pilot": (
        _p("extra_edge", 0.0, 0.0, 12.0, sigma=0.05),  # how much pickier than the pilot itself this bot is
        _p("hold_s", 30, 15, 60, "int", sigma=0.0),
        _p("stop_loss_pct", 95.0, 30.0, 95.0, sigma=0.0),
        _p("position_size_pct", 10.0, 3.0, 25.0),
        _p("slippage_bps", 1500, 300, 3000, "int"),
        _p("exit_on_dev_sell", False, kind="bool", sigma=0.0),
        _p("reflex_sell_pct_supply", 25.0, 2.0, 25.0, sigma=0.0),
        _p("dd_size_cut_pct", 15.0, 5.0, 50.0),
    ),
    "cex_momentum": (
        _p("volume_mult", 3.0, 1.5, 6.0),
        _p("bb_period", 20, 10, 60, "int"),
        _p("bb_std", 2.0, 1.2, 3.5),
        _p("atr_period", 14, 7, 40, "int"),
        _p("atr_mult", 2.5, 1.0, 5.0),
        _p("position_size_pct", 20.0, 5.0, 40.0),
        _p("max_hold_s", 14400, 900, 86400, "int"),
        _p("stop_loss_pct", 4.0, 1.0, 12.0),
    ),
}

# Initial population mix (20 genomes): weighted toward the strategy that is fully executable first.
INITIAL_MIX: tuple[tuple[str, int], ...] = (
    ("final_stretch", 8),
    ("wallet_convergence", 6),
    ("second_leg", 4),
    ("cex_momentum", 2),
)


def specs(strategy: str) -> dict[str, ParamSpec]:
    return {spec.name: spec for spec in PARAM_SPACES[strategy]}


def default_params(strategy: str) -> dict[str, Any]:
    return {spec.name: spec.default for spec in PARAM_SPACES[strategy]}


def clamp_params(strategy: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Fill missing keys with defaults, clamp to bounds, and keep min <= max pairs ordered."""
    out = {name: spec.clamp(params.get(name, spec.default)) for name, spec in specs(strategy).items()}
    for low_key, high_key in (("entry_progress_min", "entry_progress_max"), ("pullback_min_pct", "pullback_max_pct"),
                              ("grad_age_min_s", "grad_age_max_s"), ("min_mcap_sol", "max_mcap_sol"), ("tp1_pct", "tp2_pct")):
        if low_key in out and high_key in out and out[low_key] > out[high_key]:
            out[low_key], out[high_key] = out[high_key], out[low_key]
    return out


def perturbed_params(strategy: str, rng: random.Random, *, scale: float = 1.0) -> dict[str, Any]:
    base = default_params(strategy)
    space = specs(strategy)
    return clamp_params(strategy, {name: space[name].sample_near(value, rng, scale) for name, value in base.items()})


def initial_population(seed: int = 7) -> list[dict[str, Any]]:
    """20 genomes: Bot_01..Bot_20. The first genome of each strategy keeps the blueprint defaults."""
    rng = random.Random(seed)
    genomes: list[dict[str, Any]] = []
    index = 1
    for strategy, count in INITIAL_MIX:
        for k in range(count):
            params = default_params(strategy) if k == 0 else perturbed_params(strategy, rng, scale=1.6)
            genomes.append({"bot_id": f"Bot_{index:02d}", "strategy": strategy, "generation": 1, "params": params})
            index += 1
    return genomes
