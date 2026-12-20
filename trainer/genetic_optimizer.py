"""Performance metrics, statistically honest selection, and the Darwinian genome optimizer.

Selection honesty:
* fitness is a *lower-confidence* total PnL (``sum - sqrt(n) * std``) so a lucky handful of trades
  cannot outrank a long, steady record;
* a genome is only culled or crowned once it has ``min_trades`` closed trades;
* the gate only counts trades taken AFTER the genome was first selected as an elite
  (walk-forward / out-of-sample), and requires a bootstrap 95% lower bound on profit factor > 1.
  Picking the best of 20 evolving genomes on in-sample results is pure selection bias otherwise.

Evolution (nightly): keep the top elites unchanged, terminate the worst mature genomes, and refill
their slots with children: uniform crossover between elites of the *same* strategy plus Gaussian
mutation of a few parameters within their bounds.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from strategies.params import clamp_params, specs


@dataclass(frozen=True, slots=True)
class TradeRecord:
    net_lamports: int
    cost_lamports: int
    closed_ts_ms: int
    reverted: bool


@dataclass(frozen=True, slots=True)
class Metrics:
    trades: int
    wins: int
    reverted: int
    gross_profit: int
    gross_loss: int
    net: int
    profit_factor: float
    max_drawdown_pct: float
    sharpe: float
    expectancy_lamports: float
    expectancy_roi_pct: float
    revert_rate: float
    fitness: float


def profit_factor(pnls: Sequence[int]) -> float:
    gains = sum(p for p in pnls if p > 0)
    losses = -sum(p for p in pnls if p < 0)
    if losses == 0:
        return 99.0 if gains > 0 else 0.0
    return min(99.0, gains / losses)


def max_drawdown_pct(pnls: Sequence[int], start_equity: int) -> float:
    equity = peak = float(start_equity)
    worst = 0.0
    for pnl in pnls:
        equity += pnl
        peak = max(peak, equity)
        if peak > 0:
            worst = max(worst, (peak - equity) / peak)
    return 100.0 * worst


def compute_metrics(records: Sequence[TradeRecord], start_equity: int) -> Metrics:
    ordered = sorted(records, key=lambda r: r.closed_ts_ms)
    pnls = [r.net_lamports for r in ordered]
    n = len(pnls)
    rois = [r.net_lamports / r.cost_lamports for r in ordered if r.cost_lamports > 0]
    mean = sum(pnls) / n if n else 0.0
    std = math.sqrt(sum((p - mean) ** 2 for p in pnls) / (n - 1)) if n > 1 else 0.0
    roi_mean = sum(rois) / len(rois) if rois else 0.0
    roi_std = math.sqrt(sum((x - roi_mean) ** 2 for x in rois) / (len(rois) - 1)) if len(rois) > 1 else 0.0
    reverted = sum(r.reverted for r in ordered)
    return Metrics(
        trades=n,
        wins=sum(p > 0 for p in pnls),
        reverted=reverted,
        gross_profit=sum(p for p in pnls if p > 0),
        gross_loss=-sum(p for p in pnls if p < 0),
        net=sum(pnls),
        profit_factor=profit_factor(pnls),
        max_drawdown_pct=max_drawdown_pct(pnls, start_equity),
        sharpe=(roi_mean / roi_std * math.sqrt(len(rois))) if roi_std > 0 else 0.0,
        expectancy_lamports=mean,
        expectancy_roi_pct=100.0 * roi_mean,
        revert_rate=reverted / n if n else 0.0,
        fitness=(sum(pnls) - math.sqrt(n) * std) if n else 0.0,
    )


def bootstrap_pf_lower(pnls: Sequence[int], *, iterations: int = 2_000, quantile: float = 0.05, seed: int = 11) -> float:
    if len(pnls) < 10:
        return 0.0
    rng = random.Random(seed)
    values = list(pnls)
    samples = sorted(profit_factor([rng.choice(values) for _ in values]) for _ in range(iterations))
    return samples[int(quantile * iterations)]


@dataclass(frozen=True, slots=True)
class GateConfig:
    min_oos_hours: float = 50.0  # your rule: at least 50 hours of paper trading before any live consideration
    min_oos_trades: int = 150
    min_profit_factor: float = 1.45
    min_pf_lower_bound: float = 1.0
    max_revert_rate: float = 0.18
    max_drawdown_pct: float = 18.0
    min_expectancy_roi_pct: float = 7.0


@dataclass(frozen=True, slots=True)
class GateVerdict:
    eligible: bool
    reasons: tuple[str, ...]
    oos: Metrics
    pf_lower_95: float


def evaluate_live_gate(oos_records: Sequence[TradeRecord], start_equity: int, cfg: GateConfig, *, oos_hours: float) -> GateVerdict:
    """``oos_hours``: paper-trading time since the genome's out-of-sample window started."""
    metrics = compute_metrics(oos_records, start_equity)
    pf_lb = bootstrap_pf_lower([r.net_lamports for r in oos_records])
    reasons: list[str] = []
    if oos_hours < cfg.min_oos_hours:
        reasons.append(f"oos_hours {oos_hours:.0f}<{cfg.min_oos_hours:.0f}")
    if metrics.trades < cfg.min_oos_trades:
        reasons.append(f"oos_trades {metrics.trades}<{cfg.min_oos_trades}")
    if metrics.profit_factor < cfg.min_profit_factor:
        reasons.append(f"pf {metrics.profit_factor:.2f}<{cfg.min_profit_factor}")
    if pf_lb <= cfg.min_pf_lower_bound:
        reasons.append(f"pf_lb95 {pf_lb:.2f}<={cfg.min_pf_lower_bound}")
    if metrics.revert_rate > cfg.max_revert_rate:
        reasons.append(f"reverts {metrics.revert_rate:.0%}>{cfg.max_revert_rate:.0%}")
    if metrics.max_drawdown_pct > cfg.max_drawdown_pct:
        reasons.append(f"dd {metrics.max_drawdown_pct:.1f}%>{cfg.max_drawdown_pct}%")
    if metrics.expectancy_roi_pct < cfg.min_expectancy_roi_pct:
        reasons.append(f"exp {metrics.expectancy_roi_pct:.1f}%<{cfg.min_expectancy_roi_pct}%")
    return GateVerdict(eligible=not reasons, reasons=tuple(reasons), oos=metrics, pf_lower_95=pf_lb)


@dataclass(frozen=True, slots=True)
class GenomeState:
    bot_id: str
    slot: int
    strategy: str
    generation: int
    params: Mapping[str, Any]
    metrics: Metrics


@dataclass(frozen=True, slots=True)
class EvolutionResult:
    elites: tuple[str, ...]
    culled: tuple[str, ...]
    children: tuple[dict[str, Any], ...]


def crossover(strategy: str, a: Mapping[str, Any], b: Mapping[str, Any], rng: random.Random) -> dict[str, Any]:
    return clamp_params(strategy, {name: (a if rng.random() < 0.5 else b).get(name, a.get(name)) for name in specs(strategy)})


def mutate(strategy: str, params: Mapping[str, Any], rng: random.Random, *, n_params: int = 2, scale: float = 1.0) -> dict[str, Any]:
    space = specs(strategy)
    out = dict(params)
    for name in rng.sample(sorted(space), k=min(n_params, len(space))):
        out[name] = space[name].sample_near(out.get(name, space[name].default), rng, scale)
    return clamp_params(strategy, out)


def evolve(
    population: Sequence[GenomeState],
    *,
    min_trades: int = 30,
    n_elites: int = 5,
    n_cull: int = 10,
    seed: int | None = None,
    drainers: Sequence[str] = (),
    protect: Sequence[str] = (),
) -> EvolutionResult:
    """One generation step. Immature genomes (< ``min_trades``) are neither crowned nor culled, except ``drainers`` (bots the
    trainer benched for losing on new coins): they are always replaced. Parents (elites) must have made money."""
    rng = random.Random(seed)
    mature = [g for g in population if g.metrics.trades >= min_trades]
    if len(mature) < 2 and not drainers:
        return EvolutionResult((), (), ())
    ranked = sorted(mature, key=lambda g: (g.metrics.fitness, -g.metrics.max_drawdown_pct), reverse=True)
    winners = [g for g in ranked if g.metrics.net > 0 and g.bot_id not in drainers]
    elites = winners[: min(n_elites, len(winners))] or [g for g in ranked if g.bot_id not in drainers][:1]
    if not elites:
        return EvolutionResult((), (), ())
    fitnesses = sorted(g.metrics.fitness for g in ranked) or [0.0]
    median = fitnesses[len(fitnesses) // 2]
    # Replace the drainers, then the worst mature non-elites that sit below the population median (or lose money outright).
    forced = [g for g in population if g.bot_id in set(drainers) and g not in elites]
    # ``protect``: bots whose rules just changed - their record measures the old rules, so they get a chance first (drainers excepted)
    culled = forced + [g for g in reversed(ranked) if g not in elites and g not in forced and g.bot_id not in set(protect)
                       and (g.metrics.fitness < median or g.metrics.net < 0)]
    culled = culled[: max(n_cull, len(forced))]
    if not culled:
        return EvolutionResult(tuple(g.bot_id for g in elites), (), ())
    weights = [len(elites) - i for i in range(len(elites))]
    next_generation = max(g.generation for g in population) + 1
    children: list[dict[str, Any]] = []
    for victim in culled:
        parent_a = rng.choices(elites, weights=weights, k=1)[0]
        same = [e for e in elites if e.strategy == parent_a.strategy and e is not parent_a]
        if same:
            params = crossover(parent_a.strategy, parent_a.params, rng.choice(same).params, rng)
            origin = "crossover"
        else:
            params = dict(parent_a.params)
            origin = "mutation"
        params = mutate(parent_a.strategy, params, rng, n_params=2 if origin == "crossover" else 3)
        children.append({
            "slot": victim.slot,
            "replaces": victim.bot_id,
            "strategy": parent_a.strategy,
            "generation": next_generation,
            "parent_a": parent_a.bot_id,
            "parent_b": same[0].bot_id if same else None,
            "params": params,
            "origin": origin,
        })
    return EvolutionResult(tuple(g.bot_id for g in elites), tuple(g.bot_id for g in culled), tuple(children))
