from __future__ import annotations

from dataclasses import replace
from math import sqrt
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import stats

from .config import SimulationConfig
from .engine import run_replications
from .selection import choose_participants


METRICS = [
    "success_rate",
    "wasted_trips_per_request",
    "mean_travel_min",
    "mean_wait_min",
    "stockout_pharmacy_days",
    "stockout_before_cutoff_probability",
    "sales_gini",
    "total_cost",
]


def mean_ci(values: pd.Series, confidence: float = 0.95) -> tuple[float, float, float]:
    array = values.to_numpy(dtype=float)
    mean = float(array.mean())
    if len(array) < 2:
        return mean, mean, mean
    half = stats.t.ppf((1 + confidence) / 2, len(array) - 1) * array.std(ddof=1) / sqrt(len(array))
    return mean, mean - float(half), mean + float(half)


def summarize(raw: pd.DataFrame, group_columns: list[str] | None = None) -> pd.DataFrame:
    group_columns = group_columns or ["rule", "participation_rate", "participant_count"]
    rows: list[dict[str, float | int | str]] = []
    for keys, group in raw.groupby(group_columns, dropna=False):
        row = dict(zip(group_columns, keys, strict=True))
        row["replications"] = len(group)
        for metric in METRICS:
            mean, low, high = mean_ci(group[metric])
            row[metric] = mean
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_columns).reset_index(drop=True)


def main_sweep(
    zones: pd.DataFrame,
    pharmacies: pd.DataFrame,
    travel_minutes: np.ndarray,
    config: SimulationConfig,
    rates: list[float],
    rules: list[str],
    replications: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_frames: list[pd.DataFrame] = []
    selection_rows: list[dict[str, object]] = []
    for rate in rates:
        for index, rule in enumerate(rules):
            if rate in {0, 1} and index > 0:
                continue
            selection_started = perf_counter()
            selection = choose_participants(
                pharmacies,
                zones,
                travel_minutes,
                rate,
                rule,
                config.seed + index,
                config.candidate_pharmacies,
                config.coverage_walk_minutes,
            )
            selection_seconds = perf_counter() - selection_started
            if selection.participant_indices:
                selected = np.asarray(selection.participant_indices, dtype=int)
                nearest = travel_minutes[:, selected].min(axis=1)
                populations = zones["population"].to_numpy(dtype=float)
                population_total = max(float(populations.sum()), 1.0)
                weighted_coverage = float(
                    populations[nearest <= config.coverage_walk_minutes].sum() / population_total
                )
                weighted_mean_access = float(np.average(nearest, weights=populations))
            else:
                weighted_coverage = 0.0
                weighted_mean_access = float("nan")
            raw_frames.append(run_replications(zones, pharmacies, travel_minutes, selection, config, replications))
            selection_rows.append(
                {
                    "rule": selection.rule,
                    "participation_rate": rate,
                    "participant_count": len(selection.participant_indices),
                    "selection_status": selection.status,
                    "selection_seconds": selection_seconds,
                    "population_weighted_coverage": weighted_coverage,
                    "population_weighted_mean_access_min": weighted_mean_access,
                    "participant_indices": ";".join(map(str, selection.participant_indices)),
                }
            )
    raw = pd.concat(raw_frames, ignore_index=True)
    return raw, summarize(raw), pd.DataFrame(selection_rows)


def random_layout_benchmark(
    zones: pd.DataFrame,
    pharmacies: pd.DataFrame,
    travel_minutes: np.ndarray,
    config: SimulationConfig,
    participation_rate: float,
    layouts: int,
    replications: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    static = choose_participants(
        pharmacies,
        zones,
        travel_minutes,
        participation_rate,
        "p_median",
        config.seed,
        config.candidate_pharmacies,
        config.coverage_walk_minutes,
    )
    static_runs = run_replications(zones, pharmacies, travel_minutes, static, config, replications)
    static_mean = static_runs["success_rate"].mean()
    for layout in range(layouts):
        random_selection = choose_participants(
            pharmacies,
            zones,
            travel_minutes,
            participation_rate,
            "random",
            config.seed + 1000 + layout,
            config.candidate_pharmacies,
            config.coverage_walk_minutes,
        )
        runs = run_replications(zones, pharmacies, travel_minutes, random_selection, config, replications)
        rows.append(
            {
                "layout": layout,
                "random_success_rate": runs["success_rate"].mean(),
                "random_wasted_trips": runs["wasted_trips_per_request"].mean(),
                "p_median_success_rate": static_mean,
                "difference_pmedian_minus_random": static_mean - runs["success_rate"].mean(),
            }
        )
    return pd.DataFrame(rows)


def demand_intensity_sensitivity(
    zones: pd.DataFrame,
    pharmacies: pd.DataFrame,
    travel_minutes: np.ndarray,
    config: SimulationConfig,
    participation_rate: float,
    rules: list[str],
    propensities: list[float],
    replications: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Vary demand only while holding supply and the selected pharmacy sets fixed."""
    if not propensities or any(value <= 0 for value in propensities):
        raise ValueError("Demand propensities must be positive.")
    raw_frames: list[pd.DataFrame] = []
    selection_rows: list[dict[str, object]] = []
    for index, rule in enumerate(rules):
        selection = choose_participants(
            pharmacies,
            zones,
            travel_minutes,
            participation_rate,
            rule,
            config.seed + index,
            config.candidate_pharmacies,
            config.coverage_walk_minutes,
        )
        selection_rows.append(
            {
                "rule": selection.rule,
                "participation_rate": participation_rate,
                "participant_count": len(selection.participant_indices),
                "selection_status": selection.status,
                "participant_indices": ";".join(map(str, selection.participant_indices)),
            }
        )
        for propensity in propensities:
            current = run_replications(
                zones,
                pharmacies,
                travel_minutes,
                selection,
                replace(config, weekly_purchase_propensity=propensity),
                replications,
            )
            current["weekly_purchase_propensity"] = propensity
            current["demand_relative_to_base"] = propensity / config.weekly_purchase_propensity
            raw_frames.append(current)
    raw = pd.concat(raw_frames, ignore_index=True)
    summary = summarize(
        raw,
        ["rule", "participation_rate", "participant_count", "weekly_purchase_propensity", "demand_relative_to_base"],
    )
    return raw, summary, pd.DataFrame(selection_rows)


def herding_grid(
    zones: pd.DataFrame,
    pharmacies: pd.DataFrame,
    travel_minutes: np.ndarray,
    config: SimulationConfig,
    participation_rates: list[float],
    adoptions: list[float],
    replications: int,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for rate in participation_rates:
        selection = choose_participants(
            pharmacies,
            zones,
            travel_minutes,
            rate,
            "p_median",
            config.seed,
            config.candidate_pharmacies,
            config.coverage_walk_minutes,
        )
        for adoption in adoptions:
            run_config = replace(config, app_adoption_rate=adoption)
            current = run_replications(zones, pharmacies, travel_minutes, selection, run_config, replications)
            current["app_adoption_rate"] = adoption
            frames.append(current)
    raw = pd.concat(frames, ignore_index=True)
    summary = summarize(raw)
    adoption_means = raw.groupby(["participation_rate", "app_adoption_rate"], as_index=False)[METRICS].mean()
    return adoption_means


def scale_check(
    zones: pd.DataFrame,
    pharmacies: pd.DataFrame,
    travel_minutes: np.ndarray,
    config: SimulationConfig,
    participation_rate: float,
    scales: list[float],
    replications: int,
) -> pd.DataFrame:
    selection = choose_participants(
        pharmacies,
        zones,
        travel_minutes,
        participation_rate,
        "p_median",
        config.seed,
        config.candidate_pharmacies,
        config.coverage_walk_minutes,
    )
    rows: list[dict[str, float]] = []
    for scale in scales:
        current = run_replications(zones, pharmacies, travel_minutes, selection, replace(config, demand_scale=scale), replications)
        rows.append({"demand_scale": scale, **current[METRICS].mean().to_dict()})
    return pd.DataFrame(rows)
