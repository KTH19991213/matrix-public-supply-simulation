from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


@dataclass(frozen=True)
class SelectionResult:
    rule: str
    participation_rate: float
    participant_indices: tuple[int, ...]
    status: str


def participant_count(n_pharmacies: int, participation_rate: float) -> int:
    if not 0 <= participation_rate <= 1:
        raise ValueError("participation_rate must be between 0 and 1.")
    return int(round(n_pharmacies * participation_rate))


def _top_demand(distances: np.ndarray, populations: np.ndarray, budget: int) -> np.ndarray:
    score = (populations[:, None] / (distances + 1.0)).sum(axis=0)
    return np.argsort(-score)[:budget]


def _max_coverage(distances: np.ndarray, populations: np.ndarray, budget: int, coverage_min: float = 12.5) -> np.ndarray:
    remaining = set(range(distances.shape[1]))
    chosen: list[int] = []
    covered = np.zeros(distances.shape[0], dtype=bool)
    for _ in range(budget):
        best = max(
            remaining,
            key=lambda j: populations[np.logical_and(~covered, distances[:, j] <= coverage_min)].sum(),
        )
        chosen.append(best)
        remaining.remove(best)
        covered |= distances[:, best] <= coverage_min
    return np.asarray(chosen, dtype=int)


def _max_coverage_ilp(
    distances: np.ndarray,
    populations: np.ndarray,
    budget: int,
    coverage_min: float,
) -> tuple[np.ndarray, str]:
    """Select exactly ``budget`` pharmacies to maximize population covered within the time threshold."""
    n_zones, n_pharmacies = distances.shape
    n_variables = n_pharmacies + n_zones
    coverage = distances <= coverage_min

    # y_j selects a participant; z_i can be one only with a selected nearby pharmacy.
    matrix = lil_matrix((1 + n_zones, n_variables), dtype=float)
    lower = np.full(1 + n_zones, -np.inf)
    upper = np.full(1 + n_zones, np.inf)
    matrix[0, :n_pharmacies] = 1.0
    lower[0] = upper[0] = budget
    for zone_idx in range(n_zones):
        matrix[zone_idx + 1, n_pharmacies + zone_idx] = 1.0
        matrix[zone_idx + 1, np.flatnonzero(coverage[zone_idx])] = -1.0
        upper[zone_idx + 1] = 0.0

    objective = np.zeros(n_variables)
    objective[n_pharmacies:] = -populations / max(float(populations.sum()), 1.0)
    solved = milp(
        c=objective,
        integrality=np.ones(n_variables),
        bounds=Bounds(np.zeros(n_variables), np.ones(n_variables)),
        constraints=LinearConstraint(matrix.tocsr(), lower, upper),
        options={"time_limit": 30.0},
    )
    if not solved.success or solved.x is None:
        return _max_coverage(distances, populations, budget, coverage_min), f"fallback_greedy:{solved.message}"
    selected = np.flatnonzero(solved.x[:n_pharmacies] > 0.5)
    if len(selected) != budget:
        return _max_coverage(distances, populations, budget, coverage_min), "fallback_greedy:invalid_budget"
    return selected.astype(int), "optimal"


def _p_median(distances: np.ndarray, populations: np.ndarray, budget: int, candidate_limit: int) -> tuple[np.ndarray, str]:
    """Solve a sparse static p-median model; DES still evaluates dynamic stockouts."""
    n_zones, n_pharmacies = distances.shape
    candidates = [np.argsort(distances[i])[: min(candidate_limit, n_pharmacies)] for i in range(n_zones)]
    pairs = [(i, int(j)) for i, js in enumerate(candidates) for j in js]
    n_y = n_pharmacies
    n_vars = n_y + len(pairs)
    pair_index = {pair: n_y + k for k, pair in enumerate(pairs)}

    rows = 1 + n_zones + len(pairs)
    matrix = lil_matrix((rows, n_vars), dtype=float)
    lower = np.full(rows, -np.inf)
    upper = np.full(rows, np.inf)

    matrix[0, :n_y] = 1.0
    lower[0] = upper[0] = budget
    row = 1
    for i, js in enumerate(candidates):
        for j in js:
            matrix[row, pair_index[(i, int(j))]] = 1.0
        lower[row] = upper[row] = 1.0
        row += 1
    for i, j in pairs:
        matrix[row, pair_index[(i, j)]] = 1.0
        matrix[row, j] = -1.0
        upper[row] = 0.0
        row += 1

    objective = np.zeros(n_vars)
    scale = max(float(populations.sum()), 1.0)
    for i, j in pairs:
        objective[pair_index[(i, j)]] = populations[i] * distances[i, j] / scale
    solved = milp(
        c=objective,
        integrality=np.ones(n_vars),
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=LinearConstraint(matrix.tocsr(), lower, upper),
        options={"time_limit": 30.0},
    )
    if not solved.success or solved.x is None:
        return _top_demand(distances, populations, budget), f"fallback_top_demand:{solved.message}"
    selected = np.flatnonzero(solved.x[:n_y] > 0.5)
    if len(selected) != budget:
        return _top_demand(distances, populations, budget), "fallback_top_demand:invalid_budget"
    return selected.astype(int), "optimal"


def choose_participants(
    pharmacies: pd.DataFrame,
    zones: pd.DataFrame,
    distances: np.ndarray,
    participation_rate: float,
    rule: str,
    seed: int,
    candidate_limit: int = 12,
    coverage_walk_minutes: float = 12.5,
) -> SelectionResult:
    budget = participant_count(len(pharmacies), participation_rate)
    if budget == 0:
        return SelectionResult(rule="no_information", participation_rate=0.0, participant_indices=(), status="baseline")
    if budget == len(pharmacies):
        return SelectionResult(rule=rule, participation_rate=participation_rate, participant_indices=tuple(range(budget)), status="all_participate")

    populations = zones["population"].to_numpy(dtype=float)
    if rule == "random":
        chosen = np.random.default_rng(seed).choice(len(pharmacies), size=budget, replace=False)
        status = "sampled"
    elif rule == "top_demand":
        chosen = _top_demand(distances, populations, budget)
        status = "deterministic"
    elif rule == "max_coverage":
        chosen = _max_coverage(distances, populations, budget, coverage_walk_minutes)
        status = "greedy"
    elif rule == "coverage_ilp":
        chosen, status = _max_coverage_ilp(distances, populations, budget, coverage_walk_minutes)
    elif rule == "p_median":
        chosen, status = _p_median(distances, populations, budget, candidate_limit)
    else:
        raise ValueError(f"Unknown participation rule: {rule}")
    return SelectionResult(
        rule=rule,
        participation_rate=participation_rate,
        participant_indices=tuple(sorted(int(x) for x in chosen)),
        status=status,
    )
