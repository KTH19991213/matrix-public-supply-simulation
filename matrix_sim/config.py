from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SimulationConfig:
    day_duration_min: int = 480
    n_weekdays: int = 5
    n_weekend_days: int = 2
    daily_supply_per_pharmacy: int = 250
    masks_per_person: int = 2
    n_servers_per_pharmacy: int = 1
    mask_service_min: float = 1.0
    mask_service_max: float = 2.0
    general_service_min: float = 5.0
    general_service_max: float = 15.0
    general_customer_rate_per_hour: float = 1.0
    weekly_purchase_propensity: float = 0.55
    demand_scale: float = 0.10
    app_adoption_rate: float = 0.60
    info_staleness_min: float = 5.0
    max_reroutes: int = 2
    reroute_patience_min: float = 25.0
    weekend_carryover_fraction: float = 0.50
    detour_factor: float = 1.30
    walk_speed_kmh: float = 4.0
    travel_mode: str = "haversine_adjusted"
    walk_time_matrix_path: str | None = None
    coverage_walk_minutes: float = 12.5
    stockout_cutoff_min: float = 300.0
    candidate_pharmacies: int = 12
    district_demand_multipliers: dict[str, float] = field(default_factory=dict)
    seed: int = 42
    n_replications: int = 20
    cost_per_unmet: float = 2500.0
    cost_per_wasted_trip: float = 1200.0
    cost_per_wait_minute: float = 160.0
    app_weekly_fixed_cost: float = 1_900_000.0

    def demand_multiplier_for(self, district: str) -> float:
        return float(self.district_demand_multipliers.get(district, 1.0))

    @property
    def n_days(self) -> int:
        return self.n_weekdays + self.n_weekend_days

    @property
    def service_mean(self) -> float:
        return (self.mask_service_min + self.mask_service_max) / 2

    def scaled_inventory(self) -> int:
        units = round(self.daily_supply_per_pharmacy * self.demand_scale)
        return max(self.masks_per_person, units)


def load_config(path: str | Path | None = None) -> SimulationConfig:
    if path is None:
        return SimulationConfig()
    payload: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    demand = payload.get("demand", {})
    info = payload.get("info", {})
    geo = payload.get("geo", {})
    run = payload.get("run", {})
    supply = payload.get("supply", {})
    operations = payload.get("operations", {})
    coverage = payload.get("coverage", {})
    metrics = payload.get("metrics", {})
    cost = payload.get("cost", {})
    matrix_path = geo.get("walk_time_matrix_path")
    if matrix_path:
        matrix_path = str((Path(path).resolve().parent / matrix_path).resolve())
    return SimulationConfig(
        weekly_purchase_propensity=float(demand.get("weekly_purchase_propensity", 0.55)),
        district_demand_multipliers={str(k): float(v) for k, v in demand.get("daytime_multiplier", {}).items()},
        demand_scale=float(run.get("demand_scale", 0.10)),
        seed=int(run.get("seed", 42)),
        app_adoption_rate=float(info.get("app_adoption_rate", 0.60)),
        info_staleness_min=float(info.get("info_staleness_min", 5.0)),
        max_reroutes=int(info.get("max_reroutes", 2)),
        reroute_patience_min=float(info.get("reroute_patience_min", 25.0)),
        detour_factor=float(geo.get("detour_factor", 1.30)),
        walk_speed_kmh=float(geo.get("walk_speed_kmh", 4.0)),
        travel_mode=str(geo.get("travel_mode", "haversine_adjusted")),
        walk_time_matrix_path=matrix_path,
        coverage_walk_minutes=float(coverage.get("coverage_walk_minutes", 12.5)),
        stockout_cutoff_min=float(metrics.get("stockout_cutoff_min", 300.0)),
        daily_supply_per_pharmacy=int(supply.get("daily_supply_per_pharmacy", 250)),
        n_servers_per_pharmacy=int(operations.get("n_servers_per_pharmacy", 1)),
        general_customer_rate_per_hour=float(operations.get("general_customer_rate_per_hour", 1.0)),
        n_replications=int(run.get("n_replications", 20)),
        cost_per_unmet=float(cost.get("cost_per_unmet", 2500.0)),
        cost_per_wasted_trip=float(cost.get("cost_per_wasted_trip", 1200.0)),
        cost_per_wait_minute=float(cost.get("cost_per_wait_minute", 160.0)),
        app_weekly_fixed_cost=float(cost.get("app_weekly_fixed_cost", 1_900_000.0)),
    )
