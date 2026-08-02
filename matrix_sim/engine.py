from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import simpy

from .config import SimulationConfig
from .selection import SelectionResult


@dataclass
class ReplicationMetrics:
    success_rate: float
    mean_wait_min: float
    mean_travel_min: float
    wasted_trips_per_request: float
    stockout_pharmacy_days: int
    stockout_before_cutoff_probability: float
    mean_utilization: float
    sales_gini: float
    total_cost: float
    requests: int
    successes: int
    failures: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _gini(values: np.ndarray) -> float:
    values = values.astype(float)
    if values.sum() <= 0:
        return 0.0
    ordered = np.sort(values)
    n = len(ordered)
    return float((2 * np.arange(1, n + 1) @ ordered) / (n * ordered.sum()) - (n + 1) / n)


class PharmacyNetworkDES:
    """Terminating, one-week DES with finite inventory and information-aware routing."""

    def __init__(
        self,
        zones: pd.DataFrame,
        pharmacies: pd.DataFrame,
        travel_minutes: np.ndarray,
        selection: SelectionResult,
        config: SimulationConfig,
        seed: int,
        trace_target: int = 0,
    ) -> None:
        self.zones = zones.reset_index(drop=True)
        self.pharmacies = pharmacies.reset_index(drop=True)
        self.travel = travel_minutes
        self.selection = selection
        self.config = config
        self.seed = seed
        self.n_pharmacies = len(pharmacies)
        self.trace_target = max(0, trace_target)
        self.trace_records: list[dict[str, object]] = []
        self.participates = np.zeros(self.n_pharmacies, dtype=bool)
        self.participates[list(selection.participant_indices)] = True

    def run(self) -> ReplicationMetrics:
        cfg = self.config
        env = simpy.Environment()
        resources = [simpy.Resource(env, capacity=cfg.n_servers_per_pharmacy) for _ in range(self.n_pharmacies)]
        inventory = np.zeros(self.n_pharmacies, dtype=int)
        reported_inventory = np.zeros(self.n_pharmacies, dtype=int)
        sales = np.zeros(self.n_pharmacies, dtype=int)
        stockout = np.zeros((cfg.n_days, self.n_pharmacies), dtype=bool)
        stockout_before_cutoff = np.zeros((cfg.n_days, self.n_pharmacies), dtype=bool)
        busy = np.zeros(self.n_pharmacies, dtype=float)
        waits: list[float] = []
        travels: list[float] = []
        counters = {"requests": 0, "successes": 0, "failures": 0, "wasted": 0}
        daily_supply = cfg.scaled_inventory()
        sorted_candidates = np.argsort(self.travel, axis=1)[:, : min(cfg.candidate_pharmacies, self.n_pharmacies)]
        expected_requests = sum(
            float(zone["population"]) * cfg.demand_multiplier_for(str(zone["district"]))
            for _, zone in self.zones.iterrows()
        ) * cfg.weekly_purchase_propensity * cfg.demand_scale
        trace_probability = min(1.0, self.trace_target / max(expected_requests, 1.0))

        def day_of(time: float) -> int:
            return min(int(time // cfg.day_duration_min), cfg.n_days - 1)

        def refresh_info():
            while env.now <= cfg.n_days * cfg.day_duration_min:
                reported_inventory[:] = inventory
                yield env.timeout(max(cfg.info_staleness_min, 0.5))

        def restock():
            for day in range(cfg.n_days):
                target = day * cfg.day_duration_min
                if env.now < target:
                    yield env.timeout(target - env.now)
                inventory[:] = daily_supply
                if cfg.info_staleness_min <= 0:
                    reported_inventory[:] = inventory

        def choose_target(zone_idx: int, has_app: bool, visited: set[int]) -> int | None:
            candidates = [int(j) for j in sorted_candidates[zone_idx] if int(j) not in visited]
            if not candidates:
                return None
            if has_app and self.participates.any():
                visible = [j for j in candidates if self.participates[j] and reported_inventory[j] >= cfg.masks_per_person]
                if visible:
                    return min(visible, key=lambda j: self.travel[zone_idx, j] + len(resources[j].queue) * cfg.service_mean)
            return candidates[0]

        def disaster_customer(
            zone_idx: int,
            arrival_time: float,
            customer_id: int,
            draws: np.ndarray,
            retry: bool = False,
            traced: bool = False,
        ):
            if env.now < arrival_time:
                yield env.timeout(arrival_time - env.now)
            counters["requests"] += 1
            has_app = bool(self.participates.any() and draws[0] < cfg.app_adoption_rate)
            visited: set[int] = set()
            travel_total = 0.0
            zone = self.zones.iloc[zone_idx]
            origin_latitude = float(zone["latitude"])
            origin_longitude = float(zone["longitude"])
            last_attempt = 0
            for attempt in range(1, cfg.max_reroutes + 2):
                last_attempt = attempt
                target = choose_target(zone_idx, has_app, visited)
                if target is None:
                    break
                leg = float(self.travel[zone_idx, target])
                if travel_total + leg > cfg.reroute_patience_min:
                    break
                travel_total += leg
                depart_time = env.now
                yield env.timeout(leg)
                visited.add(target)
                queued_at = env.now
                with resources[target].request() as request:
                    yield request
                    wait = env.now - queued_at
                    waits.append(wait)
                    if inventory[target] >= cfg.masks_per_person:
                        inventory[target] -= cfg.masks_per_person
                        if cfg.info_staleness_min <= 0:
                            reported_inventory[target] = inventory[target]
                        sales[target] += 1
                        counters["successes"] += 1
                        if traced:
                            self._append_trace(
                                customer_id, retry, zone_idx, target, depart_time, env.now, travel_total,
                                "purchase", inventory[target], has_app, attempt,
                                origin_latitude, origin_longitude,
                            )
                        service_draw = draws[2] if retry else draws[1]
                        service = cfg.mask_service_min + service_draw * (cfg.mask_service_max - cfg.mask_service_min)
                        busy[target] += service
                        if inventory[target] < cfg.masks_per_person:
                            current_day = day_of(env.now)
                            stockout[current_day, target] = True
                            if env.now - current_day * cfg.day_duration_min <= cfg.stockout_cutoff_min:
                                stockout_before_cutoff[current_day, target] = True
                        yield env.timeout(service)
                        travels.append(travel_total)
                        return
                    counters["wasted"] += 1
                    if traced:
                        self._append_trace(
                            customer_id, retry, zone_idx, target, depart_time, env.now, travel_total,
                            "stockout", inventory[target], has_app, attempt,
                            origin_latitude, origin_longitude,
                        )
                    pharmacy = self.pharmacies.iloc[target]
                    origin_latitude = float(pharmacy["latitude"])
                    origin_longitude = float(pharmacy["longitude"])
            counters["failures"] += 1
            if traced:
                self._append_trace(
                    customer_id, retry, zone_idx, None, env.now, env.now, travel_total,
                    "abandon", None, has_app, last_attempt, origin_latitude, origin_longitude,
                )
            travels.append(travel_total)
            if not retry and day_of(env.now) < cfg.n_weekdays and draws[3] < cfg.weekend_carryover_fraction:
                weekend_day = cfg.n_weekdays + min(int(draws[4] * cfg.n_weekend_days), cfg.n_weekend_days - 1)
                retry_time = weekend_day * cfg.day_duration_min + 30 + draws[5] * (cfg.day_duration_min - 31)
                env.process(disaster_customer(zone_idx, retry_time, customer_id, draws, retry=True, traced=traced))

        def general_customer(pharmacy_idx: int, arrival_time: float, service_draw: float):
            if env.now < arrival_time:
                yield env.timeout(arrival_time - env.now)
            with resources[pharmacy_idx].request() as request:
                yield request
                service = cfg.general_service_min + service_draw * (cfg.general_service_max - cfg.general_service_min)
                busy[pharmacy_idx] += service
                yield env.timeout(service)

        env.process(restock())
        env.process(refresh_info())
        schedule_rng = np.random.default_rng(self.seed)
        customer_id = 0
        for zone_idx, zone in self.zones.iterrows():
            population = float(zone["population"])
            multiplier = cfg.demand_multiplier_for(str(zone["district"]))
            total = int(schedule_rng.poisson(population * multiplier * cfg.weekly_purchase_propensity * cfg.demand_scale))
            for _ in range(total):
                day = int(schedule_rng.integers(0, cfg.n_weekdays))
                arrival = day * cfg.day_duration_min + float(schedule_rng.uniform(30, cfg.day_duration_min - 1))
                draws = schedule_rng.random(6)
                trace_hash = ((customer_id * 2_654_435_761 + self.seed) & 0xFFFFFFFF) / 0xFFFFFFFF
                env.process(disaster_customer(zone_idx, arrival, customer_id, draws, traced=trace_hash < trace_probability))
                customer_id += 1
        for day in range(cfg.n_days):
            for pharmacy_idx in range(self.n_pharmacies):
                count = int(schedule_rng.poisson(cfg.general_customer_rate_per_hour * cfg.day_duration_min / 60))
                for _ in range(count):
                    arrival = day * cfg.day_duration_min + float(schedule_rng.uniform(0, cfg.day_duration_min - 1))
                    env.process(general_customer(pharmacy_idx, arrival, float(schedule_rng.random())))
        env.run(until=cfg.n_days * cfg.day_duration_min + 60)

        requests = max(counters["requests"], 1)
        utilization = busy.sum() / (cfg.n_days * cfg.day_duration_min * cfg.n_servers_per_pharmacy * self.n_pharmacies)
        total_cost = (
            counters["failures"] * cfg.cost_per_unmet
            + counters["wasted"] * cfg.cost_per_wasted_trip
            + sum(waits) * cfg.cost_per_wait_minute
            + (cfg.app_weekly_fixed_cost if self.participates.any() else 0.0)
        )
        return ReplicationMetrics(
            success_rate=counters["successes"] / requests,
            mean_wait_min=float(np.mean(waits)) if waits else 0.0,
            mean_travel_min=float(np.mean(travels)) if travels else 0.0,
            wasted_trips_per_request=counters["wasted"] / requests,
            stockout_pharmacy_days=int(stockout.sum()),
            stockout_before_cutoff_probability=float(stockout_before_cutoff.mean()),
            mean_utilization=float(utilization),
            sales_gini=_gini(sales),
            total_cost=float(total_cost),
            requests=counters["requests"],
            successes=counters["successes"],
            failures=counters["failures"],
        )

    def _append_trace(
        self,
        customer_id: int,
        retry: bool,
        zone_idx: int,
        pharmacy_idx: int | None,
        depart_time: float,
        event_time: float,
        travel_total: float,
        outcome: str,
        inventory_after: int | None,
        has_app: bool,
        attempt: int,
        origin_latitude: float,
        origin_longitude: float,
    ) -> None:
        zone = self.zones.iloc[zone_idx]
        record: dict[str, object] = {
            "customer_id": customer_id,
            "retry": retry,
            "has_app": has_app,
            "zone_id": str(zone["zone_id"]),
            "zone_latitude": float(zone["latitude"]),
            "zone_longitude": float(zone["longitude"]),
            "origin_latitude": origin_latitude,
            "origin_longitude": origin_longitude,
            "depart_time": round(depart_time, 3),
            "event_time": round(event_time, 3),
            "travel_total_min": round(travel_total, 3),
            "outcome": outcome,
            "inventory_after": inventory_after,
            "attempt": attempt,
        }
        if pharmacy_idx is not None:
            pharmacy = self.pharmacies.iloc[pharmacy_idx]
            record.update({
                "pharmacy_id": str(pharmacy["pharmacy_id"]),
                "pharmacy_name": str(pharmacy.get("pharmacy_name", pharmacy["pharmacy_id"])),
                "pharmacy_latitude": float(pharmacy["latitude"]),
                "pharmacy_longitude": float(pharmacy["longitude"]),
            })
        self.trace_records.append(record)


def run_replications(
    zones: pd.DataFrame,
    pharmacies: pd.DataFrame,
    travel_minutes: np.ndarray,
    selection: SelectionResult,
    config: SimulationConfig,
    n_replications: int | None = None,
) -> pd.DataFrame:
    reps = n_replications or config.n_replications
    rows = []
    for offset in range(reps):
        metrics = PharmacyNetworkDES(
            zones, pharmacies, travel_minutes, selection, config, config.seed + offset
        ).run()
        row = metrics.to_dict()
        row["replication"] = offset
        row["rule"] = selection.rule
        row["participation_rate"] = selection.participation_rate
        row["participant_count"] = len(selection.participant_indices)
        rows.append(row)
    return pd.DataFrame(rows)


def run_trace(
    zones: pd.DataFrame,
    pharmacies: pd.DataFrame,
    travel_minutes: np.ndarray,
    selection: SelectionResult,
    config: SimulationConfig,
    trace_target: int = 160,
) -> tuple[ReplicationMetrics, pd.DataFrame]:
    """Run one illustrative replication and retain a bounded, spatially diverse customer trace."""
    model = PharmacyNetworkDES(zones, pharmacies, travel_minutes, selection, config, config.seed, trace_target)
    metrics = model.run()
    return metrics, pd.DataFrame(model.trace_records)
