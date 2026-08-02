import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from matrix_sim.config import SimulationConfig, load_config
from matrix_sim.data import demo_dataset, haversine_minutes, load_travel_minutes
from matrix_sim.engine import run_replications
from matrix_sim.analysis import demand_intensity_sensitivity, main_sweep
from matrix_sim.selection import choose_participants


class InvariantTests(unittest.TestCase):
    def setUp(self):
        self.data = demo_dataset()
        self.config = SimulationConfig(demand_scale=0.02, n_replications=2)
        self.travel = haversine_minutes(
            self.data.zones, self.data.pharmacies, self.config.walk_speed_kmh, self.config.detour_factor
        )

    def test_zero_participation_is_real_baseline(self):
        selection = choose_participants(self.data.pharmacies, self.data.zones, self.travel, 0.0, "p_median", 42)
        self.assertEqual(selection.rule, "no_information")
        self.assertEqual(len(selection.participant_indices), 0)

    def test_full_participation_selects_every_pharmacy(self):
        selection = choose_participants(self.data.pharmacies, self.data.zones, self.travel, 1.0, "p_median", 42)
        self.assertEqual(len(selection.participant_indices), len(self.data.pharmacies))

    def test_p_median_uses_exact_budget(self):
        selection = choose_participants(self.data.pharmacies, self.data.zones, self.travel, 0.5, "p_median", 42)
        self.assertEqual(len(selection.participant_indices), 8)

    def test_coverage_ilp_uses_exact_budget(self):
        selection = choose_participants(self.data.pharmacies, self.data.zones, self.travel, 0.5, "coverage_ilp", 42)
        self.assertEqual(len(selection.participant_indices), 8)

    def test_coverage_ilp_is_not_worse_than_greedy_coverage(self):
        greedy = choose_participants(self.data.pharmacies, self.data.zones, self.travel, 0.5, "max_coverage", 42)
        optimized = choose_participants(self.data.pharmacies, self.data.zones, self.travel, 0.5, "coverage_ilp", 42)
        populations = self.data.zones["population"].to_numpy()
        greedy_covered = (self.travel[:, greedy.participant_indices].min(axis=1) <= 12.5) @ populations
        optimized_covered = (self.travel[:, optimized.participant_indices].min(axis=1) <= 12.5) @ populations
        self.assertGreaterEqual(optimized_covered, greedy_covered)

    def test_same_seed_is_reproducible(self):
        selection = choose_participants(self.data.pharmacies, self.data.zones, self.travel, 0.5, "p_median", 42)
        first = run_replications(self.data.zones, self.data.pharmacies, self.travel, selection, self.config, 1)
        second = run_replications(self.data.zones, self.data.pharmacies, self.travel, selection, self.config, 1)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_engine_produces_bounded_metrics(self):
        selection = choose_participants(self.data.pharmacies, self.data.zones, self.travel, 0.5, "p_median", 42)
        results = run_replications(self.data.zones, self.data.pharmacies, self.travel, selection, self.config, 2)
        self.assertTrue(results["success_rate"].between(0, 1).all())
        self.assertTrue((results["wasted_trips_per_request"] >= 0).all())
        self.assertTrue((results["stockout_pharmacy_days"] >= 0).all())
        self.assertTrue(results["stockout_before_cutoff_probability"].between(0, 1).all())

    def test_district_demand_multiplier_is_applied(self):
        config = SimulationConfig(district_demand_multipliers={"송파구": 1.5})
        self.assertEqual(config.demand_multiplier_for("송파구"), 1.5)
        self.assertEqual(config.demand_multiplier_for("중구"), 1.0)

    def test_wide_walking_matrix_uses_input_order(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "walking.csv"
            zones = self.data.zones.iloc[:2].copy()
            pharmacies = self.data.pharmacies.iloc[:3].copy()
            lines = ["zone_id," + ",".join(pharmacies["pharmacy_id"])]
            lines.extend(
                f"{zone_id}," + ",".join(str(value) for value in values)
                for zone_id, values in zip(zones["zone_id"], [[1, 2, 3], [4, 5, 6]], strict=True)
            )
            path.write_text("\n".join(lines), encoding="utf-8")
            matrix, source = load_travel_minutes(zones, pharmacies, 4.0, 1.3, path)
        self.assertEqual(source, "walking_matrix:walking.csv")
        self.assertEqual(matrix.tolist(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    def test_config_reads_execution_parameters(self):
        config = load_config(Path(__file__).resolve().parents[1] / "params.yaml")
        self.assertEqual(config.coverage_walk_minutes, 12.5)
        self.assertEqual(config.stockout_cutoff_min, 300.0)
        self.assertEqual(config.demand_multiplier_for("중구"), 1.0)
        self.assertEqual(config.daily_supply_per_pharmacy, 250)

    def test_demand_sensitivity_changes_demand_not_layout(self):
        raw, summary, layouts = demand_intensity_sensitivity(
            self.data.zones,
            self.data.pharmacies,
            self.travel,
            self.config,
            participation_rate=0.5,
            rules=["random"],
            propensities=[0.40, 0.70],
            replications=1,
        )
        self.assertEqual(len(layouts), 1)
        self.assertEqual(len(summary), 2)
        self.assertEqual(set(raw["weekly_purchase_propensity"]), {0.40, 0.70})
        self.assertEqual(set(raw["participant_count"]), {8})

    def test_main_sweep_records_spatial_evidence_and_deduplicates_endpoints(self):
        raw, summary, layouts = main_sweep(
            self.data.zones,
            self.data.pharmacies,
            self.travel,
            self.config,
            rates=[0.0, 1.0],
            rules=["random", "p_median", "coverage_ilp"],
            replications=1,
        )
        self.assertEqual(len(raw), 2)
        self.assertEqual(len(summary), 2)
        self.assertEqual(len(layouts), 2)
        self.assertIn("population_weighted_coverage", layouts.columns)
        self.assertIn("population_weighted_mean_access_min", layouts.columns)
        full = layouts.loc[layouts["participation_rate"] == 1.0].iloc[0]
        self.assertGreater(float(full["population_weighted_coverage"]), 0.0)



if __name__ == "__main__":
    unittest.main()
