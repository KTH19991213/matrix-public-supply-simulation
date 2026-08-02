from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .analysis import demand_intensity_sensitivity, herding_grid, main_sweep, random_layout_benchmark, scale_check
from .config import load_config
from .data import demo_dataset, load_dataset, load_travel_minutes
from .reporting import write_final_report, write_manifest
from .selection import choose_participants


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MATRIX pharmacy-network DES")
    parser.add_argument("command", choices=["verify", "sweep", "demand", "herding", "scale", "all"])
    parser.add_argument("--demo", action="store_true", help="Use only the bundled development dataset.")
    parser.add_argument("--data-dir", default="data/raw", help="Directory containing zones.csv and pharmacies.csv.")
    parser.add_argument("--district", default=None)
    parser.add_argument("--params", default=None)
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--layouts", type=int, default=10)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--rates", default="0,0.25,0.5,0.75,1.0", help="Comma-separated participation rates.")
    parser.add_argument("--rules", default="random,top_demand,p_median", help="Comma-separated selection rules.")
    parser.add_argument("--demand-scale", type=float, default=None, help="Override demand/inventory scale for a run.")
    parser.add_argument(
        "--propensities",
        default="0.40,0.55,0.70",
        help="Demand-only sensitivity values for weekly purchase propensity.",
    )
    parser.add_argument(
        "--sensitivity-rate",
        type=float,
        default=0.5,
        help="Participation rate held fixed for the demand-only sensitivity.",
    )
    return parser


def _load(args: argparse.Namespace):
    dataset = demo_dataset() if args.demo else load_dataset(args.data_dir, args.district)
    config = load_config(args.params)
    if not 0 <= config.stockout_cutoff_min <= config.day_duration_min:
        raise ValueError("metrics.stockout_cutoff_min must fall within one operating day.")
    if args.reps:
        config = replace(config, n_replications=args.reps)
    if args.demand_scale is not None:
        if args.demand_scale <= 0:
            raise ValueError("--demand-scale must be positive.")
        config = replace(config, demand_scale=args.demand_scale)
    travel, travel_source = load_travel_minutes(
        dataset.zones,
        dataset.pharmacies,
        config.walk_speed_kmh,
        config.detour_factor,
        config.walk_time_matrix_path,
    )
    return dataset, config, travel, travel_source


def _provenance(data_dir: str) -> dict:
    path = Path(data_dir) / "data_provenance.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _csv_values(value: str, cast):
    values = [cast(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("At least one comma-separated value is required.")
    return values


def _output_dir(base: str, source: str, command: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(base) / f"{source}_{command}_{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _verify(dataset, config, travel) -> None:
    zero = choose_participants(dataset.pharmacies, dataset.zones, travel, 0.0, "p_median", config.seed)
    full = choose_participants(dataset.pharmacies, dataset.zones, travel, 1.0, "p_median", config.seed)
    assert len(zero.participant_indices) == 0 and zero.rule == "no_information"
    assert len(full.participant_indices) == len(dataset.pharmacies)
    assert (travel >= 0).all()
    print("Verification passed: inputs, zero/full participation, and travel matrix are valid.")


def main() -> None:
    args = _parser().parse_args()
    dataset, config, travel, travel_source = _load(args)
    _verify(dataset, config, travel)
    if args.command == "verify":
        return
    output = _output_dir(args.out, dataset.source, args.command)
    command = " ".join(
        [args.command]
        + (["--demo"] if args.demo else [])
        + [f"--rates {args.rates}", f"--rules {args.rules}"]
        + ([f"--demand-scale {args.demand_scale}"] if args.demand_scale is not None else [])
    )
    write_manifest(output, config, dataset.source, command, travel_source, {} if args.demo else _provenance(args.data_dir))
    reps = config.n_replications
    rates = _csv_values(args.rates, float)
    rules = _csv_values(args.rules, str)

    if args.command in {"sweep", "all"}:
        raw, summary, selections = main_sweep(
            dataset.zones, dataset.pharmacies, travel, config,
            rates=rates,
            rules=rules,
            replications=reps,
        )
        raw.to_csv(output / "main_sweep_replications.csv", index=False)
        summary.to_csv(output / "main_sweep_summary.csv", index=False)
        selections.to_csv(output / "participant_layouts.csv", index=False)
        write_final_report(output, summary, dataset.source)
        if args.layouts > 0:
            benchmark = random_layout_benchmark(
                dataset.zones, dataset.pharmacies, travel, config, 0.5, args.layouts, max(4, reps // 2)
            )
            benchmark.to_csv(output / "random_layout_benchmark.csv", index=False)
        print(f"Sweep complete: {output}")

    if args.command == "demand":
        propensities = _csv_values(args.propensities, float)
        if not 0 <= args.sensitivity_rate <= 1:
            raise ValueError("--sensitivity-rate must be between 0 and 1.")
        raw, summary, selections = demand_intensity_sensitivity(
            dataset.zones,
            dataset.pharmacies,
            travel,
            config,
            args.sensitivity_rate,
            rules,
            propensities,
            reps,
        )
        raw.to_csv(output / "demand_sensitivity_replications.csv", index=False)
        summary.to_csv(output / "demand_sensitivity_summary.csv", index=False)
        selections.to_csv(output / "demand_sensitivity_layouts.csv", index=False)
        print(f"Demand-intensity sensitivity complete: {output}")

    if args.command in {"herding", "all"}:
        herding = herding_grid(
            dataset.zones, dataset.pharmacies, travel, config,
            participation_rates=[0.5, 0.75, 1.0],
            adoptions=[0.0, 0.25, 0.5, 0.75, 1.0],
            replications=max(4, reps // 2),
        )
        herding.to_csv(output / "herding_grid.csv", index=False)
        print(f"Herding diagnostic complete: {output}")

    if args.command in {"scale", "all"}:
        scales = scale_check(
            dataset.zones, dataset.pharmacies, travel, config, 0.5,
            scales=[0.1, 0.25, 0.5, 1.0], replications=max(3, reps // 4),
        )
        scales.to_csv(output / "scale_check.csv", index=False)
        print(f"Scale check complete: {output}")


if __name__ == "__main__":
    main()
