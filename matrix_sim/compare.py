from __future__ import annotations

"""Reproducible paired comparison for the core random versus p-median question."""

import argparse
from math import sqrt
from pathlib import Path

import pandas as pd
from scipy import stats


METRICS = ["success_rate", "wasted_trips_per_request", "mean_travel_min"]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute CRN paired confidence intervals for random versus p-median.")
    parser.add_argument("--result-dir", required=True, help="Completed sweep folder.")
    parser.add_argument("--rate", type=float, default=0.5)
    parser.add_argument("--demand-intensity", action="store_true", help="Compare each demand level in demand_sensitivity_replications.csv.")
    return parser


def paired_comparison(result_dir: Path, rate: float = 0.5) -> pd.DataFrame:
    raw = pd.read_csv(result_dir / "main_sweep_replications.csv")
    random = raw.loc[(raw["rule"] == "random") & (raw["participation_rate"] == rate)].set_index("replication")
    p_median = raw.loc[(raw["rule"] == "p_median") & (raw["participation_rate"] == rate)].set_index("replication")
    common = random.index.intersection(p_median.index)
    if len(common) < 2:
        raise ValueError("At least two aligned replications are required for a paired confidence interval.")
    rows = []
    for metric in METRICS:
        difference = random.loc[common, metric] - p_median.loc[common, metric]
        mean = float(difference.mean())
        half = float(stats.t.ppf(0.975, len(difference) - 1) * difference.std(ddof=1) / sqrt(len(difference)))
        rows.append({
            "comparison": "random_minus_p_median",
            "participation_rate": rate,
            "metric": metric,
            "replications": len(difference),
            "mean_difference": mean,
            "ci_low": mean - half,
            "ci_high": mean + half,
        })
    return pd.DataFrame(rows)


def paired_demand_intensity_comparison(result_dir: Path) -> pd.DataFrame:
    raw = pd.read_csv(result_dir / "demand_sensitivity_replications.csv")
    rows = []
    for propensity, group in raw.groupby("weekly_purchase_propensity"):
        random = group.loc[group["rule"] == "random"].set_index("replication")
        p_median = group.loc[group["rule"] == "p_median"].set_index("replication")
        common = random.index.intersection(p_median.index)
        if len(common) < 2:
            raise ValueError("At least two aligned replications are required for a paired confidence interval.")
        for metric in METRICS:
            difference = random.loc[common, metric] - p_median.loc[common, metric]
            half = float(stats.t.ppf(0.975, len(difference) - 1) * difference.std(ddof=1) / sqrt(len(difference)))
            rows.append({
                "comparison": "random_minus_p_median",
                "weekly_purchase_propensity": propensity,
                "replications": len(difference),
                "metric": metric,
                "mean_difference": float(difference.mean()),
                "ci_low": float(difference.mean() - half),
                "ci_high": float(difference.mean() + half),
            })
    return pd.DataFrame(rows)


def main() -> None:
    args = _parser().parse_args()
    result_dir = Path(args.result_dir)
    comparison = paired_demand_intensity_comparison(result_dir) if args.demand_intensity else paired_comparison(result_dir, args.rate)
    path = result_dir / ("paired_demand_random_vs_pmedian.csv" if args.demand_intensity else "paired_random_vs_pmedian.csv")
    comparison.to_csv(path, index=False)
    print(f"Paired comparison complete: {path}")


if __name__ == "__main__":
    main()
