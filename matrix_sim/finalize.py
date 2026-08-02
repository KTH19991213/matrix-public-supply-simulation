from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .analysis import summarize
from .config import load_config
from .data import load_dataset, load_travel_minutes


COLORS = {
    "no_information": "#6c757d",
    "random": "#e76f51",
    "p_median": "#5e60ce",
    "coverage_ilp": "#2a9d8f",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Consolidate compatible MATRIX sweep components.")
    parser.add_argument("--component", action="append", required=True, help="Completed sweep directory.")
    parser.add_argument("--out", required=True, help="New authoritative result directory.")
    parser.add_argument("--visual-out", default=None, help="Optional directory for final PNG figures.")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--district", default="송파구")
    parser.add_argument("--params", default="params.yaml")
    return parser


def _read_component(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw = pd.read_csv(path / "main_sweep_replications.csv")
    layouts = pd.read_csv(path / "participant_layouts.csv")
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    return raw, layouts, manifest


def _manifest_signature(manifest: dict) -> tuple[dict, dict, str]:
    return manifest["config"], manifest.get("input_provenance", {}), manifest["travel_source"]


def _paired_comparisons(raw: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    metrics = ["success_rate", "wasted_trips_per_request", "mean_travel_min"]
    for rate in (0.25, 0.5, 0.75):
        random = raw.loc[
            (raw["rule"] == "random") & np.isclose(raw["participation_rate"], rate)
        ].set_index("replication")
        for comparator in ("p_median", "coverage_ilp"):
            other = raw.loc[
                (raw["rule"] == comparator) & np.isclose(raw["participation_rate"], rate)
            ].set_index("replication")
            common = random.index.intersection(other.index)
            if len(common) < 2:
                continue
            for metric in metrics:
                difference = random.loc[common, metric] - other.loc[common, metric]
                mean = float(difference.mean())
                half = float(
                    stats.t.ppf(0.975, len(common) - 1)
                    * difference.std(ddof=1)
                    / sqrt(len(common))
                )
                rows.append(
                    {
                        "participation_rate": rate,
                        "comparison": f"random_minus_{comparator}",
                        "metric": metric,
                        "replications": len(common),
                        "mean_difference": mean,
                        "ci_low": mean - half,
                        "ci_high": mean + half,
                    }
                )
    return pd.DataFrame(rows)


def _participation_chart(summary: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    baseline = summary.loc[np.isclose(summary["participation_rate"], 0.0)].iloc[0]
    full = summary.loc[np.isclose(summary["participation_rate"], 1.0)].iloc[0]
    labels = {"random": "무작위", "p_median": "p-median", "coverage_ilp": "12.5분 커버리지 ILP"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), constrained_layout=True)
    for rule in labels:
        rows = summary.loc[summary["rule"] == rule].copy()
        endpoints = pd.DataFrame([{**baseline.to_dict(), "rule": rule}, {**full.to_dict(), "rule": rule}])
        rows = (
            pd.concat([rows, endpoints], ignore_index=True)
            .drop_duplicates("participation_rate", keep="first")
            .sort_values("participation_rate")
        )
        x = rows["participation_rate"] * 100
        color = COLORS[rule]
        axes[0].errorbar(
            x,
            rows["success_rate"] * 100,
            yerr=[
                (rows["success_rate"] - rows["success_rate_ci_low"]) * 100,
                (rows["success_rate_ci_high"] - rows["success_rate"]) * 100,
            ],
            marker="o",
            linewidth=2.2,
            capsize=3,
            color=color,
            label=labels[rule],
        )
        axes[1].errorbar(
            x,
            rows["wasted_trips_per_request"],
            yerr=[
                rows["wasted_trips_per_request"] - rows["wasted_trips_per_request_ci_low"],
                rows["wasted_trips_per_request_ci_high"] - rows["wasted_trips_per_request"],
            ],
            marker="o",
            linewidth=2.2,
            capsize=3,
            color=color,
            label=labels[rule],
        )
    axes[0].set_title("A. 참여율별 구매성공률", loc="left", fontweight="bold")
    axes[0].set_ylabel("구매성공률 (%)")
    axes[1].set_title("B. 참여율별 헛걸음", loc="left", fontweight="bold")
    axes[1].set_ylabel("요청당 헛걸음 횟수")
    for ax in axes:
        ax.set_xlabel("재고정보 공개 참여율 (%)")
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#dee2e6", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle("송파구 참여율과 참여 약국 배치의 결합 효과 (30회 복제, 95% 신뢰구간)", x=0.02, ha="left", fontweight="bold")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _coverage_chart(summary: pd.DataFrame, layouts: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    rules = ["random", "p_median", "coverage_ilp"]
    labels = ["무작위", "p-median", "커버리지 ILP"]
    colors = [COLORS[rule] for rule in rules]
    spatial = layouts.loc[
        layouts["rule"].isin(rules) & np.isclose(layouts["participation_rate"], 0.25)
    ].set_index("rule").loc[rules]
    outcomes = summary.loc[
        summary["rule"].isin(rules) & np.isclose(summary["participation_rate"], 0.25)
    ].set_index("rule").loc[rules]
    x = np.arange(len(rules))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), constrained_layout=True)
    axes[0].bar(x, spatial["population_weighted_coverage"] * 100, color=colors)
    axes[0].set_ylim(95, 100)
    axes[0].set_ylabel("생활인구 커버리지 (%)")
    axes[0].set_title("A. 12.5분 이내 커버리지", loc="left", fontweight="bold")
    axes[1].bar(x, spatial["population_weighted_mean_access_min"], color=colors)
    axes[1].set_ylabel("인구가중 평균 이동시간 (분)")
    axes[1].set_title("B. 최근접 참여 약국 접근시간", loc="left", fontweight="bold")
    axes[2].bar(x, outcomes["success_rate"] * 100, color=colors)
    axes[2].errorbar(
        x,
        outcomes["success_rate"] * 100,
        yerr=[
            (outcomes["success_rate"] - outcomes["success_rate_ci_low"]) * 100,
            (outcomes["success_rate_ci_high"] - outcomes["success_rate"]) * 100,
        ],
        fmt="none",
        color="#343a40",
        capsize=4,
    )
    axes[2].set_ylim(49, 55)
    axes[2].set_ylabel("구매성공률 (%)")
    axes[2].set_title("C. DES 구매성공률", loc="left", fontweight="bold")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", color="#dee2e6", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("참여율 25%: 정적 공간 목적과 동적 재고 성과의 비교", x=0.02, ha="left", fontweight="bold")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parser().parse_args()
    components = [Path(value) for value in args.component]
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=False)

    raw_frames: list[pd.DataFrame] = []
    layout_frames: list[pd.DataFrame] = []
    manifests: list[dict] = []
    for component in components:
        raw, layouts, manifest = _read_component(component)
        raw_frames.append(raw)
        layout_frames.append(layouts)
        manifests.append(manifest)

    signature = _manifest_signature(manifests[0])
    if any(_manifest_signature(manifest) != signature for manifest in manifests[1:]):
        raise ValueError("Component manifests do not share the same config, input provenance, and travel source.")

    dataset = load_dataset(args.data_dir, args.district)
    config = load_config(args.params)
    travel, travel_source = load_travel_minutes(
        dataset.zones,
        dataset.pharmacies,
        config.walk_speed_kmh,
        config.detour_factor,
        config.walk_time_matrix_path,
    )
    if travel_source != signature[2]:
        raise ValueError("Current travel source does not match the component manifests.")

    raw = pd.concat(raw_frames, ignore_index=True)
    key = ["rule", "participation_rate", "replication"]
    if raw.duplicated(key).any():
        duplicates = raw.loc[raw.duplicated(key, keep=False), key]
        raise ValueError(f"Duplicate replication rows found:\n{duplicates}")
    counts = raw.groupby(["rule", "participation_rate"]).size()
    if not (counts == 30).all():
        raise ValueError(f"Every final scenario must contain 30 replications:\n{counts}")

    layouts = pd.concat(layout_frames, ignore_index=True)
    layouts = layouts.drop_duplicates(["rule", "participation_rate"], keep="last")
    if "selection_seconds" not in layouts:
        layouts["selection_seconds"] = np.nan
    if "population_weighted_coverage" not in layouts:
        layouts["population_weighted_coverage"] = np.nan
    if "population_weighted_mean_access_min" not in layouts:
        layouts["population_weighted_mean_access_min"] = np.nan
    populations = dataset.zones["population"].to_numpy(dtype=float)
    population_total = max(float(populations.sum()), 1.0)
    for row_index, row in layouts.iterrows():
        text = "" if pd.isna(row["participant_indices"]) else str(row["participant_indices"])
        selected = np.asarray([int(value) for value in text.split(";") if value.strip()], dtype=int)
        if selected.size == 0:
            layouts.at[row_index, "population_weighted_coverage"] = 0.0
            layouts.at[row_index, "population_weighted_mean_access_min"] = np.nan
            continue
        nearest = travel[:, selected].min(axis=1)
        layouts.at[row_index, "population_weighted_coverage"] = float(
            populations[nearest <= config.coverage_walk_minutes].sum() / population_total
        )
        layouts.at[row_index, "population_weighted_mean_access_min"] = float(
            np.average(nearest, weights=populations)
        )
    summary = summarize(raw)
    comparisons = _paired_comparisons(raw)
    static = layouts[
        [
            "rule",
            "participation_rate",
            "participant_count",
            "selection_status",
            "selection_seconds",
            "population_weighted_coverage",
            "population_weighted_mean_access_min",
        ]
    ].sort_values(["participation_rate", "rule"])

    raw.to_csv(output / "final_replications.csv", index=False)
    summary.to_csv(output / "final_summary.csv", index=False)
    layouts.to_csv(output / "final_layouts.csv", index=False)
    static.to_csv(output / "static_accessibility.csv", index=False)
    comparisons.to_csv(output / "paired_comparisons.csv", index=False)
    final_manifest = {
        "status": "authoritative",
        "components": [str(path.resolve()) for path in components],
        "config": signature[0],
        "input_provenance": signature[1],
        "travel_source": signature[2],
        "scenario_replications": 30,
    }
    (output / "final_manifest.json").write_text(
        json.dumps(final_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if args.visual_out:
        visual_out = Path(args.visual_out)
        visual_out.mkdir(parents=True, exist_ok=True)
        _participation_chart(summary, visual_out / "06_참여율_곡선_최종.png")
        _coverage_chart(summary, layouts, visual_out / "11_25퍼센트_커버리지_비교.png")
    print(f"Final evidence complete: {output}")


if __name__ == "__main__":
    main()
