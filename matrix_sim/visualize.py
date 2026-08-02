from __future__ import annotations

"""Create presentation-ready maps and a small local interactive map viewer."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from .data import haversine_minutes


COLORS = {
    "demand": "#168aad",
    "pharmacy": "#495057",
    "random": "#e76f51",
    "p_median": "#5e60ce",
    "coverage_ilp": "#2a9d8f",
    "selected": "#f4a261",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create presentation maps from a completed MATRIX sweep.")
    parser.add_argument("--data-dir", default="data/raw", help="Directory containing zones.csv and pharmacies.csv.")
    parser.add_argument("--result-dir", required=True, help="Completed sweep folder containing CSV outputs.")
    parser.add_argument("--out", default="visuals", help="Directory for PNG files and the local map viewer.")
    parser.add_argument("--district", default="송파구", help="District used for the completed sweep.")
    parser.add_argument("--layout-benchmark", default=None, help="Optional random_layout_benchmark.csv from a separate completed run.")
    parser.add_argument("--supplemental-summary", default=None, help="Optional summary CSV to combine before plotting participation curves.")
    parser.add_argument("--demand-sensitivity", default=None, help="Optional demand_sensitivity_summary.csv to plot as a separate chart.")
    parser.add_argument("--demand-title", default="송파구", help="District label for the demand-sensitivity figure.")
    parser.add_argument("--demand-output", default="07_수요강도_민감도.png", help="Filename for the demand-sensitivity figure.")
    parser.add_argument("--demand-only", action="store_true", help="Create only the demand-sensitivity figure without regenerating maps.")
    parser.add_argument("--stockout-summary", action="append", default=[], help="One or more summary CSV files containing the cutoff stockout metric.")
    parser.add_argument("--stockout-only", action="store_true", help="Create only the cutoff-stockout chart.")
    return parser


def _load_inputs(data_dir: Path, result_dir: Path, district: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    zones = pd.read_csv(data_dir / "zones.csv")
    pharmacies = pd.read_csv(data_dir / "pharmacies.csv")
    layout_path = result_dir / "participant_layouts.csv"
    summary_path = result_dir / "main_sweep_summary.csv"
    if not layout_path.exists():
        layout_path = result_dir / "final_layouts.csv"
    if not summary_path.exists():
        summary_path = result_dir / "final_summary.csv"
    layouts = pd.read_csv(layout_path)
    summary = pd.read_csv(summary_path)
    required = {"zone_id", "population", "latitude", "longitude"}
    if not required.issubset(zones.columns):
        raise ValueError(f"zones.csv must include {sorted(required)}")
    if not {"pharmacy_id", "latitude", "longitude"}.issubset(pharmacies.columns):
        raise ValueError("pharmacies.csv must include pharmacy_id, latitude, longitude")
    zones = zones.loc[zones["district"] == district].reset_index(drop=True)
    pharmacies = pharmacies.loc[pharmacies["district"] == district].reset_index(drop=True)
    if zones.empty or pharmacies.empty:
        raise ValueError(f"No zones or pharmacies found for district: {district}")
    return zones, pharmacies, layouts, summary


def _selection(layouts: pd.DataFrame, rule: str, rate: float = 0.5) -> set[int]:
    rows = layouts.loc[(layouts["rule"] == rule) & np.isclose(layouts["participation_rate"], rate)]
    if rows.empty:
        raise ValueError(f"No {rule} selection at participation rate {rate} in participant_layouts.csv")
    text = str(rows.iloc[0]["participant_indices"])
    return {int(value) for value in text.split(";") if value.strip()}


def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "Malgun Gothic",
        "axes.unicode_minus": False,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
    })


def _bounds(zones: pd.DataFrame, pharmacies: pd.DataFrame) -> tuple[float, float, float, float]:
    lon_min = min(zones.longitude.min(), pharmacies.longitude.min())
    lon_max = max(zones.longitude.max(), pharmacies.longitude.max())
    lat_min = min(zones.latitude.min(), pharmacies.latitude.min())
    lat_max = max(zones.latitude.max(), pharmacies.latitude.max())
    lon_pad = (lon_max - lon_min) * 0.06
    lat_pad = (lat_max - lat_min) * 0.06
    return lon_min - lon_pad, lon_max + lon_pad, lat_min - lat_pad, lat_max + lat_pad


def _map_axis(ax: plt.Axes, bounds: tuple[float, float, float, float], title: str) -> None:
    lon_min, lon_max, lat_min, lat_max = bounds
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, loc="left", pad=12)
    ax.grid(color="#d8e2dc", linewidth=0.5, alpha=0.7)
    ax.set_xlabel("경도")
    ax.set_ylabel("위도")


def spatial_inputs_map(zones: pd.DataFrame, pharmacies: pd.DataFrame, output: Path) -> None:
    bounds = _bounds(zones, pharmacies)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    norm = Normalize(vmin=float(zones.population.min()), vmax=float(zones.population.quantile(0.99)))
    scatter = axes[0].scatter(
        zones.longitude, zones.latitude, c=zones.population, cmap="YlGnBu", norm=norm,
        marker="s", s=14, alpha=0.9, linewidths=0,
    )
    _map_axis(axes[0], bounds, "A. 공식 250m 생활인구 수요지")
    colorbar = fig.colorbar(scatter, ax=axes[0], shrink=0.74)
    colorbar.set_label("09:00-18:00 평균 생활인구")
    axes[1].scatter(pharmacies.longitude, pharmacies.latitude, s=10, c=COLORS["pharmacy"], alpha=0.72, linewidths=0)
    _map_axis(axes[1], bounds, "B. 심평원 약국 좌표 (416개)")
    axes[1].text(0.02, 0.02, "송파구\n실제 공간 입력자료", transform=axes[1].transAxes,
                 va="bottom", fontsize=11, color="#343a40", bbox={"facecolor": "white", "edgecolor": "#adb5bd", "pad": 6})
    fig.suptitle("연구 입력의 공간 분포", x=0.02, ha="left", fontsize=19, fontweight="bold")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def participant_layout_map(zones: pd.DataFrame, pharmacies: pd.DataFrame, layouts: pd.DataFrame, output: Path) -> None:
    bounds = _bounds(zones, pharmacies)
    rules = ("random", "p_median", "coverage_ilp")
    labels = ("A. 무작위 배치", "B. p-median 배치", "C. Coverage ILP 배치")
    selections = {rule: _selection(layouts, rule) for rule in rules}
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), constrained_layout=True)
    for ax, rule, label in zip(axes, rules, labels):
        selected = np.array([index in selections[rule] for index in range(len(pharmacies))])
        ax.scatter(pharmacies.loc[~selected, "longitude"], pharmacies.loc[~selected, "latitude"],
                   s=8, c="#cfd8dc", alpha=0.55, linewidths=0, label="비참여 약국")
        ax.scatter(pharmacies.loc[selected, "longitude"], pharmacies.loc[selected, "latitude"],
                   s=18, c=COLORS[rule], alpha=0.95, linewidths=0, label="참여 약국")
        _map_axis(ax, bounds, f"{label}: 참여율 50% (208개)")
        ax.legend(loc="lower right", frameon=True, framealpha=0.94)
    fig.suptitle("같은 참여 수, 다른 참여 약국 배치", x=0.02, ha="left", fontsize=19, fontweight="bold")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def outcome_chart(summary: pd.DataFrame, output: Path) -> None:
    focus = summary.loc[np.isclose(summary.participation_rate, 0.5)].copy()
    baseline = summary.loc[np.isclose(summary.participation_rate, 0.0)].copy()
    if not baseline.empty:
        focus = pd.concat([baseline.iloc[:1], focus], ignore_index=True)
    order = ["no_information", "random", "p_median", "coverage_ilp"]
    focus["rank"] = focus.rule.map({name: index for index, name in enumerate(order)})
    focus = focus.sort_values("rank")
    labels = {"no_information": "정보 없음\n(0%)", "random": "무작위\n(50%)", "p_median": "p-median\n(50%)", "coverage_ilp": "Coverage ILP\n(50%)"}
    x = np.arange(len(focus))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    colors = ["#6c757d" if rule == "no_information" else COLORS.get(rule, COLORS["selected"]) for rule in focus.rule]
    axes[0].bar(x, focus.success_rate * 100, color=colors, width=0.62)
    axes[0].errorbar(x, focus.success_rate * 100,
                     yerr=[(focus.success_rate - focus.success_rate_ci_low) * 100,
                           (focus.success_rate_ci_high - focus.success_rate) * 100],
                     fmt="none", color="#343a40", capsize=4)
    axes[0].set_ylim(45, max(65, float(focus.success_rate_ci_high.max() * 100 + 3)))
    axes[0].set_ylabel("구매성공률 (%)")
    axes[0].set_title("A. 구매성공률 (95% 신뢰구간)", loc="left", fontweight="bold")
    axes[0].grid(axis="y", color="#dee2e6", linewidth=0.7)
    axes[1].bar(x, focus.wasted_trips_per_request, color=colors, width=0.62)
    axes[1].set_ylabel("요청 1건당 헛걸음 횟수")
    axes[1].set_title("B. 헛걸음 부담", loc="left", fontweight="bold")
    axes[1].grid(axis="y", color="#dee2e6", linewidth=0.7)
    for ax in axes:
        ax.set_xticks(x, [labels.get(rule, rule) for rule in focus.rule])
        ax.spines[["top", "right"]].set_visible(False)
    replications = int(focus["replications"].max())
    fig.suptitle(f"송파구 실제 공간 입력, {replications}회 복제, 수요·재고 축소비율 0.1", x=0.02, ha="left", fontsize=16, fontweight="bold")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _access_by_rule(zones: pd.DataFrame, pharmacies: pd.DataFrame, layouts: pd.DataFrame) -> dict[str, np.ndarray]:
    """Nearest participating-pharmacy time under the same travel approximation as the sweep."""
    travel = haversine_minutes(zones, pharmacies, speed_kmh=4.0, detour=1.3)
    selections = {rule: _selection(layouts, rule) for rule in ("random", "p_median", "coverage_ilp")}
    selections["all"] = set(range(len(pharmacies)))
    return {
        rule: travel[:, sorted(selected)].min(axis=1)
        for rule, selected in selections.items()
    }


def service_access_map(zones: pd.DataFrame, pharmacies: pd.DataFrame, layouts: pd.DataFrame, output: Path) -> None:
    bounds = _bounds(zones, pharmacies)
    access = _access_by_rule(zones, pharmacies, layouts)
    rules = ("random", "p_median", "coverage_ilp")
    labels = ("A. 무작위 배치", "B. p-median 배치", "C. Coverage ILP 배치")
    max_minutes = max(float(np.quantile(access[rule], 0.98)) for rule in rules)
    norm = Normalize(vmin=0, vmax=max_minutes)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), constrained_layout=True)
    for ax, rule, label in zip(axes, rules, labels):
        scatter = ax.scatter(zones.longitude, zones.latitude, c=access[rule], cmap="RdYlGn_r", norm=norm,
                             s=8 + 50 * np.sqrt(zones.population / zones.population.max()), alpha=0.88, linewidths=0)
        weighted_mean = float(np.average(access[rule], weights=zones.population))
        covered = float(np.average(access[rule] <= 12.5, weights=zones.population))
        _map_axis(ax, bounds, f"{label}: 참여율 50%")
        ax.text(0.02, 0.02, f"인구가중 최근접 이동시간: {weighted_mean:.1f}분\n12.5분 이내 수요: {covered:.1%}",
                transform=ax.transAxes, va="bottom", fontsize=10.5,
                bbox={"facecolor": "white", "edgecolor": "#adb5bd", "pad": 5})
    colorbar = fig.colorbar(scatter, ax=axes, shrink=0.76)
    colorbar.set_label("가장 가까운 참여 약국까지의 추정 도보시간 (분)")
    fig.suptitle("배치별 공간 접근성: 초록색일수록 가까움", x=0.02, ha="left", fontsize=18, fontweight="bold")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def random_layout_chart(benchmark: pd.DataFrame, output: Path) -> None:
    x = benchmark["layout"].to_numpy() + 1
    p_median_success = float(benchmark["p_median_success_rate"].iloc[0]) * 100
    random_success = benchmark["random_success_rate"].to_numpy() * 100
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    axes[0].scatter(x, random_success, s=62, color=COLORS["random"], zorder=3, label="무작위 배치")
    axes[0].axhline(p_median_success, color=COLORS["p_median"], linestyle="--", linewidth=2, label="p-median 기준")
    axes[0].set_xticks(x, [f"R{value}" for value in x])
    axes[0].set_ylabel("구매성공률 (%)")
    axes[0].set_title("A. 무작위 배치 10개의 구매성공률", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, loc="lower left")
    axes[0].grid(axis="y", color="#dee2e6", linewidth=0.7)
    axes[0].text(0.02, 0.96, f"무작위 범위: {random_success.min():.1f}% - {random_success.max():.1f}%\np-median: {p_median_success:.1f}%",
                 transform=axes[0].transAxes, va="top", fontsize=10.5,
                 bbox={"facecolor": "white", "edgecolor": "#adb5bd", "pad": 5})
    axes[1].scatter(x, benchmark["random_wasted_trips"], s=62, color=COLORS["random"], zorder=3)
    axes[1].set_xticks(x, [f"R{value}" for value in x])
    axes[1].set_ylabel("요청 1건당 헛걸음 횟수")
    axes[1].set_title("B. 무작위 배치별 헛걸음", loc="left", fontweight="bold")
    axes[1].grid(axis="y", color="#dee2e6", linewidth=0.7)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("참여율 50%, 각 무작위 배치 15회 복제", x=0.02, ha="left", fontsize=16, fontweight="bold")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def participation_curve(summary: pd.DataFrame, output: Path) -> None:
    baseline = summary.loc[np.isclose(summary["participation_rate"], 0.0)].iloc[0].copy()
    random_50 = float(summary.loc[(summary["rule"] == "random") & np.isclose(summary["participation_rate"], 0.5), "success_rate"].iloc[0] * 100)
    p_median_50 = float(summary.loc[(summary["rule"] == "p_median") & np.isclose(summary["participation_rate"], 0.5), "success_rate"].iloc[0] * 100)
    rules = [("random", COLORS["random"], "무작위"), ("p_median", COLORS["p_median"], "p-median"), ("coverage_ilp", COLORS["coverage_ilp"], "Coverage ILP")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.9), constrained_layout=True)
    for rule, color, label in rules:
        rows = summary.loc[summary["rule"] == rule].copy()
        base = baseline.copy()
        base["rule"] = rule
        rows = pd.concat([pd.DataFrame([base]), rows], ignore_index=True).drop_duplicates("participation_rate", keep="last").sort_values("participation_rate")
        rate = rows["participation_rate"] * 100
        axes[0].errorbar(rate, rows["success_rate"] * 100,
                         yerr=[(rows["success_rate"] - rows["success_rate_ci_low"]) * 100,
                               (rows["success_rate_ci_high"] - rows["success_rate"]) * 100],
                         marker="o", markersize=6, linewidth=2.2, capsize=3, color=color, label=label)
        axes[1].errorbar(rate, rows["wasted_trips_per_request"],
                         yerr=[rows["wasted_trips_per_request"] - rows["wasted_trips_per_request_ci_low"],
                               rows["wasted_trips_per_request_ci_high"] - rows["wasted_trips_per_request"]],
                         marker="o", markersize=6, linewidth=2.2, capsize=3, color=color, label=label)
    axes[0].annotate(f"배치 차이 최대\n50%: {random_50 - p_median_50:.1f}%p", xy=(50, random_50), xytext=(57, p_median_50),
                     arrowprops={"arrowstyle": "->", "color": "#495057"}, fontsize=10.5, color="#343a40")
    axes[0].set_title("A. 참여율별 구매성공률 (95% 신뢰구간)", loc="left", fontweight="bold")
    axes[0].set_ylabel("구매성공률 (%)")
    axes[1].set_title("B. 참여율별 헛걸음 부담 (95% 신뢰구간)", loc="left", fontweight="bold")
    axes[1].set_ylabel("요청 1건당 헛걸음 횟수")
    for ax in axes:
        ax.set_xlabel("재고정보 공개 참여율 (%)")
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#dee2e6", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle("송파구 실제 공간 입력, 참여율과 참여 약국 배치의 결합 효과", x=0.02, ha="left", fontsize=16, fontweight="bold")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def stockout_cutoff_chart(summary: pd.DataFrame, output: Path, cutoff_min: float = 300.0) -> None:
    required = {
        "rule", "participation_rate", "replications",
        "stockout_before_cutoff_probability",
        "stockout_before_cutoff_probability_ci_low",
        "stockout_before_cutoff_probability_ci_high",
    }
    if not required.issubset(summary.columns):
        raise ValueError("Stockout summary is missing the cutoff stockout probability and confidence interval columns.")
    focus = summary.loc[np.isclose(summary["participation_rate"], 0.5)].copy()
    baseline = summary.loc[np.isclose(summary["participation_rate"], 0.0)].copy()
    full = summary.loc[np.isclose(summary["participation_rate"], 1.0)].copy()
    if not baseline.empty:
        focus = pd.concat([baseline.iloc[:1], focus], ignore_index=True)
    if not full.empty:
        focus = pd.concat([focus, full.iloc[:1]], ignore_index=True)
    order = ["no_information", "random", "p_median", "coverage_ilp"]
    focus["rank"] = focus["rule"].map({name: index for index, name in enumerate(order)})
    focus.loc[np.isclose(focus["participation_rate"], 1.0), "rank"] = len(order)
    focus = focus.sort_values("rank")
    labels = {
        "no_information": "정보 없음\n(0%)",
        "random": "무작위\n(50%)",
        "p_median": "p-median\n(50%)",
        "coverage_ilp": "12.5분 커버리지 ILP\n(50%)",
    }
    x = np.arange(len(focus))
    colors = ["#6c757d" if rule == "no_information" else COLORS.get(rule, COLORS["selected"]) for rule in focus.rule]
    fig, ax = plt.subplots(figsize=(11.5, 5.8), constrained_layout=True)
    ax.bar(x, focus["stockout_before_cutoff_probability"] * 100, color=colors, width=0.64)
    ax.errorbar(
        x,
        focus["stockout_before_cutoff_probability"] * 100,
        yerr=[
            (focus["stockout_before_cutoff_probability"] - focus["stockout_before_cutoff_probability_ci_low"]) * 100,
            (focus["stockout_before_cutoff_probability_ci_high"] - focus["stockout_before_cutoff_probability"]) * 100,
        ],
        fmt="none", color="#343a40", capsize=4,
    )
    cutoff_clock = 9 + cutoff_min / 60
    ax.set_title(f"영업 {cutoff_min:.0f}분 후 ({cutoff_clock:.0f}:00) 이전 품절확률, 95% 신뢰구간", loc="left", fontweight="bold")
    ax.set_ylabel("약국-일 품절확률 (%)")
    tick_labels = [
        "전체 약국\n(100%)" if np.isclose(rate, 1.0) else labels.get(rule, rule)
        for rule, rate in zip(focus.rule, focus.participation_rate, strict=True)
    ]
    ax.set_xticks(x, tick_labels)
    ax.grid(axis="y", color="#dee2e6", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.01, 0.02, "단위: 하루의 한 약국이 오전 9시 개점 후 오후 2시까지 재고가 소진될 확률", transform=ax.transAxes,
            va="bottom", fontsize=10.5, bbox={"facecolor": "white", "edgecolor": "#adb5bd", "pad": 5})
    fig.suptitle(f"송파구 실제 공간 입력, 최대 {int(focus['replications'].max())}회 복제", x=0.02, ha="left", fontsize=16, fontweight="bold")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def demand_intensity_chart(summary: pd.DataFrame, output: Path, district: str = "송파구") -> None:
    required = {"rule", "weekly_purchase_propensity", "success_rate", "wasted_trips_per_request"}
    if not required.issubset(summary.columns):
        raise ValueError("Demand sensitivity summary is missing required columns.")
    labels = {"random": "무작위", "p_median": "p-median", "top_demand": "수요 우선"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.9), constrained_layout=True)
    for rule in summary["rule"].drop_duplicates():
        rows = summary.loc[summary["rule"] == rule].sort_values("weekly_purchase_propensity")
        color = COLORS.get(rule, COLORS["selected"])
        x = rows["weekly_purchase_propensity"]
        axes[0].errorbar(
            x, rows["success_rate"] * 100,
            yerr=[(rows["success_rate"] - rows["success_rate_ci_low"]) * 100,
                  (rows["success_rate_ci_high"] - rows["success_rate"]) * 100],
            marker="o", markersize=6, linewidth=2.2, capsize=3, color=color, label=labels.get(rule, rule),
        )
        axes[1].errorbar(
            x, rows["wasted_trips_per_request"],
            yerr=[rows["wasted_trips_per_request"] - rows["wasted_trips_per_request_ci_low"],
                  rows["wasted_trips_per_request_ci_high"] - rows["wasted_trips_per_request"]],
            marker="o", markersize=6, linewidth=2.2, capsize=3, color=color, label=labels.get(rule, rule),
        )
    axes[0].set_title("A. 수요 강도별 구매성공률 (95% 신뢰구간)", loc="left", fontweight="bold")
    axes[0].set_ylabel("구매성공률 (%)")
    axes[1].set_title("B. 수요 강도별 헛걸음 부담 (95% 신뢰구간)", loc="left", fontweight="bold")
    axes[1].set_ylabel("요청 1건당 헛걸음 횟수")
    for ax in axes:
        ax.set_xlabel("주간 구매수요 성향 (lambda 비례값)")
        ax.grid(axis="y", color="#dee2e6", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    rate = float(summary["participation_rate"].iloc[0]) * 100
    fig.suptitle(f"{district} 수요 강도 민감도: 참여율 {rate:.0f}%, 약국·재고·배치 고정", x=0.02, ha="left", fontsize=16, fontweight="bold")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def interactive_map_html(zones: pd.DataFrame, pharmacies: pd.DataFrame, layouts: pd.DataFrame, summary: pd.DataFrame, output: Path) -> None:
    rules = ("random", "p_median", "coverage_ilp")
    selections = {rule: sorted(_selection(layouts, rule)) for rule in rules}
    pharmacy_records = pharmacies[["pharmacy_name", "address", "latitude", "longitude"]].round(6).to_dict(orient="records")
    stats = summary.loc[
        np.isclose(summary.participation_rate, 0.5) & summary.rule.isin(rules),
        ["rule", "success_rate", "wasted_trips_per_request", "replications"],
    ]
    stat_records = stats.round(4).to_dict(orient="records")
    all_rows = summary.loc[np.isclose(summary.participation_rate, 1.0)]
    if all_rows.empty:
        raise ValueError("The interactive map requires a 100% participation result.")
    all_stats = all_rows.iloc[0]
    stat_records.append({
        "rule": "all",
        "success_rate": round(float(all_stats.success_rate), 4),
        "wasted_trips_per_request": round(float(all_stats.wasted_trips_per_request), 4),
        "replications": int(all_stats.replications),
    })
    travel = haversine_minutes(zones, pharmacies, speed_kmh=4.0, detour=1.3)
    access_records = []
    for rule, selected in {**selections, "all": list(range(len(pharmacies)))}.items():
        nearest = travel[:, selected].min(axis=1)
        access_records.append({
            "rule": rule,
            "mean_access_min": round(float(np.average(nearest, weights=zones.population)), 2),
            "coverage": round(float(np.average(nearest <= 12.5, weights=zones.population)), 4),
        })
    center = [float(zones.latitude.mean()), float(zones.longitude.mean())]
    html = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MATRIX 공간 시뮬레이션 지도</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
  <style>
    body {{ margin: 0; font-family: "Malgun Gothic", Arial, sans-serif; color: #1f2933; background: #f7f9fa; }}
    header {{ height: 68px; box-sizing: border-box; padding: 13px 22px; background: white; border-bottom: 1px solid #d8e2dc; display: flex; align-items: center; justify-content: space-between; }}
    h1 {{ font-size: 18px; margin: 0; }} header p {{ margin: 2px 0 0; font-size: 12px; color: #627d98; }}
    .control {{ display: flex; align-items: center; gap: 9px; font-size: 13px; }} select {{ border: 1px solid #9fb3c8; border-radius: 4px; padding: 7px 9px; background: white; font: inherit; }}
    #map {{ height: calc(100vh - 68px); min-height: 560px; }} #map img {{ max-width: none !important; }} .map-note {{ background: rgba(255,255,255,.96); border: 1px solid #cbd5e1; padding: 11px 13px; font-size: 12px; line-height: 1.6; max-width: 260px; }}
    .legend-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; }}
  </style>
</head>
<body>
  <header><div><h1>MATRIX: 공공물자 재고정보 공개 참여 약국의 공간 배치 비교</h1><p>마스크 배급을 대표 사례로 분석 · 송파구 실제 약국 {len(pharmacies)}개 · 생활인구 수요지 {len(zones)}개 · DES 30회 복제평균</p></div><div class="control"><label for="scenario">배치 시나리오</label><select id="scenario"><option value="random">무작위, 참여율 50%</option><option value="p_median">p-median, 참여율 50%</option><option value="coverage_ilp">Coverage ILP, 참여율 50%</option><option value="all">전체 참여, 참여율 100%</option></select></div></header>
  <div id="map"></div>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
  <script>
    const pharmacies = {json.dumps(pharmacy_records, ensure_ascii=False)};
    const selections = {json.dumps(selections)};
    const statistics = {json.dumps(stat_records, ensure_ascii=False)};
    const accessibility = {json.dumps(access_records, ensure_ascii=False)};
    const colors = {{ random: '#e76f51', p_median: '#5e60ce', coverage_ilp: '#2a9d8f', all: '#2563eb' }};
    const descriptions = {{
      random: '현실적인 자발적 참여 기준선',
      p_median: '인구가중 최근접 이동시간 최소화',
      coverage_ilp: '12.5분 이내 인구 커버리지 최대화',
      all: '모든 약국 참여: 최적화가 아닌 상한 기준'
    }};
    const map = L.map('map', {{ zoomControl: true }}).setView({json.dumps(center)}, 13);
    L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{ maxZoom: 19, attribution: '&copy; OpenStreetMap contributors' }}).addTo(map);
    const pharmacyLayer = L.layerGroup().addTo(map);
    function renderScenario(rule) {{
      pharmacyLayer.clearLayers(); const selected = new Set(rule === 'all' ? pharmacies.map((_, i) => i) : selections[rule]);
      pharmacies.forEach((p, i) => {{ const participating = selected.has(i); const fill = participating ? colors[rule] : '#64748b'; const marker = L.circleMarker([p.latitude, p.longitude], {{ radius: participating ? 6.2 : 4.2, color: participating ? '#ffffff' : '#475569', fillColor: fill, fillOpacity: participating ? .98 : .88, opacity: 1, weight: participating ? 1.6 : 1.0 }}); marker.bindPopup(`<b>${{p.pharmacy_name}}</b><br>${{p.address}}<br>재고정보 공개: ${{participating ? '참여' : '비참여'}}`); marker.addTo(pharmacyLayer); }});
      const stat = statistics.find(row => row.rule === rule);
      const access = accessibility.find(row => row.rule === rule);
      noteBox.innerHTML = `<b>${{descriptions[rule]}}</b><br><span class="legend-dot" style="background:${{colors[rule]}}"></span>참여 약국 ${{selected.size}}개<br><span class="legend-dot" style="background:#64748b"></span>비참여 약국 ${{pharmacies.length - selected.size}}개${{access ? `<hr>인구가중 최근접 접근: ${{access.mean_access_min.toFixed(2)}}분<br>12.5분 이내 인구: ${{(access.coverage * 100).toFixed(1)}}%` : ''}}${{stat ? `<hr>구매성공률: ${{(stat.success_rate * 100).toFixed(1)}}%<br>헛걸음: ${{stat.wasted_trips_per_request.toFixed(2)}}회/요청<br><small>DES ${{stat.replications}}회 복제평균</small>` : ''}}<hr>현재 수치는 마스크 대표 시나리오입니다.<br>다른 공공물자는 수요·공급 재보정이 필요합니다.<br>생활인구 수요지는 지도에 표시하지 않습니다.<br>배경지도: OpenStreetMap`;
    }}
    let noteBox; const note = L.control({{position: 'bottomleft'}}); note.onAdd = () => {{ noteBox = L.DomUtil.create('div', 'map-note'); return noteBox; }}; note.addTo(map);
    document.getElementById('scenario').addEventListener('change', event => renderScenario(event.target.value)); renderScenario('random');
  </script>
</body>
</html>"""
    output.write_text(html, encoding="utf-8")


def main() -> None:
    args = _parser().parse_args()
    _configure_matplotlib()
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.demand_only:
        if not args.demand_sensitivity:
            raise ValueError("--demand-only requires --demand-sensitivity.")
        demand_intensity_chart(pd.read_csv(args.demand_sensitivity), output_dir / args.demand_output, args.demand_title)
        print(f"Demand-sensitivity visualization complete: {output_dir / args.demand_output}")
        return
    if args.stockout_only:
        if not args.stockout_summary:
            raise ValueError("--stockout-only requires at least one --stockout-summary CSV.")
        summaries = pd.concat([pd.read_csv(path) for path in args.stockout_summary], ignore_index=True)
        stockout_cutoff_chart(summaries, output_dir / "10_오후2시_품절확률.png")
        print(f"Cutoff-stockout visualization complete: {output_dir / '10_오후2시_품절확률.png'}")
        return
    zones, pharmacies, layouts, summary = _load_inputs(Path(args.data_dir), Path(args.result_dir), args.district)
    if args.supplemental_summary:
        supplemental = pd.read_csv(args.supplemental_summary)
        summary = pd.concat([summary, supplemental], ignore_index=True)
    spatial_inputs_map(zones, pharmacies, output_dir / "01_공간입력_분포.png")
    participant_layout_map(zones, pharmacies, layouts, output_dir / "02_참여약국_배치비교.png")
    outcome_chart(summary, output_dir / "03_주요결과_비교.png")
    service_access_map(zones, pharmacies, layouts, output_dir / "04_공간접근성_비교.png")
    benchmark_path = Path(args.layout_benchmark) if args.layout_benchmark else Path(args.result_dir) / "random_layout_benchmark.csv"
    if benchmark_path.exists():
        random_layout_chart(pd.read_csv(benchmark_path), output_dir / "05_무작위_레이아웃_강건성.png")
    participation_curve(summary, output_dir / "06_참여율_곡선.png")
    if args.demand_sensitivity:
        demand_intensity_chart(pd.read_csv(args.demand_sensitivity), output_dir / args.demand_output, args.demand_title)
    interactive_map_html(zones, pharmacies, layouts, summary, output_dir / "interactive_map.html")
    print(f"Visualization complete: {output_dir}")


if __name__ == "__main__":
    main()
