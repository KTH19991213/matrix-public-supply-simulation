from __future__ import annotations

"""Create a compact cross-district robustness figure from completed sweeps."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCENARIOS = [
    ("no_information", 0.0, "정보 없음\n0%", "#6c757d"),
    ("p_median", 0.5, "p-median\n50%", "#5e60ce"),
    ("random", 0.5, "무작위\n50%", "#e76f51"),
    ("random", 1.0, "전체 참여\n100%", "#2a9d8f"),
]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a three-district robustness figure.")
    parser.add_argument("--songpa", required=True, help="Songpa main_sweep_summary.csv")
    parser.add_argument("--jung", required=True, help="Jung main_sweep_summary.csv")
    parser.add_argument("--jungnang", required=True, help="Jungnang main_sweep_summary.csv")
    parser.add_argument("--out", default="visuals_final/08_3개구_강건성.png")
    return parser


def _scenario_rows(path: str, district: str) -> pd.DataFrame:
    source = pd.read_csv(path)
    rows = []
    for order, (rule, rate, label, color) in enumerate(SCENARIOS):
        selected = source.loc[(source["rule"] == rule) & np.isclose(source["participation_rate"], rate)]
        if selected.empty:
            raise ValueError(f"Missing {rule} at {rate:.0%} in {path}")
        row = selected.iloc[0].copy()
        row["district"] = district
        row["order"] = order
        row["label"] = label
        row["color"] = color
        rows.append(row)
    return pd.DataFrame(rows)


def robustness_chart(songpa: str, jung: str, jungnang: str, output: Path) -> pd.DataFrame:
    data = pd.concat(
        [
            _scenario_rows(songpa, "송파구"),
            _scenario_rows(jung, "중구"),
            _scenario_rows(jungnang, "중랑구"),
        ],
        ignore_index=True,
    )
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    districts = ["송파구", "중구", "중랑구"]
    x = np.arange(len(SCENARIOS))
    for district in districts:
        rows = data.loc[data["district"] == district].sort_values("order")
        axes[0].errorbar(
            x, rows["success_rate"] * 100,
            yerr=[(rows["success_rate"] - rows["success_rate_ci_low"]) * 100,
                  (rows["success_rate_ci_high"] - rows["success_rate"]) * 100],
            marker="o", markersize=6, linewidth=2.1, capsize=3, label=district,
        )
        axes[1].plot(x, rows["wasted_trips_per_request"], marker="o", markersize=6, linewidth=2.1, label=district)
    labels = [item[2] for item in SCENARIOS]
    axes[0].set_title("A. 구매성공률 (95% 신뢰구간)", loc="left", fontweight="bold")
    axes[0].set_ylabel("구매성공률 (%)")
    axes[1].set_title("B. 요청 1건당 헛걸음", loc="left", fontweight="bold")
    axes[1].set_ylabel("헛걸음 횟수")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", color="#dee2e6", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle("3개 구 기본 강건성: 참여율과 참여 약국 배치의 방향성", x=0.02, ha="left", fontsize=17, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return data


def main() -> None:
    args = _parser().parse_args()
    output = Path(args.out)
    data = robustness_chart(args.songpa, args.jung, args.jungnang, output)
    data.to_csv(output.with_suffix(".csv"), index=False)
    print(f"Robustness figure complete: {output}")


if __name__ == "__main__":
    main()
