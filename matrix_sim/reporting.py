from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import SimulationConfig


def write_manifest(
    output_dir: Path,
    config: SimulationConfig,
    dataset_source: str,
    command: str,
    travel_source: str,
    input_provenance: dict | None = None,
) -> None:
    payload = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_source": dataset_source,
        "command": command,
        "travel_source": travel_source,
        "input_provenance": input_provenance or {},
        "config": config.__dict__,
        "model_version": "matrix_sim 0.1.0",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_final_report(output_dir: Path, summary: pd.DataFrame, dataset_source: str) -> Path:
    best_success = summary.loc[summary["success_rate"].idxmax()]
    best_cost = summary.loc[summary["total_cost"].idxmin()]
    evidence_note = (
        "**주의: 이 파일은 개발 검증용 데모 데이터 결과다. 실제 약국·수요지 좌표 CSV로 재실행한 뒤에만 발표 결과로 인용한다.**"
        if dataset_source == "demo"
        else "실제 입력 자료로 실행한 결과다. 입력 시점과 공간자료의 한계는 4장에 함께 명시한다."
    )
    content = f"""# 최종보고서 초안

{evidence_note}

## 1장. 연구 배경과 질문

본 연구는 재고가 제한된 공공 재난물자를 여러 약국이 배포할 때, 실시간 재고정보 공개의 참여율과 참여 약국의 위치가 서비스 성과에 미치는 영향을 분석한다. 중심 질문은 참여율과 공간적 배치가 구매성공, 헛걸음, 이동·대기시간, 재고부하, 비용을 어떻게 바꾸는가이다.

## 2장. 모델과 자료

수요지에서 발생한 고객은 약국 네트워크를 선택·방문하며, 약국은 FCFS 서버와 유한 재고를 가진다. 참여 약국만 갱신지연이 있는 재고정보를 공개한다. 앱 이용자는 공개 재고와 이동시간을 바탕으로 선택하고, 품절이면 제한된 횟수만큼 재탐색한다. 일반 약국 고객도 동일 서버를 점유한다.

## 3장. 실험 설계

참여율별로 참여 약국 수를 정확히 동일하게 맞춘 뒤, 무작위·수요우선·p-median 배치를 비교한다. 각 결과는 독립 복제의 평균과 95% 신뢰구간으로 제시한다. p-median은 동적 품절의 최적해가 아니라 정적 배치 후보이며, 최종 평가는 DES가 수행한다.

## 4장. 결과 요약

가장 높은 구매성공률은 `{best_success['rule']}` / 참여율 {best_success['participation_rate']:.0%}에서 {best_success['success_rate']:.3f}였다.
가장 낮은 모델 비용은 `{best_cost['rule']}` / 참여율 {best_cost['participation_rate']:.0%}에서 {best_cost['total_cost']:,.0f}원이었다.

| 배치 | 참여율 | 성공률 | 95% CI | 인당 헛걸음 | 평균 이동(분) | 판매량 지니 |
|---|---:|---:|---|---:|---:|---:|
"""
    for _, row in summary.iterrows():
        content += (
            f"| {row['rule']} | {row['participation_rate']:.0%} | {row['success_rate']:.3f} | "
            f"[{row['success_rate_ci_low']:.3f}, {row['success_rate_ci_high']:.3f}] | "
            f"{row['wasted_trips_per_request']:.3f} | {row['mean_travel_min']:.2f} | {row['sales_gini']:.3f} |\n"
        )
    content += """

## 5장. 결론과 제언

재고정보 공개의 효과는 단순히 참여율이 높을수록 커진다고 가정할 수 없다. 공개정보가 고객 선택과 재고부하를 바꾸기 때문에, 동일 참여율에서도 참여 약국의 배치와 앱 이용률에 따라 성과가 달라질 수 있다. 따라서 운영자는 참여율 목표만 정하는 대신, 무작위 참여 기준선과 정적 접근성 최적화 배치를 함께 비교하고, 앱 이용률·정보지연·수요오차 민감도 분석을 거쳐 배치 정책을 선택해야 한다.

본 연구의 한계는 도보시간 근사, 수요·서비스 분포 가정, 정보 갱신 규칙의 단순화에 있다. 중구·중랑구 분석은 송파구 메인 결과의 강건성 확인으로 제시하며, 중구의 낮은 행정동-법정동 매핑 신뢰도는 별도 검증 후 사용한다.
"""
    path = output_dir / "최종보고서_초안.md"
    path.write_text(content, encoding="utf-8")
    return path
