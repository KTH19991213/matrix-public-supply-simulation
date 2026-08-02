# MATRIX Public-Supply Pharmacy Simulation

> 실시간 재고정보 공개 참여율과 약국 배치가 비상물자 구매성과에 미치는 영향

**Live dashboard:** <https://kth19991213.github.io/matrix-public-supply-simulation/>

TEAM 애국(김태환, 신상철)의 서울시 약국 네트워크 기반 이산사건 시뮬레이션 프로젝트입니다. 마스크 배급을 대표 사례로 사용해 재고정보 공개 참여율과 참여 약국의 공간적 배치가 구매성공률과 헛걸음에 미치는 영향을 분석합니다.

## Research Question

재고정보 공개 참여율과 참여 약국의 위치가 구매성공률과 헛걸음에 어떤 영향을 주는가?

- 본 분석: 송파구 실제 약국 416곳, 공식 250m 생활인구 수요지 527곳
- 강건성 분석: 중구와 중랑구
- 참여율: 0%, 25%, 50%, 75%, 100%
- 배치규칙: Random, p-median, Coverage ILP
- 평가: 시나리오별 DES 30회 복제와 공통난수 대응 비교

## Main Findings

- 전체 정보공개 참여가 0%에서 100%로 증가할 때 구매성공률은 49.41%에서 62.73%로 상승했습니다.
- 요청당 헛걸음은 1.72회에서 1.18회로 31.4% 감소했습니다.
- 부분 참여에서는 참여율뿐 아니라 어느 약국이 참여하는지가 중요했습니다.
- p-median은 정적 접근시간을 줄였지만 일부 구간에서 Random보다 동적 구매성공률이 낮았습니다.
- 이 결과는 접근성 최적화와 동적 재고성과를 구분해야 함을 보여줍니다.

## Interactive Views

- **Pharmacy placement:** Random, p-median, Coverage ILP와 전체 참여 시나리오를 지도에서 비교합니다.
- **Customer movement replay:** Random 50% 대표 1회 실행의 고객 이동, 구매성공, 재고부족과 재탐색을 재생합니다.

고객 이동 화면은 작동 원리 설명용 표본이며 연구 결론은 30회 복제실험을 사용합니다.

## Data

- 건강보험심사평가원 전국 병의원 및 약국 현황(2026년 6월)
- 서울시 공식 250m 생활인구 격자
- 실제 약국 좌표와 공식 생활인구 수요지를 사용하며 임의 공간좌표는 사용하지 않습니다.

세부 출처와 파일 해시는 [`data/raw/data_provenance.json`](data/raw/data_provenance.json)에 기록되어 있습니다.

## Methods

- 수요 도착: 생활인구 비례 포아송 도착과정
- 동적 평가: discrete-event simulation
- 공간 선택: p-median과 maximum-coverage integer linear programming
- 주요 지표: 구매성공률, 요청당 헛걸음, 이동시간, 품절 관련 지표, 판매량 Gini

## Reproduce

Python 3.11 이상을 권장합니다.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m matrix_sim.run verify --data-dir data/raw --district 송파구 --params params.yaml
```

최종 30회 집계 결과는 [`results/final`](results/final)에 포함되어 있습니다.

## Repository Structure

```text
matrix_sim/       simulation, optimization, and analysis code
data/raw/         public spatial inputs and provenance
results/final/    authoritative 30-replication results
tests/            model invariant tests
docs/             GitHub Pages site and interactive dashboards
research_notes/   model scope, data construction, and interpretation notes
```

## Model Boundary

약국 위치와 생활인구는 실제 자료입니다. 포아송 수요, 공급량, 1인 구매한도, 앱 이용률, 정보지연, 재탐색 한도와 거리 보정계수는 시나리오 가정입니다. 다른 공공물자에 적용하려면 품목별 수요와 공급 파라미터를 다시 보정해야 합니다.

지도는 Leaflet과 OpenStreetMap을 사용하며 각 서비스의 이용조건과 출처표기를 따릅니다.
