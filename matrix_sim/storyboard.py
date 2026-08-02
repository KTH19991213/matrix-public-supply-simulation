from __future__ import annotations

"""Create an explanatory, trace-based replay of one DES replication."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import load_dataset, load_travel_minutes
from .engine import run_trace
from .selection import choose_participants


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create an explanatory customer replay from one MATRIX DES replication.")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--district", default="송파구")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--rule", choices=["random", "top_demand", "p_median", "coverage_ilp"], default="random")
    parser.add_argument("--rate", type=float, default=0.5)
    parser.add_argument("--trace-target", type=int, default=160)
    parser.add_argument("--out", default="visuals_final/storyboard")
    return parser


def _as_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    clean = frame.astype(object).where(pd.notna(frame), None)
    return clean.to_dict(orient="records")


def _html(
    pharmacies: pd.DataFrame,
    participants: set[int],
    trace: pd.DataFrame,
    metric: dict[str, float | int],
    scenario: dict[str, object],
    output: Path,
) -> None:
    pharmacy_rows = []
    for index, row in pharmacies.reset_index(drop=True).iterrows():
        pharmacy_rows.append({
            "name": str(row.get("pharmacy_name", row["pharmacy_id"])),
            "address": str(row.get("address", "")),
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "participates": index in participants,
        })
    trace_rows = _as_records(trace)
    center = [float(pharmacies.latitude.mean()), float(pharmacies.longitude.mean())]
    summary = {
        "requests": int(metric["requests"]),
        "success_rate": round(float(metric["success_rate"]), 4),
        "wasted": round(float(metric["wasted_trips_per_request"]), 3),
        "traced_customers": int(trace.customer_id.nunique()) if not trace.empty else 0,
        **scenario,
    }
    rule_labels = {
        "random": "무작위",
        "top_demand": "수요 우선",
        "p_median": "p-median",
        "coverage_ilp": "Coverage ILP",
    }
    scenario_label = f"{rule_labels.get(str(scenario['rule']), scenario['rule'])}, 참여율 {float(scenario['participation_rate']):.0%}"
    page = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MATRIX 고객 이동 재생</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
  <style>
    :root {{ color: #1f2933; font-family: "Malgun Gothic", Arial, sans-serif; }}
    body {{ margin: 0; background: #f7f9fa; }}
    header {{ min-height: 74px; padding: 13px 24px; box-sizing: border-box; display: flex; justify-content: space-between; align-items: center; gap: 18px; background: #fff; border-bottom: 1px solid #d9e2ec; }}
    h1 {{ margin: 0; font-size: 19px; }} header p {{ margin: 3px 0 0; font-size: 12px; color: #627d98; }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: flex-end; gap: 8px; font-size: 13px; }}
    button, select {{ min-height: 32px; border: 1px solid #9fb3c8; border-radius: 4px; padding: 5px 9px; background: white; font: inherit; }}
    button {{ cursor: pointer; background: #0b7285; border-color: #0b7285; color: white; }} button:hover {{ background: #087f8c; }}
    main {{ display: grid; grid-template-columns: minmax(0, 1fr) 290px; height: calc(100vh - 74px); min-height: 600px; }}
    #map {{ min-width: 0; }} #map img {{ max-width: none !important; }}
    aside {{ overflow-y: auto; padding: 16px; background: #fff; border-left: 1px solid #d9e2ec; }}
    .status {{ margin-bottom: 14px; padding: 12px; border: 1px solid #d9e2ec; border-radius: 6px; background: #f8fafc; }}
    .status b {{ display: block; font-size: 13px; margin-bottom: 6px; }} .status span {{ display: block; font-size: 12px; line-height: 1.65; }}
    .event {{ padding: 9px 0; border-bottom: 1px solid #e9eef3; font-size: 12px; line-height: 1.45; }}
    .event.purchase {{ color: #18794e; }} .event.stockout {{ color: #c92a2a; }}
    .agent-marker {{ width: 24px; height: 24px; background: transparent; border: 0; }}
    .agent-marker svg {{ display: block; width: 24px; height: 24px; overflow: visible; filter: drop-shadow(0 1px 2px rgba(15,23,42,.55)); }}
    .agent-marker.app {{ color: #6f42c1; }} .agent-marker.standard {{ color: #0077b6; }}
    .legend {{ background: rgba(255,255,255,.96); padding: 10px 12px; border: 1px solid #cbd5e1; font-size: 12px; line-height: 1.65; }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; }}
    @media (max-width: 860px) {{ header {{ align-items: flex-start; flex-direction: column; }} main {{ grid-template-columns: 1fr; height: auto; }} #map {{ height: 68vh; }} aside {{ border-left: 0; border-top: 1px solid #d9e2ec; }} }}
  </style>
</head>
<body>
  <header>
    <div><h1>MATRIX 공공물자 고객 이동 재생: {scenario_label}</h1><p>마스크 배급 대표 사례의 DES 1회 표본 재생입니다. 통계적 결론은 30회 복제실험 결과를 사용합니다.</p></div>
    <div class="controls"><label>운영일 <select id="day"></select></label><label>시간 <input id="minute" type="range" min="0" max="479" value="285"></label><span id="clock"></span><button id="play">재생</button><button id="reset">처음</button></div>
  </header>
  <main><div id="map"></div><aside><div id="summary" class="status"></div><div class="status"><b>이번 장면 읽기</b><span>보라색 사람: 앱 이용자</span><span>파란색 사람: 앱 미이용자</span><span>초록 테두리: 최근 30분 구매 성공</span><span>빨간 테두리: 최근 30분 구매분 재고 부족</span><span>테두리는 30분 후 사라지며 재입고를 뜻하지 않습니다.</span></div><div class="status"><b>해석 범위</b><span>현재 대상 물자는 마스크이며, 공공물자 배급의 대표 사례로 사용합니다.</span><span>다른 물자에는 수요율·공급량·구매한도·서비스시간의 재보정이 필요합니다.</span><span>고객 이동선은 사건 사이의 설명용 직선 재생입니다.</span><span>표시 재고는 추적된 방문 직후 실제 모형 재고이며, 모든 시점의 연속 재고판은 아닙니다.</span></div><b style="font-size:13px">최근 사건</b><div id="events"></div></aside></main>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
  <script>
    const pharmacies = {json.dumps(pharmacy_rows, ensure_ascii=False)};
    const events = {json.dumps(trace_rows, ensure_ascii=False, allow_nan=False)};
    const summary = {json.dumps(summary, ensure_ascii=False)};
    const map = L.map('map').setView({json.dumps(center)}, 13);
    L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{ maxZoom: 19, attribution: '&copy; OpenStreetMap contributors' }}).addTo(map);
    const pharmacyLayer = L.layerGroup().addTo(map); const agentLayer = L.layerGroup().addTo(map); const outcomeLayer = L.layerGroup().addTo(map);
    pharmacies.forEach(p => L.circleMarker([p.latitude, p.longitude], {{ radius: p.participates ? 4.6 : 2.3, color: p.participates ? '#e76f51' : '#94a3b8', fillColor: p.participates ? '#e76f51' : '#94a3b8', fillOpacity: p.participates ? .9 : .35, weight: 0 }}).bindPopup(`<b>${{p.name}}</b><br>${{p.participates ? '재고정보 공개 참여' : '비참여'}}`).addTo(pharmacyLayer));
    const daySelect = document.getElementById('day'); const minuteSlider = document.getElementById('minute'); const clock = document.getElementById('clock'); const recent = document.getElementById('events'); const summaryBox = document.getElementById('summary');
    ['월', '화', '수', '목', '금', '토', '일'].forEach((label, index) => {{ const option = document.createElement('option'); option.value = index; option.textContent = `${{label}}요일`; daySelect.append(option); }});
    let day = 0; let minute = 285; let timer = null;
    const clockText = () => `${{daySelect.options[day].text}} ${{String(Math.floor(minute / 60) + 9).padStart(2, '0')}}:${{String(Math.floor(minute % 60)).padStart(2, '0')}}`;
    const pointOnLeg = (event, time) => {{ const fraction = Math.max(0, Math.min(1, (time - event.depart_time) / Math.max(event.event_time - event.depart_time, .1))); const startLat = event.origin_latitude ?? event.zone_latitude; const startLon = event.origin_longitude ?? event.zone_longitude; return [startLat + (event.pharmacy_latitude - startLat) * fraction, startLon + (event.pharmacy_longitude - startLon) * fraction]; }};
    function render() {{
      const absolute = day * 480 + minute; clock.textContent = clockText(); agentLayer.clearLayers(); outcomeLayer.clearLayers();
      const active = events.filter(event => Number.isFinite(event.pharmacy_latitude) && Number.isFinite(event.pharmacy_longitude) && event.depart_time <= absolute && absolute <= event.event_time);
      active.forEach(event => {{
        const position = pointOnLeg(event, absolute);
        const person = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="6.5" r="4" fill="currentColor" stroke="white" stroke-width="1.5"/><path d="M5.5 21v-4.5c0-4.1 2.7-6.5 6.5-6.5s6.5 2.4 6.5 6.5V21z" fill="currentColor" stroke="white" stroke-width="1.5" stroke-linejoin="round"/></svg>';
        const icon = L.divIcon({{ className: `agent-marker ${{event.has_app ? 'app' : 'standard'}}`, html: person, iconSize: [24,24], iconAnchor: [12,12] }});
        L.marker(position, {{ icon, interactive: false, zIndexOffset: 1000 }}).addTo(agentLayer);
      }});
      const justCompleted = events.filter(event => event.event_time <= absolute && event.event_time > absolute - 30 && Number.isFinite(event.pharmacy_latitude) && Number.isFinite(event.pharmacy_longitude));
      justCompleted.forEach(event => {{ const color = event.outcome === 'purchase' ? '#2f9e44' : '#e03131'; L.circleMarker([event.pharmacy_latitude, event.pharmacy_longitude], {{ radius: 8, color, fillColor: color, fillOpacity: .12, opacity: 1, weight: 3 }}).bindTooltip(event.outcome === 'purchase' ? '최근 30분 구매 성공' : '최근 30분 구매분 재고 부족').addTo(outcomeLayer); }});
      const completed = events.filter(event => event.event_time <= absolute); const purchases = completed.filter(event => event.outcome === 'purchase').length; const stockouts = completed.filter(event => event.outcome === 'stockout').length;
      summaryBox.innerHTML = `<b>대상 물자: 마스크 (대표 사례)</b><span>${{summary.rule_label}}, 참여율 ${{(summary.participation_rate * 100).toFixed(0)}}%</span><span>참여 약국: ${{summary.participant_count}}개</span><span>1인 구매제한: ${{summary.masks_per_person}}매 · 약국당 일일 재고: ${{summary.daily_supply}}매</span><span>앱 정보지연: ${{summary.info_staleness_min}}분 · 최대 재탐색: ${{summary.max_reroutes}}회</span><hr><b>${{clockText()}}: ${{active.length}}명 이동·방문 중</b><span>표본 고객: ${{summary.traced_customers}}명</span><span>현재까지 표본 구매성공: ${{purchases}}건</span><span>현재까지 표본 재고부족 방문: ${{stockouts}}건</span><span>전체 1회 실행: 성공률 ${{(summary.success_rate * 100).toFixed(1)}}%, 헛걸음 ${{summary.wasted.toFixed(2)}}회/요청</span>`;
      const feed = completed.slice(-7).reverse(); recent.innerHTML = feed.length ? feed.map(event => {{ const inventory = Number.isFinite(event.inventory_after) ? `<br>방문 직후 재고 ${{event.inventory_after}}매` : ''; const attempt = event.attempt > 1 ? ` · 재탐색 ${{event.attempt - 1}}회차` : ''; const weekend = event.retry ? ' · 주말 재시도' : ''; return `<div class="event ${{event.outcome}}"><b>${{event.outcome === 'purchase' ? '구매 성공' : event.outcome === 'stockout' ? '구매분 재고 부족' : '이탈'}}</b><br>${{event.pharmacy_name || '방문 가능한 약국 없음'}}<br>${{event.has_app ? '앱 이용' : '앱 미이용'}}${{attempt}}${{weekend}} · 누적 이동 ${{event.travel_total_min.toFixed(1)}}분${{inventory}}</div>`; }}).join('') : '<div class="event">아직 기록된 방문 사건이 없습니다.</div>';
    }}
    function advance() {{ minute += 3; if (minute >= 480) {{ minute = 0; day = (day + 1) % 7; daySelect.value = day; }} minuteSlider.value = minute; render(); }}
    document.getElementById('play').addEventListener('click', () => {{ if (timer) {{ clearInterval(timer); timer = null; document.getElementById('play').textContent = '재생'; }} else {{ timer = setInterval(advance, 180); document.getElementById('play').textContent = '일시정지'; }} }});
    document.getElementById('reset').addEventListener('click', () => {{ day = 0; minute = 0; daySelect.value = day; minuteSlider.value = minute; render(); }});
    daySelect.addEventListener('change', event => {{ day = Number(event.target.value); render(); }}); minuteSlider.addEventListener('input', event => {{ minute = Number(event.target.value); render(); }});
    const legend = L.control({{ position: 'bottomleft' }}); legend.onAdd = () => {{ const div = L.DomUtil.create('div', 'legend'); div.innerHTML = '<b>지도 범례</b><br><span class="dot" style="background:#e76f51"></span>재고정보 공개 참여 약국<br><span class="dot" style="background:#94a3b8"></span>비참여 약국<br><span class="dot" style="background:#6f42c1"></span>앱 이용 고객<br><span class="dot" style="background:#0077b6"></span>앱 미이용 고객'; return div; }}; legend.addTo(map);
    render();
  </script>
</body>
</html>"""
    output.write_text(page, encoding="utf-8")


def main() -> None:
    args = _parser().parse_args()
    if not 0 < args.rate <= 1:
        raise ValueError("--rate must be in (0, 1].")
    dataset = load_dataset(args.data_dir, args.district)
    config = load_config(args.params)
    travel, source = load_travel_minutes(dataset.zones, dataset.pharmacies, config.walk_speed_kmh, config.detour_factor, config.walk_time_matrix_path)
    selection = choose_participants(dataset.pharmacies, dataset.zones, travel, args.rate, args.rule, config.seed, config.candidate_pharmacies, config.coverage_walk_minutes)
    metric, trace = run_trace(dataset.zones, dataset.pharmacies, travel, selection, config, args.trace_target)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    trace.to_csv(output_dir / "customer_trace.csv", index=False, encoding="utf-8-sig")
    rule_labels = {"random": "무작위", "top_demand": "수요 우선", "p_median": "p-median", "coverage_ilp": "Coverage ILP"}
    scenario = {
        "rule": selection.rule,
        "rule_label": rule_labels.get(selection.rule, selection.rule),
        "participation_rate": selection.participation_rate,
        "participant_count": len(selection.participant_indices),
        "daily_supply": config.daily_supply_per_pharmacy,
        "masks_per_person": config.masks_per_person,
        "max_reroutes": config.max_reroutes,
        "info_staleness_min": config.info_staleness_min,
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps({"metric": metric.to_dict(), "travel_source": source, **scenario}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _html(dataset.pharmacies, set(selection.participant_indices), trace, metric.to_dict(), scenario, output_dir / "storyboard.html")
    print(f"Storyboard complete: {output_dir} ({trace.customer_id.nunique()} sampled customers, {len(trace)} trace events)")


if __name__ == "__main__":
    main()
