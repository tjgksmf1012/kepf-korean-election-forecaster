# KEPF — Korean Election Poll Forecaster

한국 선거 여론조사를 베이지안 동적 모델로 통합하는 재현 가능한 프레임워크.

- 설계(north-star): [docs/superpowers/specs/2026-06-15-korean-election-forecaster-design.md](docs/superpowers/specs/2026-06-15-korean-election-forecaster-design.md)
- SP1 계획: [docs/superpowers/plans/2026-06-15-sp1-data-foundation.md](docs/superpowers/plans/2026-06-15-sp1-data-foundation.md)

## SP1: 데이터 기반 (현재)

NESDC 등록 여론조사 + NEC 개표결과를 검증된 tidy 데이터셋으로 변환.

- `kepf/data/parsers.py` — 조사일자 / 조사방법(mode-mix) / MoE·숫자 파서
- `kepf/data/entities.py` — 기관명 정규화(entity resolution)
- `kepf/data/schema.py` — pydantic 캐논 스키마(PollObs, ElectionResult)
- `kepf/data/nesdc.py` — NESDC 엑셀 → tidy long 리더/로더
- `kepf/data/qa.py` — 조사별 지지율 합계 검증
- `kepf/data/nec.py` — NEC 개표결과 로더
- `kepf/data/build.py` — 원자료 → `data_processed/party_support.parquet`

### 셋업

Python 3.12 권장(3.14는 일부 과학 패키지 wheel 미제공). uv 사용 예:

```powershell
uv venv .venv --python 3.12
uv pip install -p .venv/Scripts/python.exe -e ".[dev]"
```

### 대시보드 실행 (실사용)

```powershell
.venv/Scripts/python.exe -m kepf.app.precompute          # 1) 베이지안 적합 → 캐시
.venv/Scripts/python.exe -m experiments.backtest_2025    # 2) (선택) 선거예측 패널 캐시
.venv/Scripts/python.exe -m streamlit run kepf/app/dashboard.py   # 3) 대시보드
```
대시보드 탭: 현황·헤드투헤드(진짜 사후확률)·시나리오 / 추세 / 선거예측 / 편향·기관.

### 아무 선거든 예측 (대선·광역단체장·교육감…)

후보 폴 CSV(`date, pollster, <후보1>, <후보2>, …`)만 있으면:

```powershell
.venv/Scripts/python.exe -m kepf.app.forecast `
  --csv data_raw/candidate/2025_pre_polls.csv --date 2025-06-03 --cands 이재명 김문수 이준석
# → 후보별 예측 득표 + 승리확률 + 1위. 지방선거는 레이스마다 실행(또는 forecast_local_election).
```

### 데이터 갱신 (원커맨드)

새 NESDC 파일([주차별 게시판](https://www.nesdc.go.kr/portal/bbs/B0000025/list.do?menuNo=200500)의 정당지지도)을
`data_raw/nesdc/party_support_2023-10-30.xlsx` 로 덮어쓴 뒤:

```powershell
.venv/Scripts/python.exe -m kepf.app.update   # 정규화 → 적합 → 백테스트 일괄
```

### 테스트

```powershell
.venv/Scripts/python.exe -m pytest -q   # 60 tests
```

## 로드맵

| SP | 내용 | 상태 |
|----|------|------|
| SP1 | 데이터 기반(NESDC 정규화·스키마·QA) | ✅ 완료 |
| SP2 | 베이지안 동적 모델 (정적→동적→ragged→출생마스킹) | ✅ 완료 |
| SP3 | 보정 검증(held-out 커버리지) + mode model-comparison | ✅ 완료 |
| SP4 | 캐시 기반 대시보드 (`kepf/app/`) | ✅ 완료 |
| SP5 | 논문 초안([docs/paper/draft.md](docs/paper/draft.md)) | 🚧 작성 중 |
| — | 2025 대선 선거결과 백테스트 | ✅ MAE 1.03pp (출구조사 1.61·원시폴 2.06보다 정확) |
| — | 2018 지방선거 광역단체장 백테스트 | ✅ 13/13 승자 적중 |
| — | 단일화 전이(④) | ✅ 2022 대선 (`unification_2022`) |
| — | 2026 지방 백테스트 | ⛔ 위키에 후보 폴 미공개(선거 직후) |

**검증된 핵심 결과:** held-out 80%구간이 실제 79% 피복 · ARS 보수편향(국힘−더민주 대조 +0.116) · ARS 무응답 억제(예측 MAE 2.15→1.78pp) · **2025 대선 2주 전진 예측 MAE 1.15pp(승자 적중)**. 재현: `python -m kepf.app.precompute`, `python -m experiments.backtest_2025`.
