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

### 데이터 빌드

```powershell
.venv/Scripts/python.exe -m kepf.data.build   # data_processed/party_support.parquet 생성
```

### 테스트

```powershell
.venv/Scripts/python.exe -m pytest -q
```

## 로드맵

| SP | 내용 | 상태 |
|----|------|------|
| SP1 | 데이터 기반(NESDC 정규화·스키마·QA) | ✅ 완료 |
| SP2 | 베이지안 동적 모델 (정적→동적→ragged→출생마스킹) | ✅ 완료 |
| SP3 | 보정 검증(held-out 커버리지) + mode model-comparison | ✅ 완료 |
| SP4 | 캐시 기반 대시보드 (`kepf/app/`) | ✅ 완료 |
| SP5 | 논문 초안([docs/paper/draft.md](docs/paper/draft.md)) | 🚧 작성 중 |
| — | 2025 대선 선거결과 백테스트 | ✅ MAE 1.15pp |
| — | 2024총선/2026지방 백테스트 · 단일화 전이 | 🔜 추가 후보데이터 필요 |

**검증된 핵심 결과:** held-out 80%구간이 실제 79% 피복 · ARS 보수편향(국힘−더민주 대조 +0.116) · ARS 무응답 억제(예측 MAE 2.15→1.78pp) · **2025 대선 2주 전진 예측 MAE 1.15pp(승자 적중)**. 재현: `python -m kepf.app.precompute`, `python -m experiments.backtest_2025`.
