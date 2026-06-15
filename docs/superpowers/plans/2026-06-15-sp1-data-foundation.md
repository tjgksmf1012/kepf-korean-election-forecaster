# SP1: 데이터 기반 (Data Foundation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** NESDC 등록 여론조사 엑셀과 NEC 개표결과를 검증된 tidy 데이터셋으로 변환하는 재현 가능한 파이프라인과 패키지 골격을 구축한다.

**Architecture:** 책임 분리된 `kepf` 패키지. 순수 함수 파서(날짜/조사방법/기관명/MoE) → pydantic 캐논 스키마 → 시트 리더 → 멀티시트 로더 → QA 검증 → NEC 결과 로더. 각 파서는 정답을 아는 작은 입력으로 TDD.

**Tech Stack:** Python 3.11+, pandas, openpyxl, pydantic v2, pytest. (NumPyro 등 모델 스택은 SP2에서 추가.)

**상위 설계:** [docs/superpowers/specs/2026-06-15-korean-election-forecaster-design.md](../specs/2026-06-15-korean-election-forecaster-design.md) (4절 데이터, 8절 SP1).

---

## File Structure

| 파일 | 책임 |
|---|---|
| `pyproject.toml` | 패키지 메타 + 의존성(lock 대상) |
| `kepf/__init__.py` | 패키지 루트, 버전 |
| `kepf/config.py` | 경로 상수(repo root, data_raw, data_processed) — 하드코딩 경로 추방 |
| `kepf/data/parsers.py` | 순수 파서: 조사일자, 조사방법(mode-mix), MoE, 숫자 |
| `kepf/data/entities.py` | 기관 entity resolution(표기 정규화 + 별칭) |
| `kepf/data/schema.py` | pydantic 캐논 스키마(PollMeta, PollObs, ElectionResult) |
| `kepf/data/nesdc.py` | NESDC 엑셀 시트 리더 + 멀티시트 로더 → tidy long |
| `kepf/data/qa.py` | 검증/품질 체크(지지율 합, 표본수 범위 등) |
| `kepf/data/nec.py` | NEC 개표결과 로더(캐논 스키마) |
| `kepf/data/build.py` | CLI 엔트리: 원자료 → data_processed 산출 + 스냅샷 |
| `tests/conftest.py` | 합성 NESDC 시트 fixture(작은 xlsx) |
| `tests/test_parsers.py` | 파서 단위테스트 |
| `tests/test_entities.py` | 기관 정규화 테스트 |
| `tests/test_schema.py` | 스키마 검증 테스트 |
| `tests/test_nesdc.py` | 시트 리더/로더 테스트 |
| `tests/test_qa.py` | QA 체크 테스트 |
| `tests/test_nec.py` | NEC 로더 테스트 |
| `data_raw/nesdc/` | NESDC 원본 스냅샷(버전 보관) |
| `data_raw/nec/` | NEC 결과 원본(수동 다운로드, 문서화) |
| `data_processed/` | 산출물(gitignore) |

---

## Task 0: 패키지 골격 + 가상환경

**Files:**
- Create: `pyproject.toml`, `kepf/__init__.py`, `kepf/config.py`, `kepf/data/__init__.py`, `tests/__init__.py`

- [ ] **Step 1: 가상환경 생성 및 활성화**

Run (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
```
Expected: `(.venv)` 프롬프트.

- [ ] **Step 2: `pyproject.toml` 작성**

```toml
[project]
name = "kepf"
version = "0.1.0"
description = "Korean Election Poll Forecaster"
requires-python = ">=3.11"
dependencies = [
    "pandas>=2.2,<2.3",
    "openpyxl>=3.1,<3.2",
    "pydantic>=2.7,<3.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0,<9.0"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 3: 의존성 설치**

Run:
```powershell
python -m pip install -e ".[dev]"
```
Expected: pandas/openpyxl/pydantic/pytest 설치 완료.

- [ ] **Step 4: 패키지 초기 파일 작성**

`kepf/__init__.py`:
```python
__version__ = "0.1.0"
```

`kepf/data/__init__.py`:
```python
```

`tests/__init__.py`:
```python
```

`kepf/config.py`:
```python
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = REPO_ROOT / "data_raw"
DATA_PROCESSED = REPO_ROOT / "data_processed"
NESDC_RAW = DATA_RAW / "nesdc"
NEC_RAW = DATA_RAW / "nec"
```

- [ ] **Step 5: 디렉터리 생성 및 원본 스냅샷 보관**

Run (PowerShell):
```powershell
New-Item -ItemType Directory -Force data_raw\nesdc, data_raw\nec, data_processed | Out-Null
Copy-Item "$env:USERPROFILE\Downloads\전국단위+선거여론조사결과의+주요+데이터(2023.10.30.~).xlsx" `
          "data_raw\nesdc\party_support_2023-10-30.xlsx"
```
Expected: `data_raw/nesdc/party_support_2023-10-30.xlsx` 존재.

- [ ] **Step 6: 검증**

Run:
```powershell
python -c "import kepf; from kepf import config; print(kepf.__version__, config.NESDC_RAW.exists())"
```
Expected: `0.1.0 True`

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml kepf/ tests/__init__.py data_raw/nesdc/party_support_2023-10-30.xlsx
git commit -m "chore(sp1): package skeleton, config, NESDC raw snapshot"
```

---

## Task 1: 조사일자 파서

**Files:**
- Create: `kepf/data/parsers.py`
- Test: `tests/test_parsers.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_parsers.py`:
```python
from datetime import date
from kepf.data.parsers import parse_field_dates


def test_single_day():
    assert parse_field_dates("25.05.17.") == (date(2025, 5, 17), date(2025, 5, 17))


def test_day_only_end():
    assert parse_field_dates("23.10.30.~31.") == (date(2023, 10, 30), date(2023, 10, 31))


def test_month_rollover_partial_end():
    assert parse_field_dates("25.10.31.~11.01.") == (date(2025, 10, 31), date(2025, 11, 1))


def test_year_rollover_slash():
    assert parse_field_dates("25.12.31./26.01.02.") == (date(2025, 12, 31), date(2026, 1, 2))


def test_double_dot_typo():
    assert parse_field_dates("23.10.29..~30.") == (date(2023, 10, 29), date(2023, 10, 30))


def test_day_only_rollover_month_end():
    # end day < start day -> next month
    assert parse_field_dates("24.10.30.~02.") == (date(2024, 10, 30), date(2024, 11, 2))
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_parsers.py -v`
Expected: FAIL — `ImportError: cannot import name 'parse_field_dates'`

- [ ] **Step 3: 최소 구현 작성**

`kepf/data/parsers.py`:
```python
import re
from datetime import date


def _yy(y: int) -> int:
    return 2000 + int(y)


def _nums(token: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", token)]


def _parse_full(token: str) -> date:
    n = _nums(token)
    return date(_yy(n[0]), n[1], n[2])


def _parse_partial(token: str, start: date) -> date:
    n = _nums(token)
    if len(n) >= 3:
        return date(_yy(n[0]), n[1], n[2])
    if len(n) == 2:
        m, d = n
        y = start.year + (1 if m < start.month else 0)
        return date(y, m, d)
    d = n[0]
    m, y = start.month, start.year
    if d < start.day:
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return date(y, m, d)


def parse_field_dates(raw: str) -> tuple[date, date]:
    """조사일자 문자열 → (시작일, 종료일). 단일일자는 (d, d)."""
    s = str(raw).strip().replace("..", ".")
    if "/" in s:
        a, b = s.split("/", 1)
        return _parse_full(a), _parse_full(b)
    if "~" in s:
        a, b = s.split("~", 1)
        start = _parse_full(a)
        return start, _parse_partial(b, start)
    d = _parse_full(s)
    return d, d
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_parsers.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add kepf/data/parsers.py tests/test_parsers.py
git commit -m "feat(sp1): robust NESDC field-date parser"
```

---

## Task 2: 조사방법(mode-mix) 파서

**Files:**
- Modify: `kepf/data/parsers.py`
- Test: `tests/test_parsers.py`

- [ ] **Step 1: 실패하는 테스트 추가**

`tests/test_parsers.py`에 추가:
```python
import pytest
from kepf.data.parsers import parse_mode


def _approx(d, **kw):
    for k, v in kw.items():
        assert d[k] == pytest.approx(v, abs=1e-9), (k, d[k], v)


def test_mode_pure_ars():
    _approx(parse_mode("무선ARS(100)"),
            ars_share=1.0, interview_share=0.0, wired_share=0.0, wireless_share=1.0)


def test_mode_wired_wireless_ars():
    _approx(parse_mode("유선ARS(3)+무선ARS(97)"),
            ars_share=1.0, interview_share=0.0, wired_share=0.03, wireless_share=0.97)


def test_mode_pure_interview():
    _approx(parse_mode("무선전화면접(100)"),
            ars_share=0.0, interview_share=1.0, wired_share=0.0, wireless_share=1.0)


def test_mode_mixed_method():
    _approx(parse_mode("유선전화면접(10)+무선ARS(90)"),
            ars_share=0.9, interview_share=0.1, wired_share=0.1, wireless_share=0.9)


def test_mode_three_components_with_newline():
    _approx(parse_mode("무선ARS(80.5)+유선전화면접(3.9)\n+무선전화면접(15.6)"),
            ars_share=0.805, interview_share=0.195, wired_share=0.039, wireless_share=0.961)


def test_mode_unparseable_returns_none():
    out = parse_mode("기타")
    assert out["ars_share"] is None and out["wireless_share"] is None
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_parsers.py -k mode -v`
Expected: FAIL — `ImportError: cannot import name 'parse_mode'`

- [ ] **Step 3: 최소 구현 추가**

`kepf/data/parsers.py` 끝에 추가:
```python
_MODE_RE = re.compile(r"(유선|무선)?\s*(ARS|전화면접)\s*\(\s*([\d.]+)\s*\)")


def parse_mode(raw: str) -> dict[str, float | None]:
    """조사방법 문자열 → mode-mix 비율(0~1). 파싱 실패 시 None."""
    comps = _MODE_RE.findall(str(raw))
    ars = interview = wired = wireless = total = 0.0
    for line, method, pct in comps:
        p = float(pct)
        total += p
        if method == "ARS":
            ars += p
        else:
            interview += p
        if line == "유선":
            wired += p
        elif line == "무선":
            wireless += p
    if total <= 0:
        return {"ars_share": None, "interview_share": None,
                "wired_share": None, "wireless_share": None}
    return {
        "ars_share": ars / total,
        "interview_share": interview / total,
        "wired_share": wired / total,
        "wireless_share": wireless / total,
    }
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_parsers.py -k mode -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add kepf/data/parsers.py tests/test_parsers.py
git commit -m "feat(sp1): continuous survey mode-mix parser"
```

---

## Task 3: MoE/숫자 파서

**Files:**
- Modify: `kepf/data/parsers.py`
- Test: `tests/test_parsers.py`

- [ ] **Step 1: 실패하는 테스트 추가**

```python
from kepf.data.parsers import parse_moe, parse_number


def test_parse_moe_plusminus():
    assert parse_moe("±3.1") == pytest.approx(3.1)


def test_parse_moe_none():
    assert parse_moe("-") is None
    assert parse_moe("") is None


def test_parse_number_percent_and_dash():
    assert parse_number("44.0") == pytest.approx(44.0)
    assert parse_number("-") is None
    assert parse_number("3.9000000000000004") == pytest.approx(3.9)
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_parsers.py -k "moe or number" -v`
Expected: FAIL — ImportError.

- [ ] **Step 3: 최소 구현 추가**

`kepf/data/parsers.py` 끝에 추가:
```python
def parse_number(raw) -> float | None:
    """'-'/공백/None → None, 그 외 숫자로."""
    if raw is None:
        return None
    s = str(raw).strip()
    if s in ("", "-", "—", "–"):
        return None
    cleaned = re.sub(r"[^\d.\-]", "", s)
    if cleaned in ("", "-", ".", "-."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_moe(raw) -> float | None:
    """'±3.1' → 3.1."""
    val = parse_number(raw)
    return abs(val) if val is not None else None
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_parsers.py -k "moe or number" -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add kepf/data/parsers.py tests/test_parsers.py
git commit -m "feat(sp1): numeric and MoE parsers"
```

---

## Task 4: 기관 entity resolution

**Files:**
- Create: `kepf/data/entities.py`
- Test: `tests/test_entities.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_entities.py`:
```python
from kepf.data.entities import normalize_pollster


def test_strip_corp_prefix():
    assert normalize_pollster("(주)리서치뷰") == "리서치뷰"


def test_trailing_whitespace():
    assert normalize_pollster("리서치뷰 ") == "리서치뷰"


def test_collapse_internal_whitespace():
    assert normalize_pollster("한국  갤럽") == "한국 갤럽"


def test_keep_paren_org_name():
    assert normalize_pollster("KSOI(한국사회여론연구소)") == "KSOI(한국사회여론연구소)"


def test_idempotent():
    once = normalize_pollster("(주)리서치뷰")
    assert normalize_pollster(once) == once
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_entities.py -v`
Expected: FAIL — ImportError.

- [ ] **Step 3: 최소 구현 작성**

`kepf/data/entities.py`:
```python
import re

# 표기 변형 → 표준명. 데이터에서 발견될 때마다 추가.
_ALIAS: dict[str, str] = {}


def normalize_pollster(raw: str) -> str:
    """기관명 표기 정규화: 선행 '(주)' 제거, 공백 정리, 별칭 통일."""
    s = str(raw).strip()
    s = re.sub(r"^\(주\)\s*", "", s)
    s = re.sub(r"\s*\(주\)$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return _ALIAS.get(s, s)
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_entities.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add kepf/data/entities.py tests/test_entities.py
git commit -m "feat(sp1): pollster entity resolution"
```

---

## Task 5: 캐논 스키마

**Files:**
- Create: `kepf/data/schema.py`
- Test: `tests/test_schema.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_schema.py`:
```python
from datetime import date
import pytest
from pydantic import ValidationError
from kepf.data.schema import PollObs, ElectionResult


def _valid_obs_kwargs():
    return dict(
        reg_no=11704, pollster="미디어리서치", pollster_raw="미디어리서치",
        client="뉴스핌", field_start=date(2023, 10, 30), field_end=date(2023, 10, 31),
        field_mid=date(2023, 10, 30), mode_raw="무선ARS(100)",
        ars_share=1.0, interview_share=0.0, wired_share=0.0, wireless_share=1.0,
        frame="무선RDD", n=1000, contact_rate=21.2, response_rate=3.0, moe=3.1,
        source_sheet="정당지지도(23.10.30~24.4.10)", party="더불어민주당", support=44.0,
    )


def test_pollobs_valid():
    obs = PollObs(**_valid_obs_kwargs())
    assert obs.field_start <= obs.field_end
    assert obs.party == "더불어민주당"


def test_pollobs_rejects_negative_n():
    kw = _valid_obs_kwargs(); kw["n"] = -5
    with pytest.raises(ValidationError):
        PollObs(**kw)


def test_pollobs_rejects_end_before_start():
    kw = _valid_obs_kwargs(); kw["field_end"] = date(2023, 10, 29)
    with pytest.raises(ValidationError):
        PollObs(**kw)


def test_election_result_valid():
    r = ElectionResult(election="2025_pre", target="candidate",
                       label="이재명", vote_share=49.4)
    assert r.vote_share == pytest.approx(49.4)
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_schema.py -v`
Expected: FAIL — ImportError.

- [ ] **Step 3: 최소 구현 작성**

`kepf/data/schema.py`:
```python
from datetime import date
from pydantic import BaseModel, Field, model_validator


class PollObs(BaseModel):
    """한 여론조사의 한 정당 관측치(long-format 한 행)."""
    reg_no: int
    pollster: str
    pollster_raw: str
    client: str
    field_start: date
    field_end: date
    field_mid: date
    mode_raw: str
    ars_share: float | None
    interview_share: float | None
    wired_share: float | None
    wireless_share: float | None
    frame: str
    n: int = Field(gt=0)
    contact_rate: float | None
    response_rate: float | None
    moe: float | None
    source_sheet: str
    party: str
    support: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_dates(self):
        if self.field_end < self.field_start:
            raise ValueError("field_end < field_start")
        return self


class ElectionResult(BaseModel):
    """NEC 개표결과 한 행."""
    election: str        # e.g. "2025_pre", "2024_leg", "2026_local"
    target: str          # "candidate" | "party_pr"
    label: str           # 후보명 또는 정당명
    vote_share: float = Field(ge=0, le=100)
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_schema.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add kepf/data/schema.py tests/test_schema.py
git commit -m "feat(sp1): canonical pydantic schema (PollObs, ElectionResult)"
```

---

## Task 6: 합성 NESDC fixture

**Files:**
- Create: `tests/conftest.py`

- [ ] **Step 1: fixture 작성 (테스트 인프라 — 이 태스크는 fixture 자체가 산출물)**

`tests/conftest.py`:
```python
import pandas as pd
import pytest


@pytest.fixture
def nesdc_sheet_path(tmp_path):
    """실제 NESDC 시트 구조(2행 병합 헤더)를 모사한 작은 xlsx 경로를 반환."""
    # row0: 메타명(0~9) + '정당지지율(%)'(10), row1: 정당명(10~)
    meta = ["등록번호", "조사기관", "의뢰자", "조사일자", "조사방법", "표본추출틀",
            "표본수(명)", "접촉률(%)", "응답률(%)", "95%신뢰수준\n표본오차(%p)"]
    parties = ["더불어민주당", "국민의힘", "개혁신당", "기타정당", "지지정당없음", "모름/\n무응답"]
    row0 = meta + ["정당지지율(%)"] + [None] * (len(parties) - 1)
    row1 = [None] * 10 + parties
    data = [
        [11704, "미디어리서치", "뉴스핌", "23.10.30.~31.", "무선ARS(100)", "무선RDD",
         1000, 21.2, 3, "±3.1", 44, 33.2, 4.9, 2.9, 14.6, 1],
        [11705, "(주)리서치뷰", "리서치뷰 자체조사", "25.12.31./26.01.02.",
         "유선ARS(3)+무선ARS(97)", "무선RDD",
         1066, 27.4, 3.3, "±3.0", 46.3, 38.7, "-", 4.0, 7.7, 1.4],
    ]
    df = pd.DataFrame([row0, row1] + data)
    p = tmp_path / "nesdc_fixture.xlsx"
    with pd.ExcelWriter(p, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="정당지지도(23.10.30~24.4.10)", header=False, index=False)
    return p
```

- [ ] **Step 2: fixture 로드 확인 (임시 sanity 테스트)**

Run:
```powershell
pytest -q --collect-only tests/conftest.py
```
Expected: 에러 없이 collect(테스트 0개). conftest import 성공 확인.

- [ ] **Step 3: Commit**

```bash
git add tests/conftest.py
git commit -m "test(sp1): synthetic NESDC sheet fixture"
```

---

## Task 7: NESDC 시트 리더

**Files:**
- Create: `kepf/data/nesdc.py`
- Test: `tests/test_nesdc.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_nesdc.py`:
```python
from datetime import date
import pytest
from kepf.data.nesdc import read_sheet


def test_read_sheet_long_shape(nesdc_sheet_path):
    df = read_sheet(nesdc_sheet_path, sheet="정당지지도(23.10.30~24.4.10)")
    # 2 polls x 6 party-columns = 12 long rows
    assert len(df) == 12
    assert set(["reg_no", "pollster", "party", "support",
                "field_mid", "ars_share", "n"]).issubset(df.columns)


def test_read_sheet_parses_meta(nesdc_sheet_path):
    df = read_sheet(nesdc_sheet_path, sheet="정당지지도(23.10.30~24.4.10)")
    row = df[(df.reg_no == 11704) & (df.party == "더불어민주당")].iloc[0]
    assert row.support == pytest.approx(44.0)
    assert row.field_mid == date(2023, 10, 30)
    assert row.ars_share == pytest.approx(1.0)
    assert row.moe == pytest.approx(3.1)


def test_read_sheet_entity_resolution(nesdc_sheet_path):
    df = read_sheet(nesdc_sheet_path, sheet="정당지지도(23.10.30~24.4.10)")
    assert (df[df.reg_no == 11705].pollster == "리서치뷰").all()
    assert (df[df.reg_no == 11705].pollster_raw == "(주)리서치뷰").all()


def test_read_sheet_dash_becomes_nan(nesdc_sheet_path):
    df = read_sheet(nesdc_sheet_path, sheet="정당지지도(23.10.30~24.4.10)")
    val = df[(df.reg_no == 11705) & (df.party == "개혁신당")].iloc[0].support
    assert val is None or (isinstance(val, float) and val != val)  # None or NaN
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_nesdc.py -v`
Expected: FAIL — ImportError.

- [ ] **Step 3: 최소 구현 작성**

`kepf/data/nesdc.py`:
```python
from pathlib import Path
import numpy as np
import pandas as pd

from kepf.data.parsers import parse_field_dates, parse_mode, parse_moe, parse_number
from kepf.data.entities import normalize_pollster

_META_COLS = ["reg_no", "pollster_raw", "client", "field_raw", "mode_raw",
              "frame", "n", "contact_rate", "response_rate", "moe_raw"]
_N_META = 10


def read_sheet(path: str | Path, sheet: str) -> pd.DataFrame:
    """NESDC 한 시트(2행 병합 헤더) → tidy long DataFrame(정당별 한 행)."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    party_names = [str(x).replace("\n", "") for x in raw.iloc[1, _N_META:].tolist()
                   if pd.notna(x)]
    body = raw.iloc[2:].reset_index(drop=True)

    meta = body.iloc[:, :_N_META].copy()
    meta.columns = _META_COLS
    parties = body.iloc[:, _N_META:_N_META + len(party_names)].copy()
    parties.columns = party_names

    records = []
    for i in range(len(meta)):
        m = meta.iloc[i]
        if pd.isna(m["reg_no"]):
            continue
        start, end = parse_field_dates(m["field_raw"])
        mid = start + (end - start) / 2
        mode = parse_mode(m["mode_raw"])
        base = {
            "reg_no": int(m["reg_no"]),
            "pollster_raw": str(m["pollster_raw"]).strip(),
            "pollster": normalize_pollster(m["pollster_raw"]),
            "client": str(m["client"]).strip(),
            "field_start": start, "field_end": end,
            "field_mid": mid if isinstance(mid, type(start)) else mid.date()
                         if hasattr(mid, "date") else mid,
            "mode_raw": str(m["mode_raw"]).replace("\n", ""),
            **mode,
            "frame": str(m["frame"]).strip(),
            "n": int(parse_number(m["n"])),
            "contact_rate": parse_number(m["contact_rate"]),
            "response_rate": parse_number(m["response_rate"]),
            "moe": parse_moe(m["moe_raw"]),
            "source_sheet": sheet,
        }
        for party in party_names:
            val = parse_number(parties.iloc[i][party])
            records.append({**base, "party": party,
                            "support": val if val is not None else np.nan})
    return pd.DataFrame.from_records(records)
```

Note: `field_mid` 은 두 `datetime.date`의 중앙값. `start + (end-start)/2` 은 `date`에서 `timedelta` 나눗셈이 안 되므로 구현은 정수 일수로 계산하도록 보정한다(아래 Step 3b).

- [ ] **Step 3b: field_mid 계산 보정**

`read_sheet` 내 `mid` 계산을 아래로 교체:
```python
        mid = start + (end - start) / 2  # (end-start) is timedelta; /2 ok, gives timedelta
        field_mid = start + (end - start) // 2
```
그리고 base의 `"field_mid"` 값을 `field_mid` 로 교체:
```python
            "field_mid": field_mid,
```
(`(end - start)` 는 `timedelta`, `// 2` 는 정수 분할로 `date + timedelta = date`.)

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_nesdc.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add kepf/data/nesdc.py tests/test_nesdc.py
git commit -m "feat(sp1): NESDC sheet reader (wide 2-row header -> tidy long)"
```

---

## Task 8: 멀티시트 로더 + 정당집합 통합

**Files:**
- Modify: `kepf/data/nesdc.py`
- Test: `tests/test_nesdc.py`

- [ ] **Step 1: 실패하는 테스트 추가**

`tests/test_nesdc.py`에 추가:
```python
from kepf.data.nesdc import load_party_support


def test_load_all_sheets(nesdc_sheet_path):
    # fixture는 1개 시트지만 로더가 시트 자동탐색하는지 확인
    df = load_party_support(nesdc_sheet_path)
    assert df.reg_no.nunique() == 2
    assert "source_sheet" in df.columns
    # 정당 집합이 union으로 유지
    assert {"더불어민주당", "국민의힘", "개혁신당"}.issubset(set(df.party))


def test_load_dedups_by_regno_party(nesdc_sheet_path):
    df = load_party_support(nesdc_sheet_path)
    assert not df.duplicated(subset=["reg_no", "party"]).any()
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_nesdc.py -k load -v`
Expected: FAIL — `ImportError: cannot import name 'load_party_support'`

- [ ] **Step 3: 최소 구현 추가**

`kepf/data/nesdc.py` 끝에 추가:
```python
def load_party_support(path: str | Path) -> pd.DataFrame:
    """NESDC 엑셀의 모든 시트를 읽어 tidy long으로 결합하고 (reg_no, party) 중복 제거."""
    xl = pd.ExcelFile(path)
    frames = [read_sheet(path, sheet=sh) for sh in xl.sheet_names]
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["reg_no", "party"], keep="first")
    return out.reset_index(drop=True)
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_nesdc.py -k load -v`
Expected: 2 passed.

- [ ] **Step 5: 실제 데이터 smoke 테스트 (수동 확인)**

Run:
```powershell
python -c "from kepf.data.nesdc import load_party_support; from kepf import config; df=load_party_support(config.NESDC_RAW/'party_support_2023-10-30.xlsx'); print(df.shape, df.reg_no.nunique(), sorted(df.party.unique()))"
```
Expected: 행 수 ≈ 1,431 × 정당수, 등록번호 ≈ 1,400+ unique, 정당 union 출력. (오류 없이 완주하면 성공.)

- [ ] **Step 6: Commit**

```bash
git add kepf/data/nesdc.py tests/test_nesdc.py
git commit -m "feat(sp1): multi-sheet NESDC loader with party-set union + dedup"
```

---

## Task 9: QA 검증

**Files:**
- Create: `kepf/data/qa.py`
- Test: `tests/test_qa.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_qa.py`:
```python
import numpy as np
import pandas as pd
import pytest
from kepf.data.qa import check_poll_totals, QAReport


def _poll_df(total):
    # 한 조사(reg_no=1) 정당 4개 + undecided, 합=total
    parties = ["더불어민주당", "국민의힘", "기타정당", "지지정당없음", "모름/무응답"]
    vals = [40, 30, 5, total - 80, 5]  # 합 == total
    return pd.DataFrame({"reg_no": 1, "party": parties, "support": vals})


def test_totals_within_tolerance_pass():
    rep = check_poll_totals(_poll_df(100.0), tol=1.0)
    assert isinstance(rep, QAReport)
    assert rep.ok
    assert rep.n_bad == 0


def test_totals_out_of_tolerance_flagged():
    rep = check_poll_totals(_poll_df(90.0), tol=1.0)
    assert not rep.ok
    assert rep.n_bad == 1
    assert 1 in rep.bad_reg_nos
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_qa.py -v`
Expected: FAIL — ImportError.

- [ ] **Step 3: 최소 구현 작성**

`kepf/data/qa.py`:
```python
from dataclasses import dataclass, field
import pandas as pd


@dataclass
class QAReport:
    ok: bool
    n_bad: int
    bad_reg_nos: list[int] = field(default_factory=list)
    detail: pd.DataFrame | None = None


def check_poll_totals(df: pd.DataFrame, tol: float = 2.0) -> QAReport:
    """조사별 지지율 총합이 100±tol 범위인지 검증."""
    totals = (df.dropna(subset=["support"])
                .groupby("reg_no")["support"].sum()
                .rename("total").reset_index())
    totals["dev"] = (totals["total"] - 100.0).abs()
    bad = totals[totals["dev"] > tol]
    return QAReport(
        ok=bad.empty,
        n_bad=int(len(bad)),
        bad_reg_nos=bad["reg_no"].astype(int).tolist(),
        detail=totals,
    )
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_qa.py -v`
Expected: 2 passed.

- [ ] **Step 5: 실제 데이터 QA 확인 (수동)**

Run:
```powershell
python -c "from kepf.data.nesdc import load_party_support; from kepf.data.qa import check_poll_totals; from kepf import config; df=load_party_support(config.NESDC_RAW/'party_support_2023-10-30.xlsx'); r=check_poll_totals(df, tol=2.0); print('ok=',r.ok,'n_bad=',r.n_bad,'sample=',r.bad_reg_nos[:10])"
```
Expected: 대부분 통과. n_bad가 크면 파싱 누락 의심 → detail로 원인 추적(후속 처리). 결과를 콘솔로 확인만.

- [ ] **Step 6: Commit**

```bash
git add kepf/data/qa.py tests/test_qa.py
git commit -m "feat(sp1): QA check for per-poll support totals"
```

---

## Task 10: NEC 결과 로더

**Files:**
- Create: `kepf/data/nec.py`, `data_raw/nec/README.md`
- Test: `tests/test_nec.py`

- [ ] **Step 1: NEC 데이터 취득 문서 작성**

`data_raw/nec/README.md`:
```markdown
# NEC 개표결과 원본

출처: NEC 선거통계시스템 https://info.nec.go.kr/ (또는 공공데이터포털 OpenAPI).

각 선거의 전국 집계 결과를 아래 CSV 스키마로 저장한다.

파일: `<election>.csv` (예: `2025_pre.csv`, `2024_leg.csv`, `2026_local.csv`)
컬럼: `election,target,label,vote_share`
- election: 2025_pre | 2024_leg | 2026_local
- target: candidate | party_pr   (대선=candidate, 총선/지방 비례=party_pr)
- label: 후보명 또는 정당명
- vote_share: 득표율(%) 0~100

> 다운로드는 수동 단계다(OpenAPI 키 필요). 본 태스크의 로더는 이 스키마의 CSV를 읽는다.
```

- [ ] **Step 2: 실패하는 테스트 작성**

`tests/test_nec.py`:
```python
import pandas as pd
import pytest
from kepf.data.nec import load_results


@pytest.fixture
def nec_csv(tmp_path):
    p = tmp_path / "2025_pre.csv"
    pd.DataFrame({
        "election": ["2025_pre", "2025_pre", "2025_pre"],
        "target": ["candidate", "candidate", "candidate"],
        "label": ["이재명", "김문수", "이준석"],
        "vote_share": [49.4, 41.1, 8.3],
    }).to_csv(p, index=False, encoding="utf-8-sig")
    return p


def test_load_results_returns_models(nec_csv):
    rows = load_results(nec_csv)
    assert len(rows) == 3
    assert rows[0].election == "2025_pre"
    assert rows[0].target == "candidate"
    assert max(r.vote_share for r in rows) == pytest.approx(49.4)


def test_load_results_rejects_bad_share(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"election": ["x"], "target": ["candidate"],
                  "label": ["a"], "vote_share": [150.0]}).to_csv(p, index=False)
    with pytest.raises(Exception):
        load_results(p)
```

- [ ] **Step 3: 테스트 실패 확인**

Run: `pytest tests/test_nec.py -v`
Expected: FAIL — ImportError.

- [ ] **Step 4: 최소 구현 작성**

`kepf/data/nec.py`:
```python
from pathlib import Path
import pandas as pd

from kepf.data.schema import ElectionResult


def load_results(path: str | Path) -> list[ElectionResult]:
    """NEC 결과 CSV(election,target,label,vote_share) → ElectionResult 리스트(검증 포함)."""
    df = pd.read_csv(path)
    required = {"election", "target", "label", "vote_share"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"NEC CSV 필수 컬럼 누락: {sorted(missing)}")
    return [ElectionResult(**r) for r in df.to_dict(orient="records")]
```

- [ ] **Step 5: 테스트 통과 확인**

Run: `pytest tests/test_nec.py -v`
Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
git add kepf/data/nec.py tests/test_nec.py data_raw/nec/README.md
git commit -m "feat(sp1): NEC results loader + acquisition docs"
```

---

## Task 11: 빌드 CLI (원자료 → data_processed)

**Files:**
- Create: `kepf/data/build.py`
- Test: `tests/test_build.py`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_build.py`:
```python
from kepf.data.build import build_party_support


def test_build_writes_parquet(nesdc_sheet_path, tmp_path):
    out = tmp_path / "party_support.parquet"
    result = build_party_support(nesdc_sheet_path, out)
    assert out.exists()
    assert result["n_polls"] == 2
    assert result["n_rows"] == 12
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_build.py -v`
Expected: FAIL — ImportError. (parquet 위해 pyarrow 필요시 설치: `pip install pyarrow` 후 pyproject deps에 추가.)

- [ ] **Step 3: pyproject에 pyarrow 추가 후 재설치**

`pyproject.toml`의 dependencies에 `"pyarrow>=15,<18"` 추가 후:
```powershell
python -m pip install -e ".[dev]"
```

- [ ] **Step 4: 최소 구현 작성**

`kepf/data/build.py`:
```python
from pathlib import Path
import pandas as pd

from kepf.data.nesdc import load_party_support
from kepf.data.qa import check_poll_totals


def build_party_support(src: str | Path, out: str | Path) -> dict:
    """NESDC 원자료 → 정규화 long parquet 산출 + 요약 반환."""
    df = load_party_support(src)
    qa = check_poll_totals(df, tol=2.0)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return {
        "n_polls": int(df.reg_no.nunique()),
        "n_rows": int(len(df)),
        "qa_ok": bool(qa.ok),
        "qa_n_bad": int(qa.n_bad),
        "out": str(out),
    }


if __name__ == "__main__":
    from kepf import config
    src = config.NESDC_RAW / "party_support_2023-10-30.xlsx"
    out = config.DATA_PROCESSED / "party_support.parquet"
    summary = build_party_support(src, out)
    print(summary)
```

- [ ] **Step 5: 테스트 통과 확인**

Run: `pytest tests/test_build.py -v`
Expected: 1 passed.

- [ ] **Step 6: 실제 빌드 실행**

Run:
```powershell
python -m kepf.data.build
```
Expected: `{'n_polls': ~1431, 'n_rows': ..., 'qa_ok': ..., 'out': '.../party_support.parquet'}` 출력, `data_processed/party_support.parquet` 생성.

- [ ] **Step 7: 전체 테스트 + Commit**

```bash
pytest -q
git add pyproject.toml kepf/data/build.py tests/test_build.py
git commit -m "feat(sp1): build CLI producing normalized party-support parquet"
```

---

## Task 12: 죽은 파일 정리 + README

**Files:**
- Delete: `nesdc_normalize.py` (빈 파일, kepf/data/nesdc.py로 대체)
- Create: `README.md`

- [ ] **Step 1: 빈 죽은 파일 제거**

```bash
git rm nesdc_normalize.py
```

- [ ] **Step 2: README 작성**

`README.md`:
```markdown
# KEPF — Korean Election Poll Forecaster

한국 선거 여론조사를 베이지안 동적 모델로 통합하는 재현 가능한 프레임워크.
설계: `docs/superpowers/specs/2026-06-15-korean-election-forecaster-design.md`

## SP1: 데이터 기반 (현재)
NESDC 등록 여론조사 + NEC 개표결과를 검증된 tidy 데이터셋으로 변환.

### 셋업
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

### 데이터 빌드
```powershell
python -m kepf.data.build   # data_processed/party_support.parquet 생성
```

### 테스트
```powershell
pytest -q
```
```

- [ ] **Step 3: 검증**

Run: `pytest -q`
Expected: 전체 통과.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "chore(sp1): remove dead nesdc_normalize.py, add README"
```

---

## Self-Review (작성자 점검)

- **Spec 커버리지(설계 4절/SP1):** NESDC 정규화(Task 7,8) · mode-mix(Task 2) · 기관 ER(Task 4) · 날짜파싱(Task 1) · 스키마(Task 5) · QA(Task 9) · NEC 로더(Task 10) · repo 골격(Task 0) · 빌드(Task 11) · 죽은파일/README(Task 12). 후보지지도/투표의향 수집은 SP1 MVP(정당지지도) 이후 증분으로 설계 8.1에 따라 별도 태스크(후속)로 분리 — 본 plan은 정당지지도 완결 코어에 집중.
- **Placeholder 스캔:** 모든 코드 스텝에 실제 코드 포함. NEC 실제 수치는 수동 다운로드(문서화)로 처리하여 날조 회피.
- **타입 일관성:** `read_sheet`/`load_party_support`/`build_party_support`/`load_results`/`check_poll_totals`/`QAReport` 시그니처가 태스크 간 일치. `PollObs`/`ElectionResult` 필드명이 reader 출력 컬럼과 정합.
- **알려진 보류:** 후보지지도 수집·위성정당 reconciliation(설계 4.3/함정 A)은 MVP 이후. SP1 산출물만으로 SP2 정당지지도 모델 개발 가능.
