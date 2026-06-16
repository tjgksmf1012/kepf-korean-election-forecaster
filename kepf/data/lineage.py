"""정당 계보(lineage) 지식베이스.

개명(같은 실체, 새 이름)과 위성정당(비례)을 표준 블록으로 정규화하고,
데이터로부터 각 블록의 활동 구간(출생~소멸)을 도출한다. ragged 관측 모델이
시점별 가용 정당 집합(차원 변화)을 다루는 토대.

본질적으로 어려운 분당·단일화(지지 이전)는 여기서 다루지 않는다 — 별도의
명시적 전이 이벤트로 처리(설계 4.3, 함정 A).
"""
import pandas as pd

# 원본 정당명 → 표준 블록. 개명 계보 + 비례 위성정당.
_LINEAGE: dict[str, str] = {
    # 보수 계열 개명
    "한나라당": "국민의힘", "새누리당": "국민의힘", "자유한국당": "국민의힘",
    "미래통합당": "국민의힘",
    # 보수 비례 위성
    "미래한국당": "국민의힘", "국민의미래": "국민의힘",
    # 민주 계열 개명
    "새정치민주연합": "더불어민주당", "열린우리당": "더불어민주당", "민주당": "더불어민주당",
    "더민주": "더불어민주당",
    # 민주 비례 위성
    "더불어시민당": "더불어민주당", "더불어민주연합": "더불어민주당",
    # 진보 계열
    "통합진보당": "진보당", "민주노동당": "정의당",
}


def canonical_party(raw: str) -> str:
    """원본 정당명 → 표준 블록명. 미등록명은 그대로 반환(identity)."""
    s = str(raw).strip()
    return _LINEAGE.get(s, s)


def active_windows(df: pd.DataFrame) -> dict[str, tuple]:
    """tidy long(df: party, field_mid, support) → 블록별 (최초, 최종) 관측일.

    출생일 이전/소멸일 이후를 마스킹하는 데 쓴다.
    """
    d = df.dropna(subset=["support"]).copy()
    d["bloc"] = d["party"].map(canonical_party)
    g = d.groupby("bloc")["field_mid"].agg(["min", "max"])
    return {b: (r["min"], r["max"]) for b, r in g.iterrows()}
