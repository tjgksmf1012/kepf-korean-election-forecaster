# jaxlib는 Windows에서 pandas/pyarrow보다 먼저 import돼야 DLL 초기화가 성공한다.
# conftest는 pytest가 가장 먼저 로드하므로 여기서 선import해 세션 전체를 안전화.
try:
    import jax  # noqa: F401
except ImportError:
    pass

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
