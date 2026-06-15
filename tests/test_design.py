from datetime import date

import numpy as np
import pandas as pd

from kepf.model.design import build_design


def _tiny_df():
    # 2개 조사, 주요정당 2개(A,B) + 기타. reg1: A50 B30(기타20), reg2: A40 B40(기타20)
    rows = []
    for reg, pollster, n, ars, a, b in [
        (1, "기관가", 1000, 1.0, 50.0, 30.0),
        (2, "기관나", 500, 0.0, 40.0, 40.0),
    ]:
        for party, val in [("A", a), ("B", b), ("기타정당", 100.0 - a - b)]:
            rows.append(dict(reg_no=reg, pollster=pollster, n=n, ars_share=ars,
                             field_mid=date(2025, 4, 15), party=party, support=val))
    return pd.DataFrame(rows)


def test_build_design_shapes_and_counts():
    df = _tiny_df()
    d = build_design(df, "2025-04-01", "2025-04-30", main_parties=["A", "B"])
    assert d["n_polls"] == 2
    assert d["P"] == 3  # A, B, 기타
    assert d["parties"] == ["A", "B", "기타"]
    # 카운트 합이 표본수에 가까움(반올림 오차 ±정당수)
    assert abs(int(d["counts"][0].sum()) - 1000) <= 3
    assert abs(int(d["counts"][1].sum()) - 500) <= 3
    # mode_x = ARS 비중 그대로
    assert set(np.round(d["mode_x"], 3)) == {0.0, 1.0}


def test_build_design_pollster_index():
    df = _tiny_df()
    d = build_design(df, "2025-04-01", "2025-04-30", main_parties=["A", "B"])
    assert d["H"] == 2
    assert sorted(d["pollsters"]) == ["기관가", "기관나"]
    assert set(d["pollster_idx"].tolist()) == {0, 1}


def test_build_design_time_index():
    df = _tiny_df()
    d = build_design(df, "2025-04-01", "2025-04-30", main_parties=["A", "B"])
    # field_mid=2025-04-15 → start(04-01)로부터 14일
    assert d["T"] == 30  # 4/1~4/30 inclusive
    assert set(d["time_idx"].tolist()) == {14}


def test_build_design_weekly_grid():
    df = _tiny_df()
    d = build_design(df, "2025-04-01", "2025-04-30", main_parties=["A", "B"], freq_days=7)
    # field_mid=04-15 → 14일 // 7 = 2주차; T = 29//7 + 1 = 5
    assert d["T"] == 5
    assert set(d["time_idx"].tolist()) == {2}


def test_build_design_window_filter():
    df = _tiny_df()
    # 창 밖 → 빈 결과 에러
    try:
        build_design(df, "2024-01-01", "2024-01-31", main_parties=["A", "B"])
        raised = False
    except ValueError:
        raised = True
    assert raised
