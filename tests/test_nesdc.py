from datetime import date

import pytest

from kepf.data.nesdc import load_party_support, read_sheet


def test_read_sheet_long_shape(nesdc_sheet_path):
    df = read_sheet(nesdc_sheet_path, sheet="정당지지도(23.10.30~24.4.10)")
    # 2 polls x 6 party-columns = 12 long rows
    assert len(df) == 12
    assert {"reg_no", "pollster", "party", "support",
            "field_mid", "ars_share", "n"}.issubset(df.columns)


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


def test_load_all_sheets(nesdc_sheet_path):
    # fixture는 1개 시트지만 로더가 시트 자동탐색하는지 확인
    df = load_party_support(nesdc_sheet_path)
    assert df.reg_no.nunique() == 2
    assert "source_sheet" in df.columns
    assert {"더불어민주당", "국민의힘", "개혁신당"}.issubset(set(df.party))


def test_load_dedups_by_regno_party(nesdc_sheet_path):
    df = load_party_support(nesdc_sheet_path)
    assert not df.duplicated(subset=["reg_no", "party"]).any()
