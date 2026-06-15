from datetime import date

import pytest

from kepf.data.parsers import (
    parse_field_dates,
    parse_mode,
    parse_moe,
    parse_number,
)


# ---- Task 1: 조사일자 ----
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


def test_slash_partial_day_end():
    # real data: '/' separating a day-only end, not two full dates
    assert parse_field_dates("24.08.14./16.") == (date(2024, 8, 14), date(2024, 8, 16))


def test_slash_partial_monthday_end():
    assert parse_field_dates("24.10.02/04.") == (date(2024, 10, 2), date(2024, 10, 4))


# ---- Task 2: 조사방법(mode-mix) ----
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


# ---- Task 3: MoE / 숫자 ----
def test_parse_moe_plusminus():
    assert parse_moe("±3.1") == pytest.approx(3.1)


def test_parse_moe_none():
    assert parse_moe("-") is None
    assert parse_moe("") is None


def test_parse_number_percent_and_dash():
    assert parse_number("44.0") == pytest.approx(44.0)
    assert parse_number("-") is None
    assert parse_number("3.9000000000000004") == pytest.approx(3.9)
