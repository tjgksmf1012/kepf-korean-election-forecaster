from datetime import date

import pandas as pd

from kepf.data.lineage import active_windows, canonical_party


def test_conservative_lineage_renames():
    for raw in ["한나라당", "새누리당", "자유한국당", "미래통합당"]:
        assert canonical_party(raw) == "국민의힘"


def test_satellite_parties_map_to_parent():
    assert canonical_party("국민의미래") == "국민의힘"     # 2024 비례 위성
    assert canonical_party("더불어민주연합") == "더불어민주당"
    assert canonical_party("더불어시민당") == "더불어민주당"  # 2020 비례 위성


def test_identity_for_current_parties():
    for p in ["더불어민주당", "국민의힘", "조국혁신당", "개혁신당", "진보당"]:
        assert canonical_party(p) == p


def test_active_windows_from_data():
    rows = [
        dict(party="국민의힘", field_mid=date(2024, 1, 1), support=35.0),
        dict(party="국민의힘", field_mid=date(2025, 1, 1), support=33.0),
        dict(party="조국혁신당", field_mid=date(2024, 6, 1), support=12.0),
        dict(party="조국혁신당", field_mid=date(2025, 1, 1), support=4.0),
        dict(party="정의당", field_mid=date(2024, 1, 1), support=3.0),  # 일찍만 등장
    ]
    w = active_windows(pd.DataFrame(rows))
    assert w["국민의힘"] == (date(2024, 1, 1), date(2025, 1, 1))
    assert w["조국혁신당"][0] == date(2024, 6, 1)   # 늦게 출생
    assert w["정의당"][1] == date(2024, 1, 1)        # 일찍 소멸
