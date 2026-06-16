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


def test_same_firm_aliases():
    assert normalize_pollster("케이에스오아이") == "KSOI(한국사회여론연구소)"
    assert normalize_pollster("입소스 주식회사") == "입소스"


def test_consortium_comma_spacing_and_order():
    a = normalize_pollster("엠브레인퍼블릭,한국리서치")    # 공백 없음
    b = normalize_pollster("엠브레인퍼블릭, 한국리서치")   # 공백 있음
    c = normalize_pollster("한국리서치, 엠브레인퍼블릭")   # 순서 뒤집힘
    assert a == b == c                                    # 셋 다 동일 표준명
    assert a == "엠브레인퍼블릭, 한국리서치"
