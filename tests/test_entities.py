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
