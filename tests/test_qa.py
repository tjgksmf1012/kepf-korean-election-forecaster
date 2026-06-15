import pandas as pd

from kepf.data.qa import QAReport, check_poll_totals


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
