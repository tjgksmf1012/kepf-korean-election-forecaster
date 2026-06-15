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
