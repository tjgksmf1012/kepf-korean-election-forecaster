import json

import numpy as np
import pandas as pd

from kepf.app.dashboard import head_to_head, load_artifacts


def _write_cache(tmp_path):
    (tmp_path / "summary.json").write_text(
        json.dumps({"n_polls": 1384, "n_pollsters": 48, "weeks": 136,
                    "divergences": 0, "tau": 0.23, "period": "x", "generated_at": "y"}),
        encoding="utf-8")
    pd.DataFrame({"date": ["2025-01-01"], "bloc": ["더불어민주당"],
                  "mean": [44.0], "lo": [43.0], "hi": [45.0]}).to_csv(
        tmp_path / "trajectory.csv", index=False)
    pd.DataFrame({"bloc": ["기타"], "beta": [-1.0], "lo": [-1.1], "hi": [-0.9],
                  "credible": [True]}).to_csv(tmp_path / "mode_bias.csv", index=False)
    pd.DataFrame({"contrast": ["국민의힘 − 더불어민주당"], "mean": [0.116],
                  "lo": [0.103], "hi": [0.128], "credible": [True]}).to_csv(
        tmp_path / "mode_contrasts.csv", index=False)
    pd.DataFrame({"pollster": ["여론조사꽃"], "n_polls": [245],
                  "더불어민주당": [0.31], "국민의힘": [0.10]}).to_csv(
        tmp_path / "house.csv", index=False)


def test_load_artifacts_dict(tmp_path):
    _write_cache(tmp_path)
    A = load_artifacts(tmp_path)
    assert A["summary"]["n_polls"] == 1384
    assert A["contrasts"].iloc[0]["mean"] == 0.116
    assert A["latest"] is None and A["election"] is None  # 선택 항목 부재


def test_load_artifacts_optional(tmp_path):
    _write_cache(tmp_path)
    pd.DataFrame({"더불어민주당": [45.0, 47.0], "국민의힘": [35.0, 33.0]}).to_csv(
        tmp_path / "latest_samples.csv", index=False)
    (tmp_path / "election_2025.json").write_text(json.dumps({"mae_pp": 1.03}), encoding="utf-8")
    edir = tmp_path / "elections"; edir.mkdir()
    (edir / "x.json").write_text(json.dumps({"name": "2018 서울시장", "date": "2018-06-13",
                                             "winner": "박원순", "forecast": {"박원순": 58.1},
                                             "win_prob": {"박원순": 0.81}, "n_polls": 18,
                                             "horizon_days": 47, "undecided": 20.8}), encoding="utf-8")
    A = load_artifacts(tmp_path)
    assert A["latest"] is not None and A["election"]["mae_pp"] == 1.03
    assert len(A["forecasts"]) == 1 and A["forecasts"][0]["winner"] == "박원순"


def test_head_to_head_probability():
    # 더민주가 두 표본 모두 국힘보다 높음 → P=1.0, 평균격차 +12
    s = pd.DataFrame({"더불어민주당": [45.0, 47.0], "국민의힘": [35.0, 33.0]})
    hh = head_to_head(s, "더불어민주당", "국민의힘")
    assert hh["p_a_wins"] == 1.0
    assert abs(hh["margin_mean"] - 12.0) < 1e-9
