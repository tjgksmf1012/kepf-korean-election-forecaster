import json

import pandas as pd

from kepf.app.dashboard import load_artifacts


def test_load_artifacts(tmp_path):
    (tmp_path / "summary.json").write_text(
        json.dumps({"n_polls": 1384, "n_pollsters": 48, "weeks": 136,
                    "divergences": 0, "tau": 0.24, "period": "x", "generated_at": "y"}),
        encoding="utf-8")
    pd.DataFrame({"date": ["2025-01-01"], "bloc": ["더불어민주당"],
                  "mean": [44.0], "lo": [43.0], "hi": [45.0]}).to_csv(
        tmp_path / "trajectory.csv", index=False)
    pd.DataFrame({"bloc": ["기타"], "beta": [-1.01], "lo": [-1.1], "hi": [-0.9],
                  "credible": [True]}).to_csv(tmp_path / "mode_bias.csv", index=False)
    pd.DataFrame({"contrast": ["국민의힘 − 더불어민주당"], "mean": [0.116],
                  "lo": [0.103], "hi": [0.128], "credible": [True]}).to_csv(
        tmp_path / "mode_contrasts.csv", index=False)
    pd.DataFrame({"pollster": ["여론조사꽃"], "n_polls": [209],
                  "더불어민주당": [0.276], "국민의힘": [0.066]}).to_csv(
        tmp_path / "house.csv", index=False)

    summary, traj, mode, contrasts, house = load_artifacts(tmp_path)
    assert summary["n_polls"] == 1384
    assert list(traj.columns) == ["date", "bloc", "mean", "lo", "hi"]
    assert mode.iloc[0]["bloc"] == "기타"
    assert contrasts.iloc[0]["mean"] == 0.116
    assert int(house.iloc[0]["n_polls"]) == 209
