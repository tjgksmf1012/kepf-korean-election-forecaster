import numpy as np
import pandas as pd

from kepf.model.election import forecast_local_election, forecast_race


def _race(seed, lead, trail, n=20):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-05-01", periods=n)
    rows = []
    for d in dates:
        rows.append({"date": d, "pollster": f"p{rng.integers(0, 4)}",
                     "A": rng.normal(lead, 1.5), "B": rng.normal(trail, 1.5)})
    return pd.DataFrame(rows)


def test_forecast_race_picks_clear_winner():
    # 큰 리드(55 vs 37) + 마지막 폴 직후(5/20→5/22) → 높은 승리확률
    polls = _race(0, lead=55, trail=37)
    out = forecast_race(polls, ["A", "B"], "2025-05-22", warmup=400, samples=400)
    assert out["winner"] == "A"
    assert out["win_prob"]["A"] > 0.85, out["win_prob"]
    assert out["forecast"]["A"] > out["forecast"]["B"]
    assert out["n_divergences"] < 0.2 * 400


def test_forecast_local_election_per_race():
    races = {
        "서울": (_race(1, 51, 41), ["A", "B"]),
        "경기": (_race(2, 39, 53), ["A", "B"]),   # B가 우세한 레이스
    }
    res = forecast_local_election(races, "2025-05-25", warmup=300, samples=300)
    assert res["서울"]["winner"] == "A"
    assert res["경기"]["winner"] == "B"
