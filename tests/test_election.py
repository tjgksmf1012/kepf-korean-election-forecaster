import numpy as np
import pandas as pd

from kepf.model.election import (
    apply_unification_transfer,
    forecast_local_election,
    forecast_race,
)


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


def test_unification_transfer():
    # 이재명 45, 윤석열 45, 안철수 10. 안철수 사퇴→윤석열 rho=0.7
    fc = {"이재명": 45.0, "윤석열": 45.0, "안철수": 10.0}
    out = apply_unification_transfer(fc, "안철수", "윤석열", rho=0.7)
    assert "안철수" not in out
    # 윤석열 = 45 + 0.7*10 = 52; 합 = 45+52 = 97 → 재정규화
    assert abs(out["윤석열"] - 52.0 / 97.0 * 100) < 0.2
    assert out["윤석열"] > out["이재명"]
    # rho=0이면 사퇴분 전부 이탈 → 이재명이 역전
    out0 = apply_unification_transfer(fc, "안철수", "윤석열", rho=0.0)
    assert out0["이재명"] == 50.0 and out0["윤석열"] == 50.0


def test_forecast_local_election_per_race():
    races = {
        "서울": (_race(1, 51, 41), ["A", "B"]),
        "경기": (_race(2, 39, 53), ["A", "B"]),   # B가 우세한 레이스
    }
    res = forecast_local_election(races, "2025-05-25", warmup=300, samples=300)
    assert res["서울"]["winner"] == "A"
    assert res["경기"]["winner"] == "B"
