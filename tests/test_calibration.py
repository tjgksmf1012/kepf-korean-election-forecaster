import numpy as np

from kepf.eval.calibration import holdout_coverage


def _synth_design(seed=3):
    """drift가 있는 합성 시계열 설계행렬. 모든 기관이 전 구간에 등장(검정서 seen)."""
    rng = np.random.default_rng(seed)
    P, T, H = 3, 50, 4
    tau = 0.06
    theta = np.zeros((T, P))
    theta[0] = np.log(np.array([0.45, 0.40, 0.15]))
    for t in range(1, T):
        theta[t] = theta[t - 1] + rng.normal(0, tau, size=P)
    house = rng.normal(0, 0.12, size=(H, P))
    house -= house.mean(axis=0, keepdims=True)

    I = 220
    t_idx = rng.integers(0, T, size=I)
    pid = rng.integers(0, H, size=I)
    ars = rng.choice([0.0, 1.0], size=I)  # 변동은 있으나 진짜 효과는 0
    counts, n_total = [], []
    for i in range(I):
        lo = theta[t_idx[i]] + house[pid[i]]
        p = np.exp(lo - lo.max())
        p /= p.sum()
        counts.append(rng.multinomial(800, p))
        n_total.append(800)
    return dict(time_idx=t_idx, pollster_idx=pid, counts=np.asarray(counts),
                n_total=np.asarray(n_total), mode_x=ars, P=P, H=H, T=T)


def test_holdout_coverage_calibrated_and_beats_naive():
    design = _synth_design(3)
    out = holdout_coverage(design, cutoff_day=34, focal_idx=0, level=0.8,
                           seed=0, warmup=500, samples=500)
    assert out["n_divergences"] < 0.15 * 500
    assert out["n_test"] >= 10
    # 주의: 단일 합성 궤적이라 모든 검정 폴이 같은 잠재경로를 공유 → 커버리지는
    # 상관돼 정확한 명목값(0.8) 검증엔 부적합. 여기선 *타당한* 성질만 본다.
    # (정확한 보정은 실데이터의 여러 forecast origin에 걸쳐 평가 — experiments 참고)
    assert 0.4 <= out["pit"].mean() <= 0.6, out["pit"].mean()      # 편향 없음
    assert out["coverage_model"] >= 0.7, out["coverage_model"]     # 미달피복 아님
    # forecast 불확실성을 반영 → drift를 무시하는 naive(심한 과소피복)를 압도
    assert out["coverage_model"] > out["coverage_naive"], (
        out["coverage_model"], out["coverage_naive"])
    # 예측 MAE도 보고되고 naive보다 작음(drift 반영)
    assert "mae_model" in out and out["mae_model"] >= 0
    assert out["mae_model"] <= out["mae_naive"] + 1e-9
