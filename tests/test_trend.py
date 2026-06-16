import numpy as np

from kepf.model.dynamic import fit_dynamic


def _synth_trend(seed=7):
    """블록0이 선형 추세로 상승하는 합성 시계열. 폴은 cutoff 이전만(이후는 forecast)."""
    rng = np.random.default_rng(seed)
    P, T, H = 3, 40, 4
    t = np.arange(T)
    theta = np.zeros((T, P))
    theta[:, 0] = np.log(0.35) + 0.020 * t   # 상승 추세
    theta[:, 1] = np.log(0.40) - 0.010 * t
    theta[:, 2] = np.log(0.25) - 0.010 * t
    house = rng.normal(0, 0.10, size=(H, P))
    house -= house.mean(axis=0, keepdims=True)
    cutoff = 25
    I = 150
    t_idx = rng.integers(0, cutoff, size=I)
    pid = rng.integers(0, H, size=I)
    counts, n_total = [], []
    for i in range(I):
        lo = theta[t_idx[i]] + house[pid[i]]
        p = np.exp(lo - lo.max())
        p /= p.sum()
        counts.append(rng.multinomial(800, p))
        n_total.append(800)
    ts = np.exp(theta - theta.max(1, keepdims=True))
    ts /= ts.sum(1, keepdims=True)
    return (t_idx, pid, np.asarray(counts), np.asarray(n_total), P, H, T, cutoff, ts)


def test_llt_forecasts_trend_better_than_rw():
    t_idx, pid, counts, n, P, H, T, cutoff, true_share = _synth_trend(7)
    rw = fit_dynamic(t_idx, pid, counts, n, P, H, T, seed=0, warmup=600, samples=600, trend=False)
    llt = fit_dynamic(t_idx, pid, counts, n, P, H, T, seed=0, warmup=600, samples=600, trend=True)
    fc = slice(cutoff, T)  # forecast(외삽) 구간
    mae_rw = np.abs(rw["share_traj"][fc, 0] - true_share[fc, 0]).mean()
    mae_llt = np.abs(llt["share_traj"][fc, 0] - true_share[fc, 0]).mean()
    assert llt["n_divergences"] < 0.2 * 600
    # LLT가 상승 추세를 외삽해 forecast 오차가 더 작아야 함
    assert mae_llt < mae_rw, (mae_llt, mae_rw)
