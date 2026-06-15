import numpy as np

from kepf.model.dynamic import fit_dynamic


def _synth_dynamic(seed=2):
    """random-walk로 움직이는 잠재 지지율 + 기관 편향이 섞인 합성 시계열."""
    rng = np.random.default_rng(seed)
    P, T, H = 3, 45, 4
    tau_true = 0.05
    theta_true = np.zeros((T, P))
    theta_true[0] = np.log(np.array([0.45, 0.40, 0.15]))
    for t in range(1, T):
        theta_true[t] = theta_true[t - 1] + rng.normal(0, tau_true, size=P)
    house = rng.normal(0, 0.15, size=(H, P))
    house -= house.mean(axis=0, keepdims=True)

    I = 160
    t_idx = rng.integers(0, T, size=I)
    pid = rng.integers(0, H, size=I)
    counts, n_total = [], []
    for i in range(I):
        logits = theta_true[t_idx[i]] + house[pid[i]]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        counts.append(rng.multinomial(800, p))
        n_total.append(800)
    true_share = np.exp(theta_true - theta_true.max(axis=1, keepdims=True))
    true_share /= true_share.sum(axis=1, keepdims=True)
    return (t_idx, pid, np.asarray(counts), np.asarray(n_total), P, H, T, true_share)


def test_recovers_latent_trajectory():
    t_idx, pid, counts, n_total, P, H, T, true_share = _synth_dynamic(2)
    res = fit_dynamic(t_idx, pid, counts, n_total, P, H, T,
                      seed=0, warmup=500, samples=500)
    # 깨끗한 수렴
    assert res["n_divergences"] < 0.15 * 500
    # 궤적 전체 평균 절대오차가 작음
    mae = np.abs(res["share_traj"] - true_share).mean()
    assert mae < 0.05, mae
    # 시간을 실제로 추적(평탄 평균이 아니라): 최대 정당 궤적이 진짜와 상관
    p0_corr = np.corrcoef(res["share_traj"][:, 0], true_share[:, 0])[0, 1]
    assert p0_corr > 0.5, p0_corr


def test_house_sum_to_zero():
    t_idx, pid, counts, n_total, P, H, T, true_share = _synth_dynamic(2)
    res = fit_dynamic(t_idx, pid, counts, n_total, P, H, T,
                      seed=0, warmup=400, samples=400)
    assert np.abs(res["house"].mean(axis=0)).max() < 1e-6
