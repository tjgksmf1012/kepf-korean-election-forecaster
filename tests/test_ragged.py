import numpy as np

from kepf.model.ragged import fit_dynamic_ragged


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _synth_ragged(seed=5, birth=20):
    """B=3 블록 + 기타. 블록2는 birth주차부터만 조사에 등장(늦은 출생)."""
    rng = np.random.default_rng(seed)
    B, K, T, H = 3, 4, 40, 4
    tau = 0.05
    theta = np.zeros((T, K))
    theta[0] = np.log(np.array([0.40, 0.35, 0.10, 0.15]))  # 블록0,1,2,기타
    for t in range(1, T):
        theta[t] = theta[t - 1] + rng.normal(0, tau, size=K)
    house = rng.normal(0, 0.10, size=(H, K))
    house -= house.mean(axis=0, keepdims=True)

    I = 240
    t_idx = rng.integers(0, T, size=I)
    pid = rng.integers(0, H, size=I)
    y, mask, n_total = [], [], []
    for i in range(I):
        born = t_idx[i] >= birth
        m = np.array([1.0, 1.0, 1.0 if born else 0.0])
        p = _softmax(theta[t_idx[i]] + house[pid[i]])      # (K,)
        pb = p[:B]
        kept = pb * m
        q = np.append(kept, 1.0 - kept.sum())
        q = np.clip(q, 1e-12, None); q /= q.sum()
        y.append(rng.multinomial(1000, q))
        mask.append(m); n_total.append(1000)
    true_share = _softmax(theta)                            # (T, K)
    return (np.asarray(t_idx), np.asarray(pid), np.asarray(y), np.asarray(n_total),
            np.asarray(mask), K, B, H, T, birth, true_share)


def test_ragged_recovers_late_born_party():
    t_idx, pid, y, n, mask, K, B, H, T, birth, true_share = _synth_ragged(5)
    res = fit_dynamic_ragged(t_idx, pid, y, n, mask, K, B, H, T,
                             seed=0, warmup=500, samples=500)
    assert res["n_divergences"] < 0.15 * 500
    # 항상 관측된 블록0,1은 전 구간 복원
    mae01 = np.abs(res["share_traj"][:, :2] - true_share[:, :2]).mean()
    assert mae01 < 0.05, mae01
    # 늦게 출생한 블록2는 출생 이후 구간에서 복원
    mae2 = np.abs(res["share_traj"][birth:, 2] - true_share[birth:, 2]).mean()
    assert mae2 < 0.06, mae2


def test_ragged_birth_mask_forces_prebirth_zero():
    t_idx, pid, y, n, mask, K, B, H, T, birth, true_share = _synth_ragged(5)
    active = np.ones((T, B))
    active[:birth, 2] = 0.0  # 블록2는 birth주차부터만 활성
    res = fit_dynamic_ragged(t_idx, pid, y, n, mask, K, B, H, T,
                             seed=0, warmup=500, samples=500, active=active)
    # 출생 전 블록2 지지율은 구조적 0
    assert res["share_traj"][:birth, 2].max() < 0.01, res["share_traj"][:birth, 2].max()
    # 출생 후엔 여전히 복원
    assert np.abs(res["share_traj"][birth:, 2] - true_share[birth:, 2]).mean() < 0.06
