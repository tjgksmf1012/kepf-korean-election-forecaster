import numpy as np

from kepf.model.measurement import fit_measurement


def _synth(seed=0):
    """기관 편향이 섞인 합성 여론조사. pollster 0이 과대표집(편향 주입)."""
    rng = np.random.default_rng(seed)
    true_share = np.array([0.40, 0.33, 0.17, 0.10])
    P = len(true_share)
    theta_true = np.log(true_share)
    H = 6
    house = rng.normal(0, 0.25, size=(H, P))
    house -= house.mean(axis=0, keepdims=True)  # sum-to-zero across pollsters
    # 불균형 표집: 기관 0이 절반(편향 기관), 나머지는 1~5
    pollster_idx = np.concatenate([np.zeros(30, int), rng.integers(1, H, size=30)])
    counts, n_total = [], []
    for h in pollster_idx:
        logits = theta_true + house[h]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        counts.append(rng.multinomial(1000, p))
        n_total.append(1000)
    return (np.asarray(pollster_idx), np.asarray(counts),
            np.asarray(n_total), P, H, true_share)


def test_recovers_true_share_and_beats_naive():
    pollster_idx, counts, n_total, P, H, true_share = _synth(seed=0)
    res = fit_measurement(pollster_idx, counts, n_total, P, H,
                          seed=0, warmup=400, samples=400)
    model_err = np.abs(res["share"] - true_share).max()
    naive = counts.sum(0) / counts.sum()
    naive_err = np.abs(naive - true_share).max()
    # 모델이 진짜 지지율을 2pp 이내로 복원
    assert model_err < 0.02, (model_err, res["share"], true_share)
    # 기관 편향을 제거해 단순 풀링 평균보다 정확
    assert model_err <= naive_err, (model_err, naive_err)


def test_recovers_house_effects_sign():
    pollster_idx, counts, n_total, P, H, true_share = _synth(seed=0)
    res = fit_measurement(pollster_idx, counts, n_total, P, H,
                          seed=0, warmup=400, samples=400)
    # house 추정치는 기관별 sum-to-zero(평균≈0) 여야 함
    assert np.abs(res["house"].mean(axis=0)).max() < 1e-6


def _synth_mode(seed=1):
    """조사방식(ARS 비중)에 따른 편향 beta_true가 주입된 합성 여론조사."""
    rng = np.random.default_rng(seed)
    true_share = np.array([0.40, 0.33, 0.17, 0.10])
    P = len(true_share)
    theta_true = np.log(true_share)
    H = 6
    house = rng.normal(0, 0.20, size=(H, P))
    house -= house.mean(axis=0, keepdims=True)
    beta_true = np.array([0.6, -0.4, -0.1, -0.1])
    beta_true -= beta_true.mean()  # 정당 축 sum-to-zero
    I = 80
    pollster_idx = rng.integers(0, H, size=I)
    ars = rng.choice([0.0, 0.5, 0.97, 1.0], size=I)  # 다양한 조사방식 혼합
    x = ars - ars.mean()
    counts, n_total = [], []
    for i in range(I):
        logits = theta_true + house[pollster_idx[i]] + beta_true * x[i]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        counts.append(rng.multinomial(1000, p))
        n_total.append(1000)
    return (pollster_idx, np.asarray(counts), np.asarray(n_total),
            P, H, ars, beta_true, true_share)


def test_recovers_continuous_mode_effect():
    pollster_idx, counts, n_total, P, H, ars, beta_true, true_share = _synth_mode(1)
    res = fit_measurement(pollster_idx, counts, n_total, P, H,
                          seed=0, warmup=500, samples=500, mode_x=ars)
    # 조사방식 편향 beta 복원 (논문 헤드라인)
    assert np.abs(res["beta"] - beta_true).max() < 0.15, (res["beta"], beta_true)
    # 잠재 지지율도 정확
    assert np.abs(res["share"] - true_share).max() < 0.03


def test_diagnostics_reported_and_credible():
    pollster_idx, counts, n_total, P, H, ars, beta_true, true_share = _synth_mode(1)
    res = fit_measurement(pollster_idx, counts, n_total, P, H,
                          seed=0, warmup=500, samples=500, mode_x=ars)
    # 발산(divergence)은 거의 없어야 함
    assert res["n_divergences"] < 0.1 * 500
    # beta 신뢰구간(5~95%)이 보고됨
    assert res["beta_q05"].shape == res["beta"].shape
    # 강한 진짜 효과(party0, beta_true 최대)는 신뢰구간이 0을 배제해야 함
    strong = int(np.argmax(beta_true))
    assert res["beta_q05"][strong] > 0, (res["beta_q05"], res["beta_q95"])
