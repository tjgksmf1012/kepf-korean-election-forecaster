"""Held-out 폴 예측 보정(calibration) 검증.

시점 cutoff 이전 폴로 동적 모델을 적합하고, 이후(held-out) 폴의 *보고 지지율*을
예측한다. 예측분포 = 잠재 상태 forecast 불확실성(random-walk 전진) + 표본추출 노이즈.

지표: 중심 예측구간(level)이 실제 보고값을 명목 비율로 덮는가(coverage)와 PIT.
비교군(naive): cutoff까지 풀링한 지지율 + 표본추출 노이즈만(forecast 불확실성 무시).
"""
import numpy as np

from kepf.model.dynamic import fit_dynamic


def _softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def holdout_coverage(design: dict, cutoff_day: int, focal_idx: int,
                     level: float = 0.8, seed: int = 0,
                     warmup: int = 500, samples: int = 500,
                     horizon_days: int | None = None, use_mode: bool = True) -> dict:
    time_idx = np.asarray(design["time_idx"])
    pollster_idx = np.asarray(design["pollster_idx"])
    counts = np.asarray(design["counts"])
    n_total = np.asarray(design["n_total"]).reshape(-1)
    mode_x = np.asarray(design["mode_x"], dtype=float)
    P, H, T = design["P"], design["H"], design["T"]

    train = time_idx <= cutoff_day
    # held-out: cutoff 이후(+ 선택적 예측지평 내) + 학습에서 본 기관만(house 식별)
    after = time_idx > cutoff_day
    if horizon_days is not None:
        after = after & (time_idx <= cutoff_day + horizon_days)
    seen = set(pollster_idx[train].tolist())
    test = after & np.array([h in seen for h in pollster_idx])
    if train.sum() < 5 or test.sum() < 3:
        raise ValueError(f"학습/검정 폴 부족: train={int(train.sum())}, test={int(test.sum())}")

    mean_x = mode_x[train].mean()
    res = fit_dynamic(time_idx[train], pollster_idx[train], counts[train],
                      n_total[train], P, H, T, seed=seed, warmup=warmup,
                      samples=samples,
                      mode_x=(mode_x[train] - mean_x) if use_mode else None)
    post = res["samples"]
    theta = np.asarray(post["theta"])                     # (S, T, P)
    house = np.asarray(post["house"])                     # (S, H, P)
    beta = np.asarray(post["beta"]) if "beta" in post else None  # (S, P)

    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    rng = np.random.default_rng(seed)
    naive_p = counts[train][:, focal_idx].sum() / counts[train].sum()

    cov_m = cov_n = 0
    pits = []
    ae_m = ae_n = 0.0  # 예측 평균의 절대오차 누적
    test_ix = np.where(test)[0]
    for i in test_ix:
        t, h, n = int(time_idx[i]), int(pollster_idx[i]), int(n_total[i])
        logit = theta[:, t, :] + house[:, h, :]           # (S, P)
        if beta is not None:
            logit = logit + beta * (mode_x[i] - mean_x)
        p = _softmax(logit, axis=1)[:, focal_idx]          # (S,)
        draws = rng.binomial(n, p) / n                     # 예측 보고 지지율 (S,)
        lo, hi = np.quantile(draws, [lo_q, hi_q])
        actual = counts[i, focal_idx] / n_total[i]
        cov_m += int(lo <= actual <= hi)
        pits.append(float((draws <= actual).mean()))
        ae_m += abs(float(p.mean()) - actual)

        ndraws = rng.binomial(n, naive_p, size=400) / n
        nlo, nhi = np.quantile(ndraws, [lo_q, hi_q])
        cov_n += int(nlo <= actual <= nhi)
        ae_n += abs(naive_p - actual)

    n_test = int(test.sum())
    return {
        "coverage_model": cov_m / n_test,
        "coverage_naive": cov_n / n_test,
        "mae_model": ae_m / n_test,       # 예측 평균 |오차| (지분, 0~1)
        "mae_naive": ae_n / n_test,
        "n_test": n_test,
        "n_train": int(train.sum()),
        "level": level,
        "pit": np.asarray(pits),
        "n_divergences": res["n_divergences"],
    }
