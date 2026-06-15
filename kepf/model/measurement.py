"""정적 베이지안 측정모델.

잠재 지지율(theta) + 기관 편향(house effect) + 연속 조사방식 편향(mode-mix beta)을
여론조사 카운트로부터 추정한다. 시간 동역학은 아직 없다(SP2 다음 슬라이스).
softmax 관측 + Multinomial 우도.

식별성:
- house는 기관 축으로 sum-to-zero(평균 0) → theta가 '평균 기관' 기준 잠재 지지율.
- beta(조사방식 효과)는 정당 축으로 sum-to-zero, 중심화한 mode covariate에 대한 계수
  → theta는 '평균 조사방식' 기준. (softmax는 상수 가산 불변.)
"""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS


def measurement_model(pollster_idx, counts, n_total, P, H, mode_x=None):
    theta = numpyro.sample("theta", dist.Normal(jnp.zeros(P), 2.0).to_event(1))
    sigma_house = numpyro.sample("sigma_house", dist.HalfNormal(1.0))
    house_raw = numpyro.sample(
        "house_raw",
        dist.Normal(jnp.zeros((H, P)), sigma_house).to_event(2),
    )
    house = house_raw - house_raw.mean(axis=0, keepdims=True)  # 기관 축 sum-to-zero
    numpyro.deterministic("house", house)

    logits = theta[None, :] + house[pollster_idx]              # (I, P)

    if mode_x is not None:
        beta_raw = numpyro.sample("beta_raw", dist.Normal(jnp.zeros(P), 1.0).to_event(1))
        beta = beta_raw - beta_raw.mean()                      # 정당 축 sum-to-zero
        numpyro.deterministic("beta", beta)
        logits = logits + mode_x[:, None] * beta[None, :]

    probs = jax.nn.softmax(logits, axis=-1)
    with numpyro.plate("polls", counts.shape[0]):
        numpyro.sample(
            "obs",
            dist.Multinomial(total_count=n_total, probs=probs),
            obs=counts,
        )


def fit_measurement(pollster_idx, counts, n_total, P, H,
                    seed=0, warmup=500, samples=500, mode_x=None):
    """측정모델 NUTS 적합 → 잠재 지지율(share)·house·(있으면)beta 사후평균 반환.

    mode_x: 조사별 조사방식 covariate(예: ARS 비중 0~1). 내부에서 중심화한다.
    """
    counts = np.asarray(counts)
    n_arr = np.asarray(n_total).reshape(-1)  # Multinomial total_count: (I,)

    run_kwargs = dict(
        pollster_idx=jnp.asarray(pollster_idx),
        counts=jnp.asarray(counts),
        n_total=jnp.asarray(n_arr),
        P=P, H=H,
    )
    if mode_x is not None:
        x = np.asarray(mode_x, dtype=float)
        x = x - x.mean()  # 중심화 → theta는 '평균 조사방식' 기준
        run_kwargs["mode_x"] = jnp.asarray(x)

    mcmc = MCMC(NUTS(measurement_model), num_warmup=warmup,
                num_samples=samples, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging",), **run_kwargs)
    post = mcmc.get_samples()

    share_draws = jax.nn.softmax(post["theta"], axis=-1)
    out = {
        "share": np.asarray(share_draws.mean(axis=0)),
        "share_q05": np.asarray(jnp.quantile(share_draws, 0.05, axis=0)),
        "share_q95": np.asarray(jnp.quantile(share_draws, 0.95, axis=0)),
        "theta": np.asarray(post["theta"].mean(axis=0)),
        "house": np.asarray(post["house"].mean(axis=0)),
        "n_divergences": int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
        "samples": post,
    }
    if "beta" in post:
        out["beta"] = np.asarray(post["beta"].mean(axis=0))
        out["beta_q05"] = np.asarray(jnp.quantile(post["beta"], 0.05, axis=0))
        out["beta_q95"] = np.asarray(jnp.quantile(post["beta"], 0.95, axis=0))
    return out
