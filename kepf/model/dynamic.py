"""동적 베이지안 상태공간 측정모델.

정적 측정모델(measurement.py)에 시간가변 잠재 지지율을 얹는다:
    theta_t = theta_{t-1} + omega_t,   omega_t ~ Normal(0, tau)   (random walk)
관측은 정적 모델과 동일: softmax(theta_{t_i} + house[h_i] + beta·x_i) → Multinomial.

random walk는 non-centered 파라미터화(steps ~ N(0,1), increment = tau·steps)로
NUTS funnel을 피한다. house/mode는 이제 전 기간 폴을 풀링해 추정한다.
"""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS


def dynamic_model(time_idx, pollster_idx, counts, n_total, P, H, T, mode_x=None):
    tau = numpyro.sample("tau", dist.HalfNormal(0.1))          # 일별 혁신 스케일(logit)
    theta0 = numpyro.sample("theta0", dist.Normal(jnp.zeros(P), 2.0).to_event(1))

    # non-centered random walk
    steps = numpyro.sample("steps", dist.Normal(jnp.zeros((T - 1, P)), 1.0).to_event(2))
    increments = tau * steps
    theta = jnp.concatenate(
        [theta0[None, :], theta0[None, :] + jnp.cumsum(increments, axis=0)], axis=0
    )  # (T, P)
    numpyro.deterministic("theta", theta)

    sigma_house = numpyro.sample("sigma_house", dist.HalfNormal(1.0))
    house_raw = numpyro.sample(
        "house_raw", dist.Normal(jnp.zeros((H, P)), sigma_house).to_event(2)
    )
    house = house_raw - house_raw.mean(axis=0, keepdims=True)
    numpyro.deterministic("house", house)

    logits = theta[time_idx] + house[pollster_idx]
    if mode_x is not None:
        beta_raw = numpyro.sample("beta_raw", dist.Normal(jnp.zeros(P), 1.0).to_event(1))
        beta = beta_raw - beta_raw.mean()
        numpyro.deterministic("beta", beta)
        logits = logits + mode_x[:, None] * beta[None, :]

    probs = jax.nn.softmax(logits, axis=-1)
    with numpyro.plate("polls", counts.shape[0]):
        numpyro.sample("obs", dist.Multinomial(total_count=n_total, probs=probs), obs=counts)


def fit_dynamic(time_idx, pollster_idx, counts, n_total, P, H, T,
                seed=0, warmup=500, samples=500, mode_x=None):
    """동적 모델 NUTS 적합 → 잠재 지지율 궤적(share_traj: (T,P))·house·beta·진단 반환."""
    counts = np.asarray(counts)
    run_kwargs = dict(
        time_idx=jnp.asarray(np.asarray(time_idx)),
        pollster_idx=jnp.asarray(np.asarray(pollster_idx)),
        counts=jnp.asarray(counts),
        n_total=jnp.asarray(np.asarray(n_total).reshape(-1)),
        P=P, H=H, T=T,
    )
    if mode_x is not None:
        x = np.asarray(mode_x, dtype=float)
        x = x - x.mean()
        run_kwargs["mode_x"] = jnp.asarray(x)

    mcmc = MCMC(NUTS(dynamic_model), num_warmup=warmup,
                num_samples=samples, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging",), **run_kwargs)
    post = mcmc.get_samples()

    share_traj = jax.nn.softmax(post["theta"], axis=-1).mean(axis=0)  # (T, P)
    out = {
        "share_traj": np.asarray(share_traj),
        "theta": np.asarray(post["theta"].mean(axis=0)),
        "house": np.asarray(post["house"].mean(axis=0)),
        "tau": float(post["tau"].mean()),
        "n_divergences": int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
        "samples": post,
    }
    if "beta" in post:
        out["beta"] = np.asarray(post["beta"].mean(axis=0))
        out["beta_q05"] = np.asarray(jnp.quantile(post["beta"], 0.05, axis=0))
        out["beta_q95"] = np.asarray(jnp.quantile(post["beta"], 0.95, axis=0))
    return out
