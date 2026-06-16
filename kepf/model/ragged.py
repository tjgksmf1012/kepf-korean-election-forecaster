"""Ragged(마스킹) 관측 동적 모델 — 시점별 가용 정당 집합 변화를 다룬다.

각 조사 i는 자신이 물어본 블록 부분집합만 관측한다(mask). 안 물어본 블록(아직
출생 전 정당 포함)의 지지는 그 조사의 '기타'(지지정당없음/무응답)로 접힌다.

잠재는 전체 블록 합집합 + '기타' = K개 범주 위의 random-walk. 한 번의 적합으로
전 기간(정당 등장/소멸 포함)을 다룬다. 개명·위성정당은 lineage.canonical_party로
미리 블록 통합한 뒤 사용.
"""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

_FLOOR = 1e-9


def dynamic_model_ragged(time_idx, pollster_idx, y, n_total, mask,
                         K, B, H, T, mode_x=None, active=None):
    tau = numpyro.sample("tau", dist.HalfNormal(0.1))
    theta0 = numpyro.sample("theta0", dist.Normal(jnp.zeros(K), 2.0).to_event(1))
    steps = numpyro.sample("steps", dist.Normal(jnp.zeros((T - 1, K)), 1.0).to_event(2))
    theta = jnp.concatenate(
        [theta0[None, :], theta0[None, :] + jnp.cumsum(tau * steps, axis=0)], axis=0
    )  # (T, K)
    if active is not None:
        # 출생 전/소멸 후 블록은 지지율을 구조적 0으로(큰 음수 offset). 기타(마지막 열)는 항상 활성.
        off = jnp.concatenate([(active - 1.0) * 30.0, jnp.zeros((T, 1))], axis=1)
        theta = theta + off
    numpyro.deterministic("theta", theta)

    sigma_house = numpyro.sample("sigma_house", dist.HalfNormal(1.0))
    house_raw = numpyro.sample("house_raw", dist.Normal(jnp.zeros((H, K)), sigma_house).to_event(2))
    house = house_raw - house_raw.mean(axis=0, keepdims=True)
    numpyro.deterministic("house", house)

    logits = theta[time_idx] + house[pollster_idx]      # (I, K)
    if mode_x is not None:
        beta_raw = numpyro.sample("beta_raw", dist.Normal(jnp.zeros(K), 1.0).to_event(1))
        beta = beta_raw - beta_raw.mean()
        numpyro.deterministic("beta", beta)
        logits = logits + mode_x[:, None] * beta[None, :]

    p = jax.nn.softmax(logits, axis=1)                  # (I, K) — 전체 블록+기타
    pb = p[:, :B]                                        # 블록만
    kept = pb * mask + (1.0 - mask) * _FLOOR            # 안 물어본 블록은 바닥값
    q_other = jnp.clip(1.0 - (pb * mask).sum(axis=1, keepdims=True), _FLOOR, None)
    q = jnp.concatenate([kept, q_other], axis=1)        # (I, B+1=K)
    q = q / q.sum(axis=1, keepdims=True)

    with numpyro.plate("polls", y.shape[0]):
        numpyro.sample("obs", dist.Multinomial(total_count=n_total, probs=q), obs=y)


def fit_dynamic_ragged(time_idx, pollster_idx, y, n_total, mask, K, B, H, T,
                       seed=0, warmup=500, samples=500, mode_x=None, active=None):
    """ragged 동적 모델 NUTS 적합 → 블록+기타 지지율 궤적(share_traj: (T,K)) 등."""
    y = np.asarray(y)
    run_kwargs = dict(
        time_idx=jnp.asarray(np.asarray(time_idx)),
        pollster_idx=jnp.asarray(np.asarray(pollster_idx)),
        y=jnp.asarray(y),
        n_total=jnp.asarray(np.asarray(n_total).reshape(-1)),
        mask=jnp.asarray(np.asarray(mask, dtype=float)),
        K=K, B=B, H=H, T=T,
    )
    if active is not None:
        run_kwargs["active"] = jnp.asarray(np.asarray(active, dtype=float))
    if mode_x is not None:
        x = np.asarray(mode_x, dtype=float)
        x = x - x.mean()
        run_kwargs["mode_x"] = jnp.asarray(x)

    mcmc = MCMC(NUTS(dynamic_model_ragged), num_warmup=warmup,
                num_samples=samples, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging",), **run_kwargs)
    post = mcmc.get_samples()

    share = jax.nn.softmax(post["theta"], axis=-1).mean(axis=0)  # (T, K)
    out = {
        "share_traj": np.asarray(share),
        "house": np.asarray(post["house"].mean(axis=0)),
        "tau": float(post["tau"].mean()),
        "n_divergences": int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
        "samples": post,
    }
    if "beta" in post:
        out["beta"] = np.asarray(post["beta"].mean(axis=0))
    return out
