"""정적 베이지안 측정모델.

잠재 지지율(theta) + 기관 편향(house effect)을 여론조사 카운트로부터 추정한다.
시간 동역학은 아직 없다(SP2 다음 슬라이스). softmax 관측 + Multinomial 우도.

식별성: house는 기관 축으로 sum-to-zero(평균 0)로 제약 → theta가 '평균 기관'
기준 잠재 지지율, house는 기관별 편차. (softmax는 상수 가산에 불변이므로 정당
축 제약은 불필요.)
"""
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS


def measurement_model(pollster_idx, counts, n_total, P, H):
    theta = numpyro.sample("theta", dist.Normal(jnp.zeros(P), 2.0).to_event(1))
    sigma_house = numpyro.sample("sigma_house", dist.HalfNormal(1.0))
    house_raw = numpyro.sample(
        "house_raw",
        dist.Normal(jnp.zeros((H, P)), sigma_house).to_event(2),
    )
    # 기관 축 sum-to-zero
    house = house_raw - house_raw.mean(axis=0, keepdims=True)
    numpyro.deterministic("house", house)

    logits = theta[None, :] + house[pollster_idx]      # (I, P)
    probs = jax.nn.softmax(logits, axis=-1)
    with numpyro.plate("polls", counts.shape[0]):
        numpyro.sample(
            "obs",
            dist.Multinomial(total_count=n_total, probs=probs),
            obs=counts,
        )


def fit_measurement(pollster_idx, counts, n_total, P, H,
                    seed=0, warmup=500, samples=500):
    """측정모델 NUTS 적합 → 잠재 지지율(share)·house 사후평균 반환."""
    counts = np.asarray(counts)
    # Multinomial total_count는 조사(batch)별 1개 → (I,) 형태
    n_arr = np.asarray(n_total).reshape(-1)
    mcmc = MCMC(NUTS(measurement_model), num_warmup=warmup,
                num_samples=samples, progress_bar=False)
    mcmc.run(
        jax.random.PRNGKey(seed),
        pollster_idx=jnp.asarray(pollster_idx),
        counts=jnp.asarray(counts),
        n_total=jnp.asarray(n_arr),
        P=P, H=H,
    )
    post = mcmc.get_samples()
    # 지지율은 softmax(theta)의 사후평균(정당 비례)
    share = np.asarray(jax.nn.softmax(post["theta"], axis=-1).mean(axis=0))
    house = np.asarray(post["house"].mean(axis=0))
    return {
        "share": share,
        "theta": np.asarray(post["theta"].mean(axis=0)),
        "house": house,
        "samples": post,
    }
