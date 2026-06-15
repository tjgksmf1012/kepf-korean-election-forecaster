"""동적 상태공간 모델을 NESDC 정당지지도 한 구간에 적합.

시간가변 잠재 지지율 궤적 + 전 구간 풀링한 조사방식/기관 편향을 출력한다.
재현: `.venv/Scripts/python.exe -m experiments.fit_dynamic_window`

주의: Windows jaxlib DLL 초기화 때문에 jax를 가장 먼저 import한다.
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

import numpy as np
import pandas as pd

from kepf import config
from kepf.model.design import build_design
from kepf.model.dynamic import fit_dynamic

MAIN_PARTIES = ["더불어민주당", "국민의힘", "조국혁신당", "개혁신당", "진보당"]
LAB = {"더불어민주당": "DPK", "국민의힘": "PPP", "조국혁신당": "Cho",
       "개혁신당": "Reform", "진보당": "Jinbo", "기타": "Other"}


def run(start="2025-03-01", end="2025-06-03", warmup=500, samples=500, seed=0,
        freq_days=1):
    df = pd.read_parquet(config.DATA_PROCESSED / "party_support.parquet")
    d = build_design(df, start, end, main_parties=MAIN_PARTIES, freq_days=freq_days)
    res = fit_dynamic(d["time_idx"], d["pollster_idx"], d["counts"], d["n_total"],
                      d["P"], d["H"], d["T"], seed=seed, warmup=warmup,
                      samples=samples, mode_x=d["mode_x"])
    parties = d["parties"]
    start_ts = pd.Timestamp(start)

    print(f"=== {start}~{end} | polls={d['n_polls']}, pollsters={d['H']}, "
          f"days(T)={d['T']} | tau={res['tau']:.4f}, div={res['n_divergences']} ===")

    print("\n[latent share trajectory] (DPK / PPP at sampled dates)")
    dm, pp = parties.index("더불어민주당"), parties.index("국민의힘")
    for t in np.linspace(0, d["T"] - 1, 8).astype(int):
        date = (start_ts + pd.Timedelta(days=int(t) * freq_days)).date()
        print(f"  {date}  DPK={res['share_traj'][t, dm]*100:5.1f}%  "
              f"PPP={res['share_traj'][t, pp]*100:5.1f}%")

    print("\n[pooled ARS mode-mix bias beta] (90% CI; * excludes 0)")
    for i in np.argsort(-res["beta"]):
        lo, hi = res["beta_q05"][i], res["beta_q95"][i]
        star = "*" if (lo > 0 or hi < 0) else " "
        print(f"  {LAB[parties[i]]:7s} beta={res['beta'][i]:+.3f}  [{lo:+.3f}, {hi:+.3f}] {star}")

    print("\n[pooled pollster house effects] (top by poll count; DPK/PPP; logit)")
    pc = pd.Series(d["pollster_idx"]).value_counts()
    for pidx in pc.index[:6]:
        nm = d["pollsters"][pidx]
        print(f"  n={pc[pidx]:2d}  DPK={res['house'][pidx, dm]:+.3f}  "
              f"PPP={res['house'][pidx, pp]:+.3f}   ({nm})")
    return res


if __name__ == "__main__":
    run()
