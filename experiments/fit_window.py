"""정적 측정모델을 NESDC 정당지지도 한 시점 창에 적합해 기관·조사방식 편향을 출력.

재현: `.venv/Scripts/python.exe -m experiments.fit_window`  (기본 창 2025-05)

주의: Windows에서 jaxlib DLL 초기화 충돌을 피하려고 jax를 가장 먼저 import한다
(pandas/pyarrow보다 먼저). 다른 import보다 위에 두는 순서를 바꾸지 말 것.
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

import numpy as np
import pandas as pd

from kepf import config
from kepf.model.design import build_design
from kepf.model.measurement import fit_measurement

MAIN_PARTIES = ["더불어민주당", "국민의힘", "조국혁신당", "개혁신당", "진보당"]


def run(start="2025-05-01", end="2025-05-31", warmup=600, samples=600, seed=0):
    df = pd.read_parquet(config.DATA_PROCESSED / "party_support.parquet")
    d = build_design(df, start, end, main_parties=MAIN_PARTIES)
    res = fit_measurement(d["pollster_idx"], d["counts"], d["n_total"],
                          d["P"], d["H"], seed=seed, warmup=warmup,
                          samples=samples, mode_x=d["mode_x"])
    parties = d["parties"]
    naive = d["counts"].sum(0) / d["counts"].sum()

    print(f"=== {start}~{end} | polls={d['n_polls']}, pollsters={d['H']} "
          f"| divergences={res['n_divergences']} ===")
    print("\n[latent share vs naive pooling]")
    for i, pty in enumerate(parties):
        print(f"  {pty:8s} model={res['share'][i]*100:5.1f}%  naive={naive[i]*100:5.1f}%")
    print("\n[ARS mode-mix bias beta] (+ => higher ARS share favors party; logit, sum-to-zero)")
    print("  (90% credible interval; * = excludes 0)")
    for i in np.argsort(-res["beta"]):
        lo, hi = res["beta_q05"][i], res["beta_q95"][i]
        star = "*" if (lo > 0 or hi < 0) else " "
        print(f"  {parties[i]:8s} beta={res['beta'][i]:+.3f}  [{lo:+.3f}, {hi:+.3f}] {star}")
    print("\n[pollster house effects] (top by poll count; 더민주/국힘; logit)")
    pc = pd.Series(d["pollster_idx"]).value_counts()
    dm, kh = parties.index("더불어민주당"), parties.index("국민의힘")
    for pidx in pc.index[:8]:
        print(f"  {d['pollsters'][pidx]:14s} (n={pc[pidx]:2d})  "
              f"더민주={res['house'][pidx, dm]:+.3f}  국힘={res['house'][pidx, kh]:+.3f}")
    return res


if __name__ == "__main__":
    run()
