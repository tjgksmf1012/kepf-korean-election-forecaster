"""전 기간 동적 적합 후 정당별 지지율 궤적(평균+80% 밴드)을 CSV로 저장.

재현: `.venv/Scripts/python.exe -m experiments.save_trajectory`
출력: data_processed/trajectory_full.csv  (date, party, mean, lo, hi)
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

import numpy as np
import pandas as pd

from kepf import config
from kepf.model.design import build_design
from kepf.model.dynamic import fit_dynamic

MAIN = ["더불어민주당", "국민의힘", "조국혁신당", "개혁신당", "진보당"]
LAB = {"더불어민주당": "DPK", "국민의힘": "PPP", "조국혁신당": "Cho",
       "개혁신당": "Reform", "진보당": "Jinbo", "기타": "Other"}


def run(start="2024-04-11", end="2026-06-05", freq_days=7, warmup=400, samples=400):
    df = pd.read_parquet(config.DATA_PROCESSED / "party_support.parquet")
    d = build_design(df, start, end, main_parties=MAIN, freq_days=freq_days)
    res = fit_dynamic(d["time_idx"], d["pollster_idx"], d["counts"], d["n_total"],
                      d["P"], d["H"], d["T"], seed=0, warmup=warmup,
                      samples=samples, mode_x=d["mode_x"])
    share = jax.nn.softmax(res["samples"]["theta"], axis=-1)  # (S,T,P)
    mean = np.asarray(share.mean(0))
    lo = np.asarray(np.quantile(share, 0.10, axis=0))
    hi = np.asarray(np.quantile(share, 0.90, axis=0))
    start_ts = pd.Timestamp(start)

    rows = []
    for t in range(d["T"]):
        date = (start_ts + pd.Timedelta(days=t * freq_days)).date()
        for j, party in enumerate(d["parties"]):
            rows.append({"date": date, "party": LAB.get(party, party),
                         "mean": round(mean[t, j] * 100, 2),
                         "lo": round(lo[t, j] * 100, 2),
                         "hi": round(hi[t, j] * 100, 2)})
    out = config.DATA_PROCESSED / "trajectory_full.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"saved {out} | T={d['T']} weeks, polls={d['n_polls']}, div={res['n_divergences']}")


if __name__ == "__main__":
    run()
