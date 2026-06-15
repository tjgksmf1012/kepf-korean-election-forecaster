"""실데이터 보정 평가: rolling forecast origin에 걸친 held-out 폴 커버리지.

여러 cutoff(origin)에서 단기(horizon) 예측을 모아 잠재경로 상관을 제거하고
80%/50% 예측구간의 실제 커버리지를 측정한다(모델 vs naive). 잘 보정됐다면
80% 구간이 실제로 ~80%를 덮어야 한다.

재현: `.venv/Scripts/python.exe -m experiments.calibration_real`
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

import numpy as np
import pandas as pd

from kepf import config
from kepf.model.design import build_design
from kepf.eval.calibration import holdout_coverage

MAIN_PARTIES = ["더불어민주당", "국민의힘", "조국혁신당", "개혁신당", "진보당"]


def run(start="2025-01-01", end="2025-06-03", horizon=14,
        origins_every=10, warmup=400, samples=400):
    df = pd.read_parquet(config.DATA_PROCESSED / "party_support.parquet")
    d = build_design(df, start, end, main_parties=MAIN_PARTIES)
    focal = d["parties"].index("더불어민주당")
    T = d["T"]

    cutoffs = list(range(30, T - horizon, origins_every))
    print(f"=== calibration | {start}~{end} | polls={d['n_polls']}, T={T} "
          f"| horizon={horizon}d | origins={len(cutoffs)} | focal=DPK ===")

    rows = []
    for c in cutoffs:
        try:
            for lvl in (0.5, 0.8):
                o = holdout_coverage(d, cutoff_day=c, focal_idx=focal, level=lvl,
                                     seed=0, warmup=warmup, samples=samples,
                                     horizon_days=horizon)
                rows.append((c, lvl, o["coverage_model"], o["coverage_naive"],
                             o["n_test"], o["pit"]))
        except ValueError:
            continue

    def pooled(lvl):
        sel = [r for r in rows if r[1] == lvl]
        nt = sum(r[4] for r in sel)
        cm = sum(r[2] * r[4] for r in sel) / nt
        cn = sum(r[3] * r[4] for r in sel) / nt
        pit = np.concatenate([r[5] for r in sel]) if sel else np.array([])
        return cm, cn, nt, pit

    for lvl in (0.5, 0.8):
        cm, cn, nt, pit = pooled(lvl)
        print(f"\n[level {lvl:.0%}]  pooled coverage:  model={cm:.3f}  naive={cn:.3f}  "
              f"(n_test={nt})")
        if lvl == 0.8:
            hist = np.histogram(pit, bins=10, range=(0, 1))[0]
            print("  PIT histogram(10 bins, uniform=calibrated):", hist.tolist(),
                  f"mean={pit.mean():.3f}")
    return rows


if __name__ == "__main__":
    run()
