"""mode항 model comparison — 조사방식(ARS) 항이 out-of-sample 예측을 개선하는가?

무응답(기타) 지분의 held-out 예측을 mode ON/OFF로 비교한다. ARS↔무응답이 가장
큰 효과이므로, mode를 알면 무응답 지분 예측이 좋아져야 한다(MAE↓). 헤드라인
mode-bias 발견의 *예측적 가치*를 입증.

재현: `.venv/Scripts/python.exe -m experiments.mode_comparison`
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

import numpy as np
import pandas as pd

from kepf import config
from kepf.model.design import build_design
from kepf.eval.calibration import holdout_coverage

MAIN = ["더불어민주당", "국민의힘", "조국혁신당", "개혁신당", "진보당"]


def run(start="2025-01-01", end="2025-06-03", horizon=14, every=10,
        warmup=400, samples=400):
    df = pd.read_parquet(config.DATA_PROCESSED / "party_support.parquet")
    d = build_design(df, start, end, main_parties=MAIN)
    focal = d["parties"].index("기타")
    cutoffs = list(range(30, d["T"] - horizon, every))
    print(f"=== mode comparison (focal=무응답/기타) | {start}~{end} "
          f"| origins={len(cutoffs)}, horizon={horizon}d ===")

    rows = {True: [], False: []}
    for c in cutoffs:
        for use_mode in (True, False):
            try:
                o = holdout_coverage(d, cutoff_day=c, focal_idx=focal, level=0.8,
                                     seed=0, warmup=warmup, samples=samples,
                                     horizon_days=horizon, use_mode=use_mode)
                rows[use_mode].append((o["mae_model"], o["coverage_model"], o["n_test"]))
            except ValueError:
                continue

    def pooled(use_mode):
        sel = rows[use_mode]
        nt = sum(r[2] for r in sel)
        mae = sum(r[0] * r[2] for r in sel) / nt
        cov = sum(r[1] * r[2] for r in sel) / nt
        return mae, cov, nt

    mae_on, cov_on, nt = pooled(True)
    mae_off, cov_off, _ = pooled(False)
    print(f"\n  mode ON : MAE={mae_on*100:.2f}pp  coverage80={cov_on:.3f}")
    print(f"  mode OFF: MAE={mae_off*100:.2f}pp  coverage80={cov_off:.3f}")
    print(f"  → improvement: {(mae_off-mae_on)*100:+.2f}pp MAE  (n_test={nt})")
    print("  mode항이 무응답 예측을 개선하면 ON의 MAE가 더 낮아야 함.")


if __name__ == "__main__":
    run()
