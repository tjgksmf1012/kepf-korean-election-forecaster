"""대시보드용 결과 precompute — 무거운 MCMC를 1회 실행해 산출물을 캐시한다.

전 기간 ragged 적합 → 궤적(평균+80% 밴드)·조사방식 편향(beta+CI)·기관 house
effect·요약을 data_processed/dashboard/ 에 저장. 대시보드는 이 캐시만 읽는다.

재현: `.venv/Scripts/python.exe -m kepf.app.precompute`
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

import json
from datetime import datetime

import numpy as np
import pandas as pd

from kepf import config
from kepf.model.design import build_ragged_design
from kepf.model.ragged import fit_dynamic_ragged

BLOCS = ["더불어민주당", "국민의힘", "조국혁신당", "개혁신당", "진보당", "정의당", "새로운미래"]
OUT = config.DATA_PROCESSED / "dashboard"


def run(start="2023-10-29", end="2026-06-05", freq_days=7, warmup=400, samples=400):
    df = pd.read_parquet(config.DATA_PROCESSED / "party_support.parquet")
    d = build_ragged_design(df, start, end, blocs=BLOCS, freq_days=freq_days)
    res = fit_dynamic_ragged(d["time_idx"], d["pollster_idx"], d["y"], d["n_total"],
                             d["mask"], d["K"], d["B"], d["H"], d["T"],
                             seed=0, warmup=warmup, samples=samples,
                             mode_x=d["mode_x"], active=d["active"])
    OUT.mkdir(parents=True, exist_ok=True)
    cats = BLOCS + ["기타"]
    post = res["samples"]
    share = np.asarray(jax.nn.softmax(post["theta"], axis=-1))  # (S,T,K)
    mean = share.mean(0); lo = np.quantile(share, 0.10, 0); hi = np.quantile(share, 0.90, 0)
    start_ts = pd.Timestamp(start)

    traj = []
    for t in range(d["T"]):
        dt = (start_ts + pd.Timedelta(days=t * freq_days)).date()
        for j, c in enumerate(cats):
            traj.append({"date": dt, "bloc": c, "mean": round(mean[t, j] * 100, 2),
                         "lo": round(lo[t, j] * 100, 2), "hi": round(hi[t, j] * 100, 2)})
    pd.DataFrame(traj).to_csv(OUT / "trajectory.csv", index=False, encoding="utf-8-sig")

    # 최신 시점 사후표본(헤드투헤드·시나리오 인터랙션용; 재적합 없이 계산)
    latest = share[:, -1, :]                                # (S, K)
    thin = latest[:: max(1, latest.shape[0] // 500)]        # ≤500 draws
    pd.DataFrame(thin * 100, columns=cats).to_csv(
        OUT / "latest_samples.csv", index=False, encoding="utf-8-sig")

    beta = np.asarray(post["beta"]); blo = np.quantile(beta, 0.05, 0); bhi = np.quantile(beta, 0.95, 0)
    mode = [{"bloc": cats[j], "beta": round(float(beta[:, j].mean()), 3),
             "lo": round(float(blo[j]), 3), "hi": round(float(bhi[j]), 3),
             "credible": bool(blo[j] > 0 or bhi[j] < 0)} for j in range(d["K"])]
    pd.DataFrame(mode).sort_values("beta", ascending=False).to_csv(
        OUT / "mode_bias.csv", index=False, encoding="utf-8-sig")

    # 강건한 양: 정당 쌍 대조(sum-to-zero 절대값과 달리 블록집합에 불변)
    dpk = cats.index("더불어민주당")
    contrasts = []
    for j, c in enumerate(cats):
        if j == dpk:
            continue
        diff = beta[:, j] - beta[:, dpk]
        clo, chi = float(np.quantile(diff, 0.05)), float(np.quantile(diff, 0.95))
        contrasts.append({"contrast": f"{c} − 더불어민주당", "mean": round(float(diff.mean()), 3),
                          "lo": round(clo, 3), "hi": round(chi, 3),
                          "credible": bool(clo > 0 or chi < 0)})
    pd.DataFrame(contrasts).to_csv(OUT / "mode_contrasts.csv", index=False, encoding="utf-8-sig")

    house = res["house"]  # (H,K)
    dm, pp = cats.index("더불어민주당"), cats.index("국민의힘")
    pc = pd.Series(d["pollster_idx"]).value_counts()
    hrows = [{"pollster": d["pollsters"][i], "n_polls": int(pc[i]),
              "더불어민주당": round(float(house[i, dm]), 3),
              "국민의힘": round(float(house[i, pp]), 3)} for i in pc.index]
    pd.DataFrame(hrows).to_csv(OUT / "house.csv", index=False, encoding="utf-8-sig")

    summary = {"n_polls": int(d["n_polls"]), "n_pollsters": int(d["H"]), "weeks": int(d["T"]),
               "divergences": int(res["n_divergences"]), "tau": round(res["tau"], 4),
               "period": f"{start} ~ {end}", "generated_at": datetime.now().isoformat(timespec="seconds")}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print("precomputed →", OUT, "|", summary)


if __name__ == "__main__":
    run()
