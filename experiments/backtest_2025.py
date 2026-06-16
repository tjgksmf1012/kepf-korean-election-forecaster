"""2025 대선 선거결과 백테스트 — 후보 투표의향 폴로 적합 → 선거일 예측 vs 실제 개표.

데이터: data_raw/candidate/2025_pre_polls.csv (위키백과 집계표 파싱, 5/11~5/20).
조사방식 메타가 없어 mode 항은 끔(forecast 검증 전용). 표본수는 1000 가정.

재현: `.venv/Scripts/python.exe -m experiments.backtest_2025`
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

import numpy as np
import pandas as pd

from kepf import config
from kepf.model.dynamic import fit_dynamic

CANDS = ["이재명", "김문수", "이준석", "기타"]
# NEC 공식 개표결과(%) — 이준석 8.34 (이재명 49.42, 김문수 41.15)
ACTUAL = {"이재명": 49.42, "김문수": 41.15, "이준석": 8.34}
# 방송3사(KBS·MBC·SBS) 출구조사 2025-06-03 — 비교용
EXIT_3SA = {"이재명": 51.7, "김문수": 39.3, "이준석": 7.7}
ELECTION = pd.Timestamp("2025-06-03")


def _renorm3(d):
    a = np.array([d[c] for c in CANDS[:3]], dtype=float)
    return a / a.sum() * 100


def run(start="2025-05-08", warmup=600, samples=600, seed=0, n_assumed=1000):
    df = pd.read_csv(config.DATA_RAW / "candidate" / "2025_pre_polls.csv")
    df["date"] = pd.to_datetime(df["date"])
    start_ts = pd.Timestamp(start)
    T = int((ELECTION - start_ts).days) + 1

    time_idx = (df["date"] - start_ts).dt.days.to_numpy()
    pollsters = df["pollster"].astype(str).to_numpy()
    uniq = sorted(set(pollsters))
    pid = np.array([uniq.index(p) for p in pollsters])
    shares = df[CANDS].fillna(0.0).clip(lower=0).to_numpy()
    counts = np.round(shares / shares.sum(1, keepdims=True) * n_assumed).astype(int)
    n_total = counts.sum(1)

    res = fit_dynamic(time_idx, pid, counts, n_total, P=4, H=len(uniq), T=T,
                      seed=seed, warmup=warmup, samples=samples)
    fc = res["share_traj"][T - 1]                      # 선거일 예측(4개 범주)
    # 후보 3인으로 재정규화(부동층 제외) — 실제 개표와 동일 기준
    cand3 = fc[:3] / fc[:3].sum() * 100
    actual3 = np.array([ACTUAL[c] for c in CANDS[:3]])
    actual3 = actual3 / actual3.sum() * 100

    print(f"=== 2025 대선 백테스트 | polls={len(df)} (~{df.date.min().date()}~{df.date.max().date()}) "
          f"→ 선거일 {ELECTION.date()} ({T-1}일 전진) | div={res['n_divergences']} ===")
    print(f"\n{'후보':8s} {'예측':>8s} {'실제':>8s} {'오차':>8s}")
    for i, c in enumerate(CANDS[:3]):
        print(f"{c:8s} {cand3[i]:7.1f}% {actual3[i]:7.1f}% {cand3[i]-actual3[i]:+7.1f}")
    mae = np.abs(cand3 - actual3).mean()
    win_pred = CANDS[int(np.argmax(cand3))]
    win_act = CANDS[int(np.argmax(actual3))]
    print(f"\nMAE={mae:.2f}pp · 승자예측={'적중' if win_pred==win_act else '실패'}({win_pred})")
    print(f"부동층 예측 share={fc[3]*100:.1f}%")

    # === 방법 비교: 우리 모델 vs 원시 폴 평균 vs 출구조사 vs 실제 ===
    raw3 = df[CANDS[:3]].mean()
    raw3 = _renorm3({c: raw3[c] for c in CANDS[:3]})
    exit3 = _renorm3(EXIT_3SA)
    methods = [
        ("우리 모델 (2주 전)", cand3),
        ("원시 여론조사 평균", raw3),
        ("출구조사 (방송3사)", exit3),
    ]
    print("\n[방법 비교] vs 실제 개표 (3후보 재정규화)")
    for name, pred in methods:
        print(f"  {name:16s} MAE={np.abs(pred-actual3).mean():.2f}pp  "
              f"(이재명 {pred[0]:.1f} 김문수 {pred[1]:.1f} 이준석 {pred[2]:.1f})")

    # 대시보드 선거예측 패널용 캐시
    import json
    out = config.DATA_PROCESSED / "dashboard"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "election": "2025 대통령선거", "horizon_days": int(T - 1),
        "n_polls": int(len(df)), "mae_pp": round(float(mae), 2),
        "winner_correct": bool(win_pred == win_act),
        "rows": [{"cand": c, "pred": round(float(cand3[i]), 1), "actual": round(float(actual3[i]), 1)}
                 for i, c in enumerate(CANDS[:3])],
        "methods": [{"name": name, "mae_pp": round(float(np.abs(pred - actual3).mean()), 2),
                     "이재명": round(float(pred[0]), 1), "김문수": round(float(pred[1]), 1),
                     "이준석": round(float(pred[2]), 1)} for name, pred in methods]
                   + [{"name": "실제 개표", "mae_pp": 0.0, "이재명": round(float(actual3[0]), 1),
                       "김문수": round(float(actual3[1]), 1), "이준석": round(float(actual3[2]), 1)}],
    }
    (out / "election_2025.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
