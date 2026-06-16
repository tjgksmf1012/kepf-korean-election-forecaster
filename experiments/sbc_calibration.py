"""시뮬레이션 기반 보정(SBC) — 승리확률이 잘 보정됐는가?

정답(진짜 지지율)을 아는 합성 2인 선거를 N개 생성하고, 각 선거에 forecast_race로
예측해 '승리확률'을 얻는다. 선거일 결과는 진짜 지지율 + 당일 변동(노이즈)으로 draw.
모델이 70% 승리확률이라 할 때 실제로 ~70% 이기면 보정이 잘 된 것(reliability).

합성은 *실제 정확도*가 아니라 *확률 보정*을 검증한다(실제 정확도는 2025/2018 실선거).
재현: `.venv/Scripts/python.exe -m experiments.sbc_calibration`
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

import numpy as np
import pandas as pd

from kepf.model.election import forecast_race


def _synth_polls(rng, true_pA, n_polls=10, n=1000, undecided=0.08):
    """진짜 A지지율 true_pA 주변에서 노이즈 섞인 후보 폴 n_polls개."""
    dates = pd.date_range("2030-01-01", periods=n_polls)
    rows = []
    for d in dates:
        pa = np.clip(rng.normal(true_pA, 0.015), 0.02, 0.98)
        cnt = rng.multinomial(n, [pa, 1 - pa])
        share = (1 - undecided) * 100
        rows.append({"date": d, "pollster": f"p{rng.integers(0, 4)}",
                     "A": cnt[0] / n * share, "B": cnt[1] / n * share})
    return pd.DataFrame(rows)


def run(N=40, seed=0, warmup=300, samples=300):
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(N):
        true_pA = rng.uniform(0.44, 0.56)              # 접전~중간 격차
        polls = _synth_polls(rng, true_pA)
        actual_pA = true_pA + rng.normal(0, 0.02)       # 당일 변동
        A_won = bool(actual_pA > 0.5)
        fr = forecast_race(polls, ["A", "B"], "2030-01-13",
                           warmup=warmup, samples=samples, seed=i)
        recs.append((fr["win_prob"]["A"], A_won, fr["winner"] == "A", fr["n_divergences"]))
    df = pd.DataFrame(recs, columns=["p", "won", "called_A", "div"])
    df["correct"] = df["called_A"] == df["won"]

    print(f"=== SBC | 합성 선거 {N}개 (접전 중심) | 총 발산 {int(df['div'].sum())} ===\n")
    print(f"승자 적중률      : {df['correct'].mean()*100:.0f}%")
    print(f"Brier score      : {((df['p'] - df['won'])**2).mean():.3f}  (작을수록 좋음)")
    print(f"평균 승리확률 vs 실제 승률: {df['p'].mean():.2f} vs {df['won'].mean():.2f}\n")
    print("[reliability] 예측 승리확률 구간별 실제 A 승률")
    print(f"{'예측 구간':>12s} {'n':>4s} {'예측평균':>8s} {'실제승률':>8s}")
    for lo, hi in [(0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
        sel = df[(df["p"] >= lo) & (df["p"] < hi)]
        if len(sel):
            print(f"  {lo:>4.0%}-{hi if hi <= 1 else 1.0:>4.0%} {len(sel):>4d} "
                  f"{sel['p'].mean():>8.2f} {sel['won'].mean():>8.2f}")
    print("\n해석: 예측평균 ~ 실제승률이면 보정 양호. 실제승률 > 예측평균이면 보수적(과소confident).")


if __name__ == "__main__":
    run()
