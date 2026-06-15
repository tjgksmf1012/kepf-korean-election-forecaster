"""NESDC tidy long → 측정모델 입력(설계행렬) 변환.

정적 모델이므로 한 시점 창(start~end)을 잘라 한 묶음으로 본다. 각 조사를
[주요 정당들 + '기타'(나머지·무응답 포함)] 구성으로 만들어 Multinomial 카운트로
변환한다(지지율% × 표본수 → 정수 카운트).
"""
import numpy as np
import pandas as pd


def build_design(df: pd.DataFrame, start, end, main_parties: list[str],
                 freq_days: int = 1) -> dict:
    start = pd.Timestamp(start).date()
    end = pd.Timestamp(end).date()
    d = df[(df["field_mid"] >= start) & (df["field_mid"] <= end)].copy()

    sup = d.pivot_table(index="reg_no", columns="party", values="support", aggfunc="first")
    meta = d.groupby("reg_no").agg(
        pollster=("pollster", "first"),
        n=("n", "first"),
        ars=("ars_share", "first"),
        field_mid=("field_mid", "first"),
    )

    # 주요 정당을 모두 물어본 조사만 사용(구성 일관성)
    have = sup.reindex(columns=main_parties).notna().all(axis=1)
    sup = sup[have]
    meta = meta.loc[sup.index]
    if len(sup) == 0:
        raise ValueError("창 안에 주요 정당을 모두 포함한 조사가 없습니다.")

    main = sup[main_parties].fillna(0.0).clip(lower=0.0).to_numpy()      # (I, M)
    others = np.clip(100.0 - main.sum(axis=1), 0.0, None)                 # (I,)
    comp = np.column_stack([main, others])                               # (I, M+1)

    n = meta["n"].to_numpy(dtype=float)
    counts = np.clip(np.round(comp / 100.0 * n[:, None]), 0, None).astype(int)
    n_total = counts.sum(axis=1)

    pollsters = meta["pollster"].astype(str).to_numpy()
    uniq = sorted(set(pollsters))
    pid = np.array([uniq.index(p) for p in pollsters])

    # 동적 모델용 시간 인덱스(창 시작일로부터, freq_days 단위로 양자화)
    start_ts = pd.Timestamp(start)
    day_off = (pd.to_datetime(meta["field_mid"]) - start_ts).dt.days.to_numpy()
    time_idx = day_off // freq_days
    T = int((pd.Timestamp(end) - start_ts).days) // freq_days + 1

    return {
        "pollster_idx": pid,
        "counts": counts,
        "n_total": n_total,
        "mode_x": meta["ars"].to_numpy(dtype=float),
        "time_idx": time_idx,
        "T": T,
        "parties": list(main_parties) + ["기타"],
        "pollsters": uniq,
        "P": len(main_parties) + 1,
        "H": len(uniq),
        "n_polls": len(pid),
    }
