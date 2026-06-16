"""NESDC tidy long → 측정모델 입력(설계행렬) 변환.

정적 모델이므로 한 시점 창(start~end)을 잘라 한 묶음으로 본다. 각 조사를
[주요 정당들 + '기타'(나머지·무응답 포함)] 구성으로 만들어 Multinomial 카운트로
변환한다(지지율% × 표본수 → 정수 카운트).
"""
import numpy as np
import pandas as pd

from kepf.data.lineage import canonical_party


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


def build_ragged_design(df: pd.DataFrame, start, end, blocs: list[str],
                        freq_days: int = 1) -> dict:
    """전 기간 ragged 설계행렬. 각 조사는 물어본 블록만 관측(mask=1), 나머지는 '기타'로.

    개명·위성정당은 lineage.canonical_party로 블록 통합. 추적 블록 외 정당(자유통일당
    등)과 무응답은 '기타'에 흡수된다. 출력: y(I,K), mask(I,B), time_idx, ...
    """
    start_d = pd.Timestamp(start).date()
    end_d = pd.Timestamp(end).date()
    d = df[(df["field_mid"] >= start_d) & (df["field_mid"] <= end_d)].copy()
    d["bloc"] = d["party"].map(canonical_party)

    sup = d.pivot_table(index="reg_no", columns="bloc", values="support", aggfunc="sum")
    meta = d.groupby("reg_no").agg(
        pollster=("pollster", "first"), n=("n", "first"),
        ars=("ars_share", "first"), field_mid=("field_mid", "first"),
    ).reindex(sup.index)

    regs = list(sup.index)
    B = len(blocs)
    counts = np.zeros((len(regs), B + 1))
    mask = np.zeros((len(regs), B))
    for r_i, reg in enumerate(regs):
        nn = float(meta.loc[reg, "n"])
        asked_sum = 0.0
        for b_i, b in enumerate(blocs):
            v = sup.loc[reg, b] if b in sup.columns else np.nan
            if pd.notna(v):
                counts[r_i, b_i] = round(float(v) / 100.0 * nn)
                mask[r_i, b_i] = 1.0
                asked_sum += float(v)
        counts[r_i, B] = round(max(0.0, 100.0 - asked_sum) / 100.0 * nn)
    counts = counts.astype(int)

    pollsters = meta.loc[regs, "pollster"].astype(str).to_numpy()
    uniq = sorted(set(pollsters))
    pid = np.array([uniq.index(p) for p in pollsters])
    start_ts = pd.Timestamp(start)
    day_off = (pd.to_datetime(meta.loc[regs, "field_mid"]) - start_ts).dt.days.to_numpy()
    time_idx = day_off // freq_days
    T = int((pd.Timestamp(end) - start_ts).days) // freq_days + 1

    # 출생/소멸 마스크: 블록이 관측된 [최초주, 최종주] 구간만 활성(1)
    active = np.zeros((T, B))
    for b in range(B):
        obs_weeks = time_idx[mask[:, b] == 1.0]
        if obs_weeks.size:
            active[int(obs_weeks.min()):int(obs_weeks.max()) + 1, b] = 1.0

    return {
        "time_idx": time_idx, "pollster_idx": pid, "y": counts,
        "n_total": counts.sum(axis=1), "mask": mask, "active": active,
        "mode_x": meta.loc[regs, "ars"].to_numpy(dtype=float),
        "blocs": list(blocs), "K": B + 1, "B": B, "H": len(uniq), "T": T,
        "n_polls": len(regs), "pollsters": uniq,
    }
