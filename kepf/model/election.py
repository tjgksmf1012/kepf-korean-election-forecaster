"""범용 선거 예측 — 아무 선거의 한 레이스든 후보 폴 → 득표율 + 승리 확률.

대선·광역단체장·교육감 등 단일 레이스에 모두 적용된다. 지방선거처럼 여러 레이스로
구성된 선거는 forecast_local_election으로 레이스마다 독립 예측한다.

입력 polls: columns = [date, pollster, <후보1>, <후보2>, ...] (지지율 %).
'기타'(부동층) 열이 없으면 100-합으로 자동 생성. 조사방식 메타는 불필요(forecast 전용).
"""
import numpy as np
import pandas as pd

from kepf.model.dynamic import fit_dynamic


def _softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def forecast_race(polls: pd.DataFrame, candidates: list[str], election_date,
                  start=None, n_assumed: int = 1000,
                  warmup: int = 600, samples: int = 600, seed: int = 0) -> dict:
    """한 레이스의 후보 폴 → 선거일 득표율 예측 + 각 후보 승리 확률(사후)."""
    cands = list(candidates)
    df = polls.copy()
    df["date"] = pd.to_datetime(df["date"])
    if "기타" not in df.columns:
        df["기타"] = (100.0 - df[cands].sum(axis=1)).clip(lower=0)
    allcols = cands + ["기타"]
    P = len(allcols)

    start_ts = pd.Timestamp(start) if start else (df["date"].min() - pd.Timedelta(days=3))
    T = int((pd.Timestamp(election_date) - start_ts).days) + 1
    time_idx = (df["date"] - start_ts).dt.days.to_numpy()
    pollsters = (df["pollster"].astype(str).to_numpy()
                 if "pollster" in df.columns else np.array(["?"] * len(df)))
    uniq = sorted(set(pollsters))
    pid = np.array([uniq.index(p) for p in pollsters])

    sh = df[allcols].fillna(0.0).clip(lower=0).to_numpy()
    counts = np.round(sh / sh.sum(1, keepdims=True) * n_assumed).astype(int)
    n_total = counts.sum(1)

    res = fit_dynamic(time_idx, pid, counts, n_total, P=P, H=len(uniq), T=T,
                      seed=seed, warmup=warmup, samples=samples)
    theta_T = np.asarray(res["samples"]["theta"])[:, T - 1, :]   # (S, P) 선거일
    share = _softmax(theta_T, axis=1)
    cand = share[:, :len(cands)]
    cand = cand / cand.sum(1, keepdims=True)                     # 후보끼리 재정규화
    win = cand.argmax(1)

    return {
        "forecast": {cands[k]: round(float(cand[:, k].mean() * 100), 1) for k in range(len(cands))},
        "win_prob": {cands[k]: round(float((win == k).mean()), 3) for k in range(len(cands))},
        "winner": cands[int(np.bincount(win, minlength=len(cands)).argmax())],
        "undecided": round(float(share[:, -1].mean() * 100), 1),
        "n_polls": int(len(df)),
        "horizon_days": int(T - 1),
        "n_divergences": res["n_divergences"],
    }


def apply_unification_transfer(forecast: dict, withdrawn: str, beneficiary: str,
                               rho: float) -> dict:
    """후보 단일화(④): 사퇴 후보 지지의 rho만큼 수혜 후보로 이전, (1-rho)는 기권.

    forecast: {후보: 득표율%} (사퇴 후보 포함). 반환: 사퇴 후보 제거 후 재정규화.
    주의: rho(전이율)는 단일 이벤트에선 약식별 — 보통 prior/범위로 다룬다.
    """
    f = dict(forecast)
    moved = float(rho) * f.pop(withdrawn)
    f[beneficiary] = f[beneficiary] + moved
    tot = sum(f.values())                       # (1-rho)*사퇴지지는 이탈 → 남은 후보 재정규화
    return {k: round(v / tot * 100, 1) for k, v in f.items()}


def forecast_local_election(races: dict, election_date, **kw) -> dict:
    """지방선거 등 다중 레이스: races={레이스명: (polls_df, [후보들])} → 레이스별 예측."""
    return {name: forecast_race(p, c, election_date, **kw) for name, (p, c) in races.items()}
