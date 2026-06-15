from dataclasses import dataclass, field

import pandas as pd


@dataclass
class QAReport:
    ok: bool
    n_bad: int
    bad_reg_nos: list[int] = field(default_factory=list)
    detail: pd.DataFrame | None = None


def check_poll_totals(df: pd.DataFrame, tol: float = 2.0) -> QAReport:
    """조사별 지지율 총합이 100±tol 범위인지 검증."""
    totals = (df.dropna(subset=["support"])
                .groupby("reg_no")["support"].sum()
                .rename("total").reset_index())
    totals["dev"] = (totals["total"] - 100.0).abs()
    bad = totals[totals["dev"] > tol]
    return QAReport(
        ok=bad.empty,
        n_bad=int(len(bad)),
        bad_reg_nos=bad["reg_no"].astype(int).tolist(),
        detail=totals,
    )
