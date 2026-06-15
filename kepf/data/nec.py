from pathlib import Path

import pandas as pd

from kepf.data.schema import ElectionResult


def load_results(path: str | Path) -> list[ElectionResult]:
    """NEC 결과 CSV(election,target,label,vote_share) → ElectionResult 리스트(검증 포함)."""
    df = pd.read_csv(path)
    required = {"election", "target", "label", "vote_share"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"NEC CSV 필수 컬럼 누락: {sorted(missing)}")
    return [ElectionResult(**r) for r in df.to_dict(orient="records")]
