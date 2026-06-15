from pathlib import Path

from kepf.data.nesdc import load_party_support
from kepf.data.qa import check_poll_totals


def build_party_support(src: str | Path, out: str | Path) -> dict:
    """NESDC 원자료 → 정규화 long parquet 산출 + 요약 반환."""
    df = load_party_support(src)
    qa = check_poll_totals(df, tol=2.0)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return {
        "n_polls": int(df.reg_no.nunique()),
        "n_rows": int(len(df)),
        "qa_ok": bool(qa.ok),
        "qa_n_bad": int(qa.n_bad),
        "out": str(out),
    }


if __name__ == "__main__":
    from kepf import config

    src = config.NESDC_RAW / "party_support_2023-10-30.xlsx"
    out = config.DATA_PROCESSED / "party_support.parquet"
    summary = build_party_support(src, out)
    print(summary)
