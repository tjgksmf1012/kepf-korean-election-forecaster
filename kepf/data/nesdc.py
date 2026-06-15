from pathlib import Path

import numpy as np
import pandas as pd

from kepf.data.entities import normalize_pollster
from kepf.data.parsers import parse_field_dates, parse_mode, parse_moe, parse_number

_META_COLS = ["reg_no", "pollster_raw", "client", "field_raw", "mode_raw",
              "frame", "n", "contact_rate", "response_rate", "moe_raw"]
_N_META = 10


def read_sheet(path: str | Path, sheet: str) -> pd.DataFrame:
    """NESDC 한 시트(2행 병합 헤더) → tidy long DataFrame(정당별 한 행)."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    party_names = [str(x).replace("\n", "") for x in raw.iloc[1, _N_META:].tolist()
                   if pd.notna(x)]
    body = raw.iloc[2:].reset_index(drop=True)

    meta = body.iloc[:, :_N_META].copy()
    meta.columns = _META_COLS
    parties = body.iloc[:, _N_META:_N_META + len(party_names)].copy()
    parties.columns = party_names

    records = []
    for i in range(len(meta)):
        m = meta.iloc[i]
        if pd.isna(m["reg_no"]):
            continue
        start, end = parse_field_dates(m["field_raw"])
        field_mid = start + (end - start) // 2
        mode = parse_mode(m["mode_raw"])
        base = {
            "reg_no": int(m["reg_no"]),
            "pollster_raw": str(m["pollster_raw"]).strip(),
            "pollster": normalize_pollster(m["pollster_raw"]),
            "client": str(m["client"]).strip(),
            "field_start": start,
            "field_end": end,
            "field_mid": field_mid,
            "mode_raw": str(m["mode_raw"]).replace("\n", ""),
            **mode,
            "frame": str(m["frame"]).strip(),
            "n": int(parse_number(m["n"])),
            "contact_rate": parse_number(m["contact_rate"]),
            "response_rate": parse_number(m["response_rate"]),
            "moe": parse_moe(m["moe_raw"]),
            "source_sheet": sheet,
        }
        for party in party_names:
            val = parse_number(parties.iloc[i][party])
            records.append({**base, "party": party,
                            "support": val if val is not None else np.nan})
    return pd.DataFrame.from_records(records)


def load_party_support(path: str | Path) -> pd.DataFrame:
    """NESDC 엑셀의 모든 시트를 읽어 tidy long으로 결합하고 (reg_no, party) 중복 제거."""
    xl = pd.ExcelFile(path)
    frames = [read_sheet(path, sheet=sh) for sh in xl.sheet_names]
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["reg_no", "party"], keep="first")
    return out.reset_index(drop=True)
