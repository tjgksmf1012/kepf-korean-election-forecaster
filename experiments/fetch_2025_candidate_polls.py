"""2025 대선 후보 투표의향 폴을 위키백과 집계표에서 받아 data_raw/candidate/에 저장.

출처: ko.wikipedia.org '대한민국 제21대 대통령 선거' 본문의 후보 확정 후 여론조사 표.
2차 출처(편집자 정리)이며 조사방식 메타는 없다 — forecast 백테스트용.

재현: `.venv/Scripts/python.exe -m experiments.fetch_2025_candidate_polls`
필요: lxml (`uv pip install -p .venv/Scripts/python.exe lxml`)
"""
import io
import json
import re
import urllib.parse
import urllib.request
from datetime import date

import pandas as pd

from kepf import config

PAGE = "대한민국 제21대 대통령 선거"
CANDS = ["이재명", "김문수", "이준석", "기타"]


def _parse_kdate(s):
    m = re.findall(r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일(?:~(?:(\d{1,2})월\s*)?(\d{1,2})일)?", str(s))
    if not m:
        return None
    y, mo, d1, mo2, d2 = m[0]
    start = date(int(y), int(mo), int(d1))
    end = date(int(y), int(mo2 or mo), int(d2)) if d2 else start
    return start + (end - start) // 2


def _pct(x):
    x = str(x).replace("%", "").strip()
    try:
        return float(x)
    except ValueError:
        return None


def run():
    url = (f"https://ko.wikipedia.org/w/api.php?action=parse&page={urllib.parse.quote(PAGE)}"
           "&prop=text&format=json&formatversion=2")
    req = urllib.request.Request(url, headers={"User-Agent": "KEPF-research/0.1"})
    html = json.load(urllib.request.urlopen(req, timeout=60))["parse"]["text"]
    tables = pd.read_html(io.StringIO(html))

    # 후보 확정 후 3자 구도 표: 컬럼에 이재명/김문수/이준석 + 조사기관/조사기간
    cand = None
    for t in tables:
        head = " ".join(str(x) for x in t.iloc[0].tolist())
        if all(c in head for c in ["이재명", "김문수", "이준석"]) and "조사기관" in head:
            cand = t
            break
    if cand is None:
        raise RuntimeError("후보 여론조사 표를 찾지 못했습니다 (위키 구조 변경 가능).")

    cand.columns = ["field", "method", "moe", "pollster", "이재명", "김문수", "이준석", "기타"]
    cand = cand.iloc[1:].reset_index(drop=True)
    cand["date"] = cand["field"].map(_parse_kdate)
    for c in CANDS:
        cand[c] = cand[c].map(_pct)
    cand = cand.dropna(subset=["date", "이재명"])

    out = config.DATA_RAW / "candidate"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "2025_pre_polls.csv"
    cand[["date", "pollster", "method", "moe", *CANDS]].to_csv(
        path, index=False, encoding="utf-8-sig")
    print(f"saved {path} | {len(cand)} polls, {cand.date.min()}~{cand.date.max()}")


if __name__ == "__main__":
    run()
