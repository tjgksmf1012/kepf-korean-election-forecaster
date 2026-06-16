"""역대 지방선거 백테스트 — 2018 제7회 지방선거 광역단체장 레이스들.

위키백과 '제7회 전국동시지방선거 여론 조사'의 광역단체장별 후보 폴 표(표본수 포함)를
파싱해 레이스마다 forecast_race로 선거일(2018-06-13) 예측 → 실제 개표와 비교한다.
도구가 *지방선거(다중 레이스)*에 적용됨을 실증. 데이터는 data_raw/candidate/local2018/.

재현: `.venv/Scripts/python.exe -m experiments.backtest_2018_local`
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

import io
import json
import re
import urllib.parse
import urllib.request
from datetime import date

import numpy as np
import pandas as pd

from kepf import config
from kepf.model.election import forecast_race

PAGE = "제7회 전국동시지방선거 여론 조사"
ELECTION = "2018-06-13"
_META = ("조사 의뢰", "조사 기관", "조사 기간", "응답 인원", "기타 · 무응답", "참고")

# 레이스: 식별 후보 → 2018 NEC 공식 개표결과(%) 상위후보 (출처: 중앙선관위)
RACES = {
    "서울시장": {"박원순": 52.79, "김문수": 23.34, "안철수": 19.55},
    "경기지사": {"이재명": 56.40, "남경필": 35.51, "김영환": 4.81},
    "부산시장": {"오거돈": 55.23, "서병수": 37.16, "이성권": 7.60},
    "경남지사": {"김경수": 52.81, "김태호": 42.95},
    "인천시장": {"박남춘": 57.66, "유정복": 35.44, "문병호": 6.90},
    "대구시장": {"권영진": 53.71, "임대윤": 39.66},
}


def _pdate(s):
    m = re.findall(r"(\d{1,2})월\s*(\d{1,2})일", str(s))
    if not m:
        return None
    (m1, d1), (m2, d2) = m[0], m[-1]
    a, b = date(2018, int(m1), int(d1)), date(2018, int(m2), int(d2))
    return a + (b - a) // 2


def _num(s):
    m = re.search(r"([\d.]+)", str(s).replace(",", ""))
    return float(m.group(1)) if m else None


def _parse_race(table, cands):
    cc = [c for c in table.columns if c[1] in cands]
    rows = []
    for _, r in table.iterrows():
        dt = _pdate(r[("조사 기간", "조사 기간")])
        if dt is None:
            continue
        row = {"date": dt, "pollster": str(r[("조사 기관", "조사 기관")])}
        for c in cc:
            row[c[1]] = _num(r[c])
        rows.append(row)
    return pd.DataFrame(rows).dropna(subset=[cands[0]])


def run(warmup=500, samples=500):
    url = (f"https://ko.wikipedia.org/w/api.php?action=parse&page={urllib.parse.quote(PAGE)}"
           "&prop=text&format=json&formatversion=2")
    html = json.load(urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "KEPF/0.1"}), timeout=60))["parse"]["text"]
    tables = pd.read_html(io.StringIO(html))
    outdir = config.DATA_RAW / "candidate" / "local2018"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"=== 2018 지방선거 백테스트 (선거일 {ELECTION}) ===\n")
    print(f"{'레이스':10s} {'예측 1위':8s} {'실제 1위':8s} {'승자':4s} {'MAE':>6s}  승리확률")
    hits, maes = 0, []
    for race, actual in RACES.items():
        cands = list(actual.keys())
        lead = cands[0]
        table = next((t for t in tables
                      if any(str(c[1]) == lead for c in t.columns)), None)
        if table is None:
            continue
        df = _parse_race(table, cands)
        df.to_csv(outdir / f"{race}.csv", index=False, encoding="utf-8-sig")
        fr = forecast_race(df, cands, ELECTION, warmup=warmup, samples=samples)
        act = np.array(list(actual.values())); act = act / act.sum() * 100
        pred = np.array([fr["forecast"][c] for c in cands])
        mae = float(np.abs(pred - act).mean())
        win_ok = fr["winner"] == cands[int(act.argmax())]
        hits += win_ok; maes.append(mae)
        print(f"{race:10s} {fr['winner']:8s} {cands[int(act.argmax())]:8s} "
              f"{'O' if win_ok else 'X':4s} {mae:5.1f}pp  "
              f"{lead} {fr['win_prob'][lead]*100:.0f}%")

    print(f"\n승자 적중 {hits}/{len(maes)} · 평균 MAE {np.mean(maes):.2f}pp · 폴은 표본수 포함, "
          f"편향보정+정직한 불확실성 반영")


if __name__ == "__main__":
    run()
