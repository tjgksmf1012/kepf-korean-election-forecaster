"""역대 지방선거 백테스트 — 2018 제7회 지방선거 광역단체장 전 레이스.

위키백과 '제7회 전국동시지방선거 여론 조사'의 광역단체장별 후보 폴(표본수 포함)을
파싱해 레이스마다 forecast_race로 선거일(2018-06-13) 예측 → 실제 당선자와 비교.
'누가 이길지' 도구를 지방선거 전 레이스에 적용한 승자 정확도를 낸다.

각 표는 실제 당선자 이름이 후보 열에 있는지로 레이스를 식별한다(당선자는 검증 가능).
재현: `.venv/Scripts/python.exe -m experiments.backtest_2018_local`
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

import io
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import date

import pandas as pd

from kepf import config
from kepf.model.election import forecast_race

PAGE = "제7회 전국동시지방선거 여론 조사"
ELECTION = "2018-06-13"
_META = ("조사 의뢰", "조사 기관", "조사 기간", "응답 인원", "기타 · 무응답", "참고")
# 2018 광역단체장 실제 당선자(중앙선관위) — 표 식별 + 승자 비교용
WINNERS = {
    "서울": "박원순", "부산": "오거돈", "대구": "권영진", "인천": "박남춘",
    "광주": "이용섭", "대전": "허태정", "울산": "송철호", "세종": "이춘희",
    "경기": "이재명", "강원": "최문순", "충북": "이시종", "충남": "양승조",
    "전북": "송하진", "전남": "김영록", "경북": "이철우", "경남": "김경수",
    "제주": "원희룡",
}


def _fetch(page, tries=4):
    url = (f"https://ko.wikipedia.org/w/api.php?action=parse&page={urllib.parse.quote(page)}"
           "&prop=text&format=json&formatversion=2")
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "KEPF-research/1.0"})
            return json.load(urllib.request.urlopen(req, timeout=60))["parse"]["text"]
        except urllib.error.HTTPError as e:
            if e.code == 429 and k < tries - 1:
                time.sleep(20 * (k + 1))
                continue
            raise


def _lvl(c, i):
    if isinstance(c, tuple):
        return str(c[i]) if len(c) > i else ""
    return str(c) if i == 0 else str(c)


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


def run(warmup=400, samples=400):
    tables = pd.read_html(io.StringIO(_fetch(PAGE)))
    outdir = config.DATA_RAW / "candidate" / "local2018"
    outdir.mkdir(parents=True, exist_ok=True)
    name2race = {v: k for k, v in WINNERS.items()}

    results, used = [], set()
    for t in tables:
        cands = [_lvl(c, 1) for c in t.columns
                 if _lvl(c, 0) not in _META and _lvl(c, 1) not in _META and _lvl(c, 1)]
        race = next((name2race[c] for c in cands if c in name2race and name2race[c] not in used), None)
        if race is None or ("조사 기관" not in " ".join(_lvl(c, 0) for c in t.columns)):
            continue
        ccols = [c for c in t.columns if _lvl(c, 1) in cands]
        dcol = next(c for c in t.columns if _lvl(c, 0) == "조사 기간")
        icol = next(c for c in t.columns if _lvl(c, 0) == "조사 기관")
        rows = []
        for _, r in t.iterrows():
            dt = _pdate(r[dcol])
            if dt is None:
                continue
            rows.append({"date": dt, "pollster": str(r[icol]),
                         **{_lvl(c, 1): _num(r[c]) for c in ccols}})
        if not rows:
            continue
        df = pd.DataFrame(rows).dropna(subset=[cands[0]])
        if len(df) < 3:
            continue
        used.add(WINNERS[race])
        df.to_csv(outdir / f"{race}.csv", index=False, encoding="utf-8-sig")
        fr = forecast_race(df, cands, ELECTION, warmup=warmup, samples=samples)
        ok = fr["winner"] == WINNERS[race]
        results.append((race, fr["winner"], WINNERS[race], ok, len(df),
                        fr["win_prob"].get(fr["winner"], 0)))

    print(f"=== 2018 지방선거 광역단체장 백테스트 (선거일 {ELECTION}) ===\n")
    print(f"{'레이스':6s} {'예측1위':8s} {'실제당선':8s} {'적중':4s} {'폴수':>4s} {'승리확률':>7s}")
    hits = 0
    for race, pred, act, ok, n, wp in results:
        hits += ok
        print(f"{race:6s} {pred:8s} {act:8s} {'O' if ok else 'X':4s} {n:4d} {wp*100:6.0f}%")
    print(f"\n▶ 승자 적중 {hits}/{len(results)} 레이스 "
          f"({hits/len(results)*100:.0f}%) · 표본수 포함 폴 · 편향보정+정직한 불확실성")


if __name__ == "__main__":
    run()
