"""범용 선거 예측 CLI — 아무 선거의 후보 폴 CSV → 누가 이길지 + 확률.

CSV 형식(헤더 필수): date, pollster, <후보1>, <후보2>, ...
  - date: 조사일(YYYY-MM-DD)
  - pollster: 조사기관(house effect용; 없으면 단일 기관 취급)
  - 후보 열: 각 후보 지지율(%). '기타'(부동층) 열은 선택(없으면 100-합).

사용:
  .venv/Scripts/python.exe -m kepf.app.forecast --csv data_raw/candidate/2025_pre_polls.csv \
        --date 2025-06-03 --cands 이재명 김문수 이준석

대선·광역단체장·교육감 등 단일 레이스 어디에나 동일하게 적용된다.
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

import argparse
import json
import re

import pandas as pd

from kepf import config
from kepf.model.election import forecast_race


def main():
    ap = argparse.ArgumentParser(description="KEPF 범용 선거 예측")
    ap.add_argument("--csv", required=True, help="후보 폴 CSV 경로")
    ap.add_argument("--date", required=True, help="선거일 YYYY-MM-DD")
    ap.add_argument("--cands", required=True, nargs="+", help="후보 열 이름들")
    ap.add_argument("--start", default=None, help="시작일(기본: 첫 조사-3일)")
    ap.add_argument("--name", default=None, help="선거 이름(대시보드 표시용)")
    ap.add_argument("--warmup", type=int, default=600)
    ap.add_argument("--samples", type=int, default=600)
    args = ap.parse_args()

    polls = pd.read_csv(args.csv)
    out = forecast_race(polls, args.cands, args.date, start=args.start,
                        warmup=args.warmup, samples=args.samples)

    print(f"\n=== 선거 예측 | {args.date} | 후보폴 {out['n_polls']}건 "
          f"| {out['horizon_days']}일 전진 | 발산 {out['n_divergences']} ===")
    ranked = sorted(out["forecast"].items(), key=lambda x: -x[1])
    print(f"\n{'후보':10s} {'예측득표':>8s} {'승리확률':>8s}")
    for c, v in ranked:
        print(f"{c:10s} {v:7.1f}% {out['win_prob'][c]*100:7.1f}%")
    print(f"\n▶ 예측 1위: {out['winner']} (승리확률 {out['win_prob'][out['winner']]*100:.0f}%)")
    print(f"  부동층 {out['undecided']:.1f}% · ※ 편향보정+정직한 불확실성 반영")

    # 대시보드가 읽도록 캐시에 저장(아무 선거든 대시보드에 표시됨)
    name = args.name or re.sub(r"\.csv$", "", args.csv.replace("\\", "/").split("/")[-1])
    edir = config.DATA_PROCESSED / "dashboard" / "elections"
    edir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w가-힣]+", "_", name).strip("_") or "election"
    payload = {"name": name, "date": args.date, "n_polls": out["n_polls"],
               "horizon_days": out["horizon_days"], "winner": out["winner"],
               "forecast": out["forecast"], "win_prob": out["win_prob"],
               "undecided": out["undecided"]}
    (edir / f"{slug}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"  → 대시보드 캐시 저장: elections/{slug}.json")


if __name__ == "__main__":
    main()
