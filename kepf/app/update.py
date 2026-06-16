"""원커맨드 갱신 — 새 NESDC 데이터로 전체 파이프라인을 다시 돌린다.

새 `전국단위 선거여론조사결과의 주요 데이터(...).xlsx`를
`data_raw/nesdc/party_support_2023-10-30.xlsx` 로 덮어쓴 뒤 실행하면:
  1) 정규화 parquet 재생성  2) 베이지안 적합 + 대시보드 캐시  3) 2025 선거 백테스트
그다음 `streamlit run kepf/app/dashboard.py` 로 갱신된 대시보드를 본다.

NESDC 데이터 출처: https://www.nesdc.go.kr/portal/bbs/B0000025/list.do?menuNo=200500
(주차별 "선거여론조사결과 주요 데이터" 게시물 첨부 — 정당지지도).

재현: `.venv/Scripts/python.exe -m kepf.app.update`
"""
import jax  # noqa: F401  # MUST be first (Windows jaxlib DLL init)

from kepf import config


def run(skip_backtest: bool = False):
    from kepf.data.build import build_party_support

    src = config.NESDC_RAW / "party_support_2023-10-30.xlsx"
    out = config.DATA_PROCESSED / "party_support.parquet"
    print(f"[1/3] 정규화 parquet 생성 ← {src.name}")
    summary = build_party_support(src, out)
    print("       ", summary)

    print("[2/3] 베이지안 적합 + 대시보드 캐시 (수 분 소요)…")
    from kepf.app import precompute
    precompute.run()

    if not skip_backtest:
        print("[3/3] 2025 대선 선거 백테스트…")
        from experiments import backtest_2025
        backtest_2025.run()

    print("\n완료. 대시보드 실행: "
          ".venv/Scripts/python.exe -m streamlit run kepf/app/dashboard.py")


if __name__ == "__main__":
    run()
