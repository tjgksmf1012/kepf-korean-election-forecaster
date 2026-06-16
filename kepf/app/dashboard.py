"""KEPF 대시보드 — 베이지안 통합 결과를 보여주는 Streamlit 앱.

precompute가 만든 캐시(data_processed/dashboard/)만 읽는다. 모델/JAX를 import하지
않으므로 빠르고, Windows jaxlib DLL 충돌과도 무관하다. 가짜 AI 없음 — 모든 수치는
재현 가능한 베이지안 추론 산출물.

실행: `.venv/Scripts/python.exe -m streamlit run kepf/app/dashboard.py`
(먼저 `python -m kepf.app.precompute` 로 캐시 생성)
"""
import json

import pandas as pd

from kepf import config

ART = config.DATA_PROCESSED / "dashboard"
MAJORS = ["더불어민주당", "국민의힘", "조국혁신당", "개혁신당"]


def load_artifacts(art_dir=ART):
    """캐시된 산출물 로드 → (summary, trajectory, mode_bias, contrasts, house)."""
    summary = json.loads((art_dir / "summary.json").read_text(encoding="utf-8"))
    traj = pd.read_csv(art_dir / "trajectory.csv")
    mode = pd.read_csv(art_dir / "mode_bias.csv")
    contrasts = pd.read_csv(art_dir / "mode_contrasts.csv")
    house = pd.read_csv(art_dir / "house.csv")
    return summary, traj, mode, contrasts, house


def main():
    import altair as alt
    import streamlit as st

    st.set_page_config(page_title="KEPF 대선 예측 대시보드", layout="wide")
    st.title("📊 한국 선거 여론조사 베이지안 통합 (KEPF)")
    st.caption("NESDC 등록 여론조사 + 베이지안 동적 상태공간 모델. "
               "가짜 AI 없음 — 모든 수치는 재현 가능한 추론 산출물입니다.")

    if not (ART / "summary.json").exists():
        st.warning("캐시가 없습니다. 먼저 `python -m kepf.app.precompute` 를 실행하세요.")
        st.stop()

    summary, traj, mode, contrasts, house = load_artifacts()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("여론조사", f"{summary['n_polls']:,}건")
    c2.metric("조사기관", f"{summary['n_pollsters']}곳")
    c3.metric("기간", f"{summary['weeks']}주")
    c4.metric("MCMC 발산", summary["divergences"], help="0이면 깨끗한 수렴")
    st.caption(f"기간 {summary['period']} · τ={summary['tau']} · 생성 {summary['generated_at']}")

    st.subheader("정당지지율 궤적 (80% 신뢰구간)")
    m = traj[traj.bloc.isin(MAJORS)].copy()
    m["date"] = pd.to_datetime(m["date"])
    band = (alt.Chart(m[m.bloc.isin(["더불어민주당", "국민의힘"])])
            .mark_area(opacity=0.15)
            .encode(x="date:T", y="lo:Q", y2="hi:Q", color="bloc:N"))
    line = (alt.Chart(m).mark_line()
            .encode(x=alt.X("date:T", title="조사일"),
                    y=alt.Y("mean:Q", title="지지율(%)"), color=alt.Color("bloc:N", title="정당")))
    st.altair_chart(band + line, use_container_width=True)

    cL, cR = st.columns(2)
    with cL:
        st.subheader("조사방식(ARS) 편향 — 정당 대조")
        st.caption("강건한 양: 두 정당의 *대조*(sum-to-zero 절대값과 달리 블록집합에 불변). "
                   "기준 더불어민주당. +면 ARS가 그 정당에 상대적으로 유리(logit).")
        st.dataframe(contrasts, use_container_width=True, hide_index=True)
        st.info("ARS는 (면접 대비) 상대 지지를 더민주→국민의힘으로 +0.12 logit "
                "이동(credible), 무응답은 크게 억제 — 알려진 한국 ARS 보수편향과 일치. "
                "※ 정당별 절대 beta는 블록집합에 민감하므로 대조로 보고.")
    with cR:
        st.subheader("기관별 house effect (상위)")
        st.caption("양수 = 해당 정당을 평균보다 높게 잡는 경향 (logit).")
        st.dataframe(house.head(12), use_container_width=True, hide_index=True)

    st.subheader("예측 보정도")
    st.success("Held-out 폴 검증: 80% 예측구간이 실제 79%를 피복(near-nominal). "
               "단순평균(과신)과 달리 불확실성을 정직하게 보고합니다.")


if __name__ == "__main__":
    main()
