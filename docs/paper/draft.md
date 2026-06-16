# A Bayesian Dynamic Poll-Aggregation Framework for Korean Elections

*Working draft — KEPF. Numbers below are from the committed pipeline (reproducible via `kepf/app/precompute.py`).*

---

## Abstract (skeleton)

We build an open, reproducible Bayesian dynamic state-space model that aggregates
South Korean party-support polls registered with the National Election Survey
Deliberation Commission (NESDC), jointly estimating a latent support trajectory,
pollster house effects, and continuous survey-mode (ARS vs. live-interview) bias.
Fitting all 1,384 national party-support polls from 2023-10 to 2026-06 (0 MCMC
divergences), we find: (i) the model is well-calibrated out of sample — 80%
predictive intervals cover held-out polls 79% of the time, vs. 37% for a naive
recency baseline; (ii) automated ARS surveys strongly suppress "undecided"
responses and tilt relative partisan support toward the conservative bloc
(국민의힘−더불어민주당 mode contrast = +0.116, 90% CrI [0.103, 0.128]); (iii)
pollster house effects are large and stable (e.g. 여론조사꽃 leans +0.31 logit
toward the liberal bloc over n=245 polls). A masked, ragged observation scheme
lets a single model span a changing party set (party birth/death, satellite
parties, renames). We discuss the limits of identifying absolute bias and of
candidate unification (단일화) transfer from aggregate polls.

## 1. Introduction
- Korean polling: ARS vs. 전화면접 debate, house-effect concerns, volatile party system.
- Gap: no open, calibrated, reproducible aggregator for Korea.
- Contributions: (C1) framework; (C2) continuous mode-mix bias estimation as
  contrasts; (C3) ragged scheme for changing party sets; (C4) honest calibration.

## 2. Data
- NESDC registered polls 2023-10-30~ (pollster, client, field dates, **sample
  size**, **mode mix** e.g. `무선ARS(80.5)+유선전화면접(3.9)+무선전화면접(15.6)`,
  MoE, party shares incl. undecided). N=1,384 after parsing/QA (1,382/1,384 sum
  to 100±2). Pipeline: `kepf/data/`.
- Ground truth (for future election backtest): NEC 선거통계시스템 — **not yet used**
  (see Limitations); this draft validates on held-out polls.
- Party lineage KB (`kepf/data/lineage.py`): renames (한나라→…→국민의힘) and
  satellite parties (국민의미래→국민의힘) collapsed to blocs.

## 3. Model
- Latent log-support over K blocs (+undecided), random walk: θ_t = θ_{t-1} + ω_t,
  ω~N(0,τ); non-centered.
- Observation: softmax(θ_{t_i} + house_{h(i)} + β·mode_i), Multinomial(n_i).
  House sum-to-zero across pollsters; β sum-to-zero across blocs (→ report contrasts).
- **Ragged/masked observation**: each poll observes only the parties it asked; the
  rest fold into "기타". Birth/death `active` mask forces structural-0 outside a
  bloc's window. One fit spans the full changing party set.
- Inference: NumPyro NUTS. Full-period fit: τ≈0.23, 0 divergences.

## 4. Results
### 4.1 Latent trajectory (Fig. 1 — `experiments/save_trajectory.py`)
- 2024 총선 후 접전 → 계엄(2024-12)/탄핵 국면 DPK 급등 → 2025 대선 DPK 49 / PPP 24
  → 2026 지방선거 재접전. Matches the actual political timeline.
### 4.2 Calibration (Fig. 2 — `experiments/calibration_real.py`)
- Rolling-origin held-out coverage: 80%→0.79, 50%→0.535 (near-nominal) vs. naive
  0.37/0.20. PIT mean 0.59 (mild under-coverage of uptrends → RW lag; see §6).
- TODO(robustness): repeat calibration on the **ragged** model (currently on the
  5-party dynamic variant).
### 4.3 Survey-mode (ARS) bias — contrasts (Table 1)
- 국민의힘−더민주 = **+0.116 [0.103, 0.128]**; 기타−더민주 = −0.886 [−0.908, −0.866].
- Interpretation: ARS suppresses undecideds and tilts relative support toward the
  conservative bloc — consistent with the ARS-conservative literature.
- **Predictive value** (`experiments/mode_comparison.py`, 11 origins, 396 held-out):
  including the mode term cuts out-of-sample MAE of the undecided share from 2.15pp
  to **1.78pp** (≈18% lower) — the effect is predictive, not just estimable. (It also
  sharpens: undecided 80%-interval coverage 0.81→0.71, a mild over-tightening to note.)
### 4.4 House effects (Table 2 — `data_processed/dashboard/house.csv`)
- 여론조사꽃 +0.31 (DPK, n=245) strongest liberal lean; 리서치뷰/KOPRA negative.
### 4.5 Election-outcome backtest — 2025 presidential (`experiments/backtest_2025.py`)
- Candidate vote-intention polls (31 polls, 2025-05-11~19; from the curated
  Wikipedia aggregation, no mode metadata) → forecast to election day 2025-06-03
  (~2-week horizon, 0 divergences). Predicted vs. actual (renormalized to the three
  candidates): 이재명 49.7 vs 50.0, 김문수 40.1 vs 41.6, 이준석 10.1 vs 8.4 →
  **MAE 1.15pp, winner correct**. First demonstration that the framework predicts an
  actual outcome, not just party support. Caveat: secondary source, n assumed 1,000.

## 5. Application
- Cached-posterior Streamlit dashboard (`kepf/app/dashboard.py`): trajectory,
  mode contrasts, house effects, calibration — honest uncertainty, no "AI" gimmick.

## 6. Limitations
- **Absolute** house/mode bias is only identified relative to the pollster/bloc
  mean; industry-wide bias needs election anchors (NEC; future work). Report contrasts.
- Constant τ; structural breaks (계엄/탄핵) handled by large innovation, not an
  explicit shock model. RW lags fast uptrends (PIT skew).
- **Candidate unification (단일화) / party splits**: support-transfer is partially
  unidentifiable from aggregate polls; needs explicit transfer-event model + candidate
  vote-intention polls (not in this party-support dataset).
- Party-support ≠ vote; the 2025 election backtest (§4.5) uses *candidate* polls from
  a secondary aggregator (no sample size / mode metadata). A full backtest over 2024
  총선 / 2026 지방 needs primary candidate-intention data (NESDC per-poll filings) and
  satellite-party / 단일화 transfer handling.

## 7. Reproducibility
- Python 3.12, pinned deps, seeded NUTS. `python -m kepf.app.precompute` regenerates
  all result artifacts; `pytest` (57 tests) covers parsers→model→calibration.

## References (to add)
- Linzer 2013 (dynamic Bayesian forecasting); Heidemanns–Gelman–Morris 2020 (Economist model); 한국 ARS 편향 문헌.
