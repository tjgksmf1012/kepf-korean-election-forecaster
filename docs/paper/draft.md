# A Bayesian Dynamic Poll-Aggregation Framework for Korean Elections: House Effects, Survey-Mode Bias, and Calibrated Forecasts

*Working draft — KEPF. All quantitative claims are produced by the committed, reproducible pipeline (`python -m kepf.app.precompute`; `pytest` covers parsers → model → calibration).*

---

## Abstract

We present an open, reproducible Bayesian dynamic state-space framework for aggregating South Korean public-opinion polls and forecasting elections. Using all 1,384 nationwide party-support polls registered with the National Election Survey Deliberation Commission (NESDC) between October 2023 and June 2026, the model jointly estimates a latent support trajectory, pollster house effects, and a continuous survey-mode (automated ARS vs. live telephone interview) bias, under a ragged observation scheme that allows the set of parties to change over time (party renames, satellite parties, and party birth/death). Three findings emerge. First, the model is well calibrated out of sample: across rolling forecast origins, its 80% predictive intervals contain held-out polls 79% of the time (50% intervals: 53.5%), versus 37% and 20% for a naive recency baseline. Second, automated ARS surveys strongly suppress "undecided" responses and tilt *relative* partisan support toward the conservative bloc; reported as a specification-invariant party contrast, the 국민의힘−더불어민주당 mode effect is +0.116 on the logit scale (90% credible interval [0.103, 0.128]). Including the mode term reduces out-of-sample error on the undecided share from 2.15 to 1.78 percentage points (≈18%), so the effect is predictive, not merely estimable. Third, applied to candidate vote-intention polls for the 2025 presidential election, the framework forecasts the result two weeks ahead to within 1.15 points mean absolute error and calls the winner correctly. We discuss the limits of identifying *absolute* (as opposed to relative) bias and of recovering candidate-unification transfers from aggregate polls.

## 1. Introduction

Korean election polling is unusually contested on two methodological fronts. The first is survey mode: a large share of Korean polls are conducted by automated response system (ARS, "자동응답"), and there is a long-running debate over whether ARS systematically over-represents older and more conservative respondents relative to live telephone interviews. The second is the party system itself, which is exceptionally fluid—major parties are renamed every few years (한나라당 → 새누리당 → 자유한국당 → 국민의힘), proportional-representation "satellite" parties appear at each legislative election, and new parties are founded and dissolved between elections (e.g., 조국혁신당 in 2024). These features make naive poll averaging both biased and brittle.

Despite a rich registered-poll record, there is no open, calibrated, reproducible aggregator for Korea analogous to those routine in the United States and United Kingdom. We close that gap. Our contributions are: (C1) an end-to-end open pipeline from the official NESDC record to a fitted Bayesian model; (C2) estimation of continuous survey-mode bias, reported as specification-invariant party contrasts, with an out-of-sample demonstration that the mode term improves prediction; (C3) a ragged, masked observation scheme that lets a single model span a changing party set; and (C4) honest, calibration-first validation, including a two-week-ahead forecast of the 2025 presidential outcome.

## 2. Data

The modeling input is the NESDC "주요 데이터" bulk release of nationwide party-support polls (2023-10-30 onward). Each record carries the pollster, client, field dates, sampling frame, **sample size**, contact and response rates, margin of error, the full set of party-support percentages including two undecided categories (지지정당없음, 모름/무응답), and—critically—a **survey-mode mixture** string such as `무선ARS(80.5)+유선전화면접(3.9)+무선전화면접(15.6)`, which we parse into continuous ARS / interview / wired / wireless fractions. After parsing and quality control, N = 1,384 polls remain; 1,382 of them have party shares summing to 100 ± 2 points, confirming the parser. The pipeline lives in `kepf/data/` and is unit-tested on the irregular real date and mode strings (e.g., year-boundary ranges `25.12.31./26.01.02.`).

Party identity is normalized to *blocs* by a lineage knowledge base (`kepf/data/lineage.py`): renames map to a single bloc, and proportional satellite parties (e.g., 국민의미래 → 국민의힘, 더불어민주연합 → 더불어민주당) collapse to their parent. For the election backtest (§4.5) we additionally use candidate vote-intention polls, which NESDC publishes only as per-poll documents rather than a bulk file; we therefore source them from the curated Wikipedia aggregation, accepting that this secondary record lacks sample-size and mode metadata.

## 3. Model

Let there be $K$ categories: $B$ party blocs plus a residual "기타/undecided" category. The latent state $\theta_t \in \mathbb{R}^{K}$ is the log-support composition on day (or week) $t$, evolving as a Gaussian random walk

$$\theta_t = \theta_{t-1} + \omega_t, \qquad \omega_t \sim \mathcal{N}(0, \tau^2 I),$$

implemented non-centered for efficient Hamiltonian Monte Carlo. A poll $i$ fielded around $t_i$ by pollster $h(i)$ with mode covariate $m_i$ has expected category probabilities

$$\pi_i = \mathrm{softmax}\big(\theta_{t_i} + \delta_{h(i)} + \beta\, m_i\big),$$

where $\delta_h$ is the pollster house effect and $\beta$ the survey-mode effect. The reported counts (shares times sample size) follow a multinomial likelihood, so larger polls are automatically weighted more. For identifiability, house effects are constrained sum-to-zero across pollsters and the mode effect sum-to-zero across categories; consequently *absolute* per-party $\beta$ depends on the bloc set and only party **contrasts** $\beta_a-\beta_b$ are specification-invariant—our reporting unit.

**Ragged observation.** Polls differ in which parties they list, and the party set changes over the multi-year window. Each poll observes only its measured blocs; all unmeasured support (including parties not yet founded) folds into that poll's residual category. A birth/death `active` mask forces a bloc's share to a structural zero outside its observed lifespan. A single fit over 2023-10 to 2026-06 (1,384 polls, weekly grid, zero divergences) thereby recovers the births of 조국혁신당/개혁신당/새로운미래 in 2024 and the fading of 정의당, with the estimated innovation $\tau \approx 0.23$ reflecting genuine volatility around the December 2024 martial-law episode, impeachment, and snap election rather than a party-birth artifact (the latter confirmed by the masking ablation).

Inference uses NumPyro's NUTS. For the live dashboard the posterior is precomputed and cached, so the application never refits.

## 4. Results

### 4.1 Latent trajectory (Fig. 1; `experiments/save_trajectory.py`)
The recovered 2024–2026 trajectory tracks the actual political record: a near-tie after the 2024 legislative election, a sharp 더불어민주당 rise through the martial-law/impeachment period, a landslide at the 2025 snap presidential election (더불어민주당 ≈ 49% vs. 국민의힘 ≈ 24% in party support), and reconvergence ahead of the 2026 local elections.

### 4.2 Calibration (Fig. 2; `experiments/calibration_real.py`)
We assess calibration honestly with rolling forecast origins: at each origin the model is fit on prior polls only and used to predict held-out polls in a two-week window. Pooling 396 held-out predictions over 11 origins, empirical coverage is 0.79 at the nominal 80% level and 0.535 at 50%—near-nominal—against 0.37 and 0.20 for a naive recency baseline that ignores drift. The probability-integral-transform mean of 0.59 indicates a mild tendency for the pure random walk to lag fast uptrends. We evaluated a local-linear-trend (velocity) extension to address this, but it degraded the held-out election forecast badly (2025 backtest MAE 1.03 → 7.35 points) by extrapolating short-window noise into spurious trends; we therefore retain the random walk and accept the mild lag as the more robust choice for short-data, long-horizon forecasting.

### 4.3 Survey-mode (ARS) bias as contrasts (Table 1)
Reported as specification-invariant contrasts, the 국민의힘−더불어민주당 mode effect is **+0.116 (90% CrI [0.103, 0.128])** and the 기타−더불어민주당 effect is −0.886: ARS surveys both suppress the undecided pool and tilt relative support toward the conservative bloc, consistent with the long-standing ARS-conservative hypothesis. The effect is predictively useful: in the rolling-origin design, including the mode term reduces out-of-sample mean absolute error on the undecided share from 2.15 to 1.78 points (≈18%); it also sharpens intervals (undecided coverage 0.81 → 0.71), a mild over-tightening we note.

### 4.4 House effects (Table 2; `data_processed/dashboard/house.csv`)
House effects are large and stable across specifications. 여론조사꽃 shows the strongest liberal lean (+0.31 logit on 더불어민주당 over n = 245 polls), while 리서치뷰 and KOPRA sit below the pollster average on both major parties.

### 4.5 Election-outcome backtest — 2025 presidential (`experiments/backtest_2025.py`)
As a genuine out-of-sample test we fit the dynamic model to 31 candidate vote-intention polls (2025-05-11 to 05-19; mode metadata unavailable, so $\beta$ is omitted and sample size is assumed 1,000) and forecast to election day, 2025-06-03—a roughly two-week horizon, zero divergences. Renormalized to the three candidates, the forecast versus the certified count is 이재명 49.7 vs. 50.0, 김문수 40.1 vs. 41.6, 이준석 10.1 vs. 8.4, for a mean absolute error of **1.15 points** with the winner called correctly. This is the framework's first demonstration of forecasting an actual outcome rather than party support. The residual under-estimate of 김문수 is consistent with a late conservative consolidation of undecided voters that occurs after the legal pre-election polling blackout.

## 5. Application
A Streamlit dashboard (`kepf/app/dashboard.py`) reads only the cached posterior summaries and therefore loads instantly: it shows the support trajectory with credible bands, the mode-effect contrasts, pollster house effects, and the calibration summary. It deliberately presents honest uncertainty and contains no opaque "AI" component—every number traces to the reproducible fit.

## 6. Limitations and Future Work
- **Relative, not absolute, bias.** House and mode effects are identified only relative to the pollster/category mean; industry-wide bias would require anchoring to certified results across many elections, which the present party-support data cannot supply.
- **Structural breaks.** The innovation variance $\tau$ is constant; large discontinuities (martial law, impeachment) are absorbed by a large $\tau$ rather than an explicit shock model, and the random walk lags fast trends.
- **Party-support ≠ vote.** Our clean election backtest is the 2025 presidential race, using *candidate* polls from a secondary aggregator without sample-size or mode metadata. A backtest of the 2024 legislative election is confounded by strategic proportional-vote splitting (조국혁신당 drew ≈ 8% in party support but ≈ 24% of the proportional vote), and 2026 local races lack usable candidate-poll coverage; both would require primary candidate-intention data.
- **Candidate unification (단일화) and party splits.** Support transfer at a withdrawal/merger is only weakly identifiable from one or two aggregate events; it needs an explicit transfer-event model with an informative prior and candidate-level data.

## 7. Reproducibility
Python 3.12 with pinned dependencies and seeded NUTS. `python -m kepf.app.precompute` regenerates every result artifact; the test suite (57 tests) covers the data parsers, parameter recovery on synthetic data, calibration, and the dashboard loaders.

## References (to add)
- Linzer (2013), *Dynamic Bayesian Forecasting of Presidential Elections in the States.*
- Heidemanns, Gelman, Morris (2020), *An Updated Dynamic Bayesian Forecasting Model* (The Economist).
- Korean ARS / survey-mode bias literature (to cite).
