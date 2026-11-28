# Heston Calibration

[![CI](https://github.com/Dhirajdas18/heston-calibration/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhirajdas18/heston-calibration/actions/workflows/ci.yml)
[![Dashboard](https://github.com/Dhirajdas18/heston-calibration/actions/workflows/pages.yml/badge.svg)](https://dhirajdas18.github.io/heston-calibration/)

The Heston stochastic-volatility model fitted to NIFTY options every day, freely and with its slow parameters held
steady, and tested as a source of signals: do its five numbers forecast volatility and drawdowns better than
India VIX and the usual option measures? (Local archive of NSE's F&O bhavcopy, 2015 – Nov 2025; only derived
results are committed.)

**Live Heston lab: [dhirajdas18.github.io/heston-calibration](https://dhirajdas18.github.io/heston-calibration/)**,
move the five numbers and watch the volatility smile change.

## Features

- [x] The NIFTY option data and a Heston pricer written from scratch, checked against Black-76 and Monte Carlo
- [x] Calibration on made-up surfaces: which parameters can be recovered
- [x] Daily NIFTY fits, free and stabilised, against SVI on held-out strikes
- [x] Volatility forecasts: Heston against at-the-money implied vol and GARCH
- [x] Risk signals beyond India VIX, implied vol, skew and the volatility risk premium
- [x] Once-only checks on later years
- [x] What to use

## Findings

### 1. 120 clean NIFTY option quotes a day, and a pricer that matches Monte Carlo to 0.14 vol points

<a href="docs/img/pricer.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/pricer.png"><img src="docs/img/pricer.gif" alt="Heston implied-volatility smiles for a 3-month expiry: negative spot-vol correlation tilts the smile down to the right, higher vol of vol bends it more" width="720"></picture></a>

In Heston, volatility moves too: the variance v drifts back to a long-run level θ at speed κ, has its own
randomness ξ, and moves with the market with correlation ρ; v0 is today's variance. The pricer is written from
scratch: the model's characteristic function in the "little trap" form, Lewis's single integral, 512-point
Gauss–Legendre, discounting and implied volatility as Black-76 with a 6.5% rate. It is checked against
Black-76 in the constant-volatility limit and against a Monte Carlo simulation (full-truncation Euler, 200,000
paths, out-of-the-money options at 3 expiries and 3 strikes). The quotes are each day's out-of-the-money NIFTY
options, cleaned and with forwards from put–call parity, by the rules of the implied-volatility-surface work.

- **The data:** 1,222 trading days with quotes in 2015-2019, a median of 4 expiries and 120 clean quotes a day.
- **The pricer agrees with Monte Carlo.** The largest gap is 0.14 vol points, within 1.6 Monte Carlo standard
  errors; in the constant-volatility limit it matches Black-76 to 8.3e-08.
- **It is fast enough to fit daily.** About 140,000 option prices a second.
- **Each number has a job.** ρ below zero tilts the smile down to the right, as NIFTY's is; ξ bends it; v0 and θ
  set its level now and later; κ how fast one turns into the other.

### 2. The 21-day variance comes back within 0.3%; the reversion speed κ misses by 14%

<a href="docs/img/synthetic.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/synthetic.png"><img src="docs/img/synthetic.gif" alt="Left: fitted reversion speed against fitted long-run volatility for 20 noisy copies of one made-up day, falling along a line through the true values. Right: fit error with reversion speed held at values from 0.1 to 12, nearly flat from 0.2 to 3 and rising above 4" width="720"></picture></a>

Before fitting the market, the calibrator is tried where the answer is known. Made-up days are drawn from
Heston with set numbers (a calm, a normal and a stressed day), at 4 expiries (7 to 91 days) × 30 strikes,
with random noise of 0 to 1 vol point added to each quote, and refitted 20 times each. The fit minimises
price errors divided by vega (about the error in implied vol), with bounds and three starting points. A
second test holds κ at values from 0.1 to 12 and refits the rest, to see how much the fit cares.

- **v0, ξ and ρ come back well.** On the normal day with 0.5 vol points of noise the typical misses are
  0.7% (v0), 3.9% (ξ) and 0.017 (ρ).
- **κ and θ trade off.** κ misses by 14.0% and θ by 5.7%; across the 20 copies their fits move in opposite
  directions (correlation −0.83): a faster pull towards a lower level prices the same options.
- **The fit barely tells κ values apart.** Any κ from 0.22 to 3.17 fits within 0.01 vol points of the best
  (true value 2).
- **What matters for forecasting is pinned down.** The variance expected over the next 21 days, which mixes
  v0, κ and θ, misses by only 0.3%, and by 0.6% even at 1 vol point of noise.
- **More noise, worse κ.** At 1 vol point κ misses by 35.2%. This is why a stabilised fit, with κ and θ held
  for a month, is tested next against the free daily fit.

### 3. On NIFTY the free fit beats the stabilised one, and SVI beats both

<a href="docs/img/daily.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/daily.png"><img src="docs/img/daily.gif" alt="Left: the free fit's reversion speed jumps between about 1 and the cap of 20 from day to day, while the stabilised value steps monthly. Right: monthly average miss on held-out end strikes, lowest for SVI, then free Heston, then stabilised Heston" width="720"></picture></a>

Heston is fitted to every NIFTY trading day of 2015-2019 two ways. The free fit sets all five numbers each
day. The stabilised fit holds κ and θ for a month at the median of the free fits over the 21 trading days
up to the previous month-end, and fits v0, ξ and ρ daily. Quotes are the nearest 4 expiries 7 to 182 days
out (at least 8 quotes each), within 3 standard deviations of the forward (|ln(K/F)| ≤ 3 × at-the-money vol
× √T), a limit chosen while building on 2015-2019 trial days. Both fits, and SVI fitted separately to each
expiry, are judged on the implied-volatility-surface work's two hold-out tests ("between": every third strike
inside the range; "wings": the two lowest and two highest strikes), on the same hidden quotes (an expiry
left with fewer than 6 quotes to fit is left out for every method; 1 of 15,436 wings quotes had no finite
value and was dropped). January 2015
has no stabilised values and is left out. The rule for choosing between free and stabilised was fixed before
this run: the better 21-day volatility forecast in finding 4 decides.

- **The free fit misses less.** On hidden quotes: 0.51 vol points against 0.76 for the stabilised fit between
  strikes (paired t −9.25), and 1.17 against 1.36 on the wings (t −8.21), over 1,202 days.
- **SVI misses least.** 0.24 between and 0.84 on the wings (free Heston against SVI: t 14.06 and 12.46).
  SVI uses five numbers for each expiry; Heston uses five for the whole day.
- **Holding κ and θ doesn't steady what matters.** The variance expected over the next 21 days moves 6.7% a
  day (median) in the free fit and 6.8% in the stabilised one; v0 moves 10.7% and 11.2% a day.
- **κ is often at the cap.** The free fit puts κ at the upper limit of 20 on 42% of days, and its median
  daily change is 12.1%. Typical (median) values: v0 0.0207, θ 0.0235, ξ 1.32, ρ −0.416.

### 4. As a volatility forecast, Heston matches at-the-money implied vol but doesn't beat it

<a href="docs/img/forecast.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/forecast.png"><img src="docs/img/forecast.gif" alt="Bars of forecast loss relative to the last 20 days' variance for the next 5, 21 and 63 trading days: scaled Heston and scaled at-the-money implied about 22 to 36% lower, GJR-GARCH and EWMA less" width="720"></picture></a>

From each NIFTY close of 2015-2019, the variance of the next 5, 21 and 63 trading days is forecast, all as
total variance over the window. Heston's forecast is the average variance its fitted numbers expect over the
window (v0 drifting towards θ at speed κ), times the window's calendar time. The others: at-the-money implied
(SVI from the implied-volatility-surface work, interpolated to the window; for windows shorter than the
nearest expiry, that expiry's level), India VIX (21 days), GJR-GARCH with Student-t shocks refitted each
January, EWMA and the last 20 days' variance as the baseline. Forecasts that run high on average are also
scaled by realised ÷ forecast over windows that had already ended (at least 250, so scoring starts in 2016).
Loss is QLIKE; t statistics are paired with Newey–West lags equal to the horizon. The rule for free against
stabilised was fixed before this run: lower 21-day scaled loss, a tie going to the smaller hold-out miss.

- **The free fit goes forward.** At 21 days free and stabilised are a tie (t −1.53), so the smaller miss on
  held-out end strikes (finding 3) decides it.
- **Raw Heston forecasts run high.** At 21 days the free fit's forecast averages 1.51 times what happened,
  against 1.27 for at-the-money implied and 1.30 for GJR-GARCH.
- **Scaled, Heston and implied are level.** 21-day loss against the 20-day variance: Heston free −34.4%,
  at-the-money implied −35.7% (Heston against implied t 1.03); 63 days: −35.6% and −34.0% (t −0.31).
- **Heston is ahead at 5 days, with a caveat.** −24.6% against −21.7% (t −2.50), but before 2019 the
  shortest NIFTY expiry was weeks away, so implied vol there is the nearest expiry's level.
- **GARCH trails the option-based forecasts.** Scaled GJR-GARCH: −15.1%, −17.7% and −24.9% at 5, 21 and
  63 days; at 21 days the free Heston forecast beats it with t −1.85.

### 5. Heston's numbers add nothing beyond VIX, implied vol, skew and the risk premium

<a href="docs/img/features.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/features.png"><img src="docs/img/features.gif" alt="NIFTY's realised volatility over the next 21 days, 2016-2019, with two forecasts that sit almost on top of each other: the control model and the control model plus Heston's numbers" width="720"></picture></a>

The test set before the run: does adding Heston's numbers from the free daily fit (vol of vol ξ, spot–vol
correlation ρ, v0 − θ and the log of its 30-day expected variance) improve the out-of-sample forecast of
NIFTY's next 21 trading days over a model that already has India VIX, 30-day at-the-money implied vol (log
variance), the skew (95% put minus 105% call implied vol at the nearest monthly expiry) and the volatility
risk premium (30-day implied minus the last 21 days' realised vol)? Two targets: the log of the next 21 days'
realised variance and the largest fall from a peak over them. Both models are plain least squares, refitted
each month-end on days whose 21-day window had already ended (at least 250), so forecasts start in March
2016. Pass: lower squared error, paired t below zero with p under 0.05 (Newey–West, 21 lags), on either
target.

- **The rule fails.** Adding Heston makes the volatility forecast 2.2% worse (t 1.04, p 0.300) and the
  drawdown forecast 3.2% worse (t 1.22, p 0.221), over 916 days.
- **Heston's expected variance is VIX again.** Its correlation with log VIX² is 0.98. ρ correlates −0.55
  with the skew and ξ 0.47 with log VIX².
- **v0 − θ is sometimes extreme.** On 20 days θ sat at its bound of 1 or κ fell below 0.1, and v0 − θ
  reached −0.99.

### 6. Checked once on later years: no gain in 2020-2022, clearly worse in 2023-2025

<a href="docs/img/check.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/check.png"><img src="docs/img/check.gif" alt="Bars of the change in forecast error when Heston's numbers are added: small increases in 2015-2019, about zero in 2020-2022, and increases of about 15% for volatility and 28% for drawdown in 2023-2025" width="720"></picture></a>

The rule, the windows and what stays frozen were written down and pushed first
([`runs/preregistration.md`](runs/preregistration.md)), then `hc report check` ran once on 2020-2022 and on
2023 to 26 Nov 2025 and wrote [`runs/check.json`](runs/check.json). The regression coefficients and the
forecast scale factors stay at their 2015-2019 values; rolling refits are reported beside and decide
nothing. Earlier work in this series has looked at NIFTY over 2023-2025, though not at these fits.

- **The rule fails, as it had to.** It needed a pass in 2015-2019 and in both windows; 2015-2019 failed.
- **2020-2022: no difference.** With Heston the error changes by −0.6% (volatility, p 0.827) and +0.1%
  (drawdown, p 0.953), over 745 days.
- **2023-2025: clearly worse.** +14.9% (t 3.43, p 0.001) and +27.9% (t 3.74, p 0.000), over 694 days;
  with monthly refits still +8.7% and +9.3%.
- **The other results hold.** Scaled 21-day forecasts: Heston free −63.5% against implied −66.4% in
  2023-2025 (t 1.03). Hold-out misses stay in the order SVI, free, stabilised in both windows (wings 0.71,
  1.16, 1.26 vol points in 2023-2025, scored before the review fix noted in finding 7), and κ sits at its
  cap on 76% and 87% of days.

### 7. What to use: SVI for the smile, implied vol for forecasts, and no Heston signals

<a href="docs/img/verdict.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/verdict.png"><img src="docs/img/verdict.gif" alt="Left: miss on held-out end strikes by period, lowest for SVI, then free Heston, then stabilised Heston, in 2015-2019, 2020-2022 and 2023-2025. Right: 21-day forecast loss against the 20-day variance for scaled Heston and scaled at-the-money implied, close to each other in every period" width="720"></picture></a>

The saved results of findings 3 to 6, side by side (`hc report verdict` reads them and recomputes nothing).
2015-2019 forecasts are scaled with past windows only; the later periods use the 2015-2019 scale, frozen.

- **For the smile, SVI.** Its miss on held-out end strikes is 0.84, 1.41 and 0.71 vol points in the three
  periods, against 1.17, 2.09 and 1.16 for free Heston and 1.36, 2.43 and 1.26 for stabilised Heston.
  (The later periods' hold-out misses were computed by the once-only check before a review made SVI and
  Heston use exactly the same quotes; in 2015-2019 that change moved the wings misses by 0.01.)
- **For a volatility forecast, at-the-money implied (or India VIX), scaled.** 21-day loss against the 20-day
  variance: −35.7%, +8.9% and −66.4%, with Heston at −34.4%, +7.3% and −63.5%; the gap is never
  significant (Heston against implied t 1.03, −0.85, 1.03), and implied needs no calibration.
- **For warning signs, leave Heston out.** Added to India VIX, implied vol, skew and the risk premium, its
  numbers changed the volatility error by +2.2%, −0.6% and +14.9%, and the drawdown error by +3.2%, +0.1%
  and +27.9%.
- **What Heston is good for here.** Seeing what each number does to the smile (the lab above).

## Quick start

```bash
uv sync
HC_OPTIONS_DIR=/path/to/options HC_LAKE_DIR=/path/to/lake uv run hc report pricer   # topics: pricer, synthetic, daily, forecast, features, checkview, verdict
uv run python scripts/build_site.py                      # site/index.html from docs/data
uv run pytest
```

The findings need the local NIFTY options archive (`nifty_options.parquet`, `HC_OPTIONS_DIR`) and the NSE lake
(`HC_LAKE_DIR`); neither is committed, and nothing after 26 Nov 2025 is read. Tests run on made-up cases; one
runs the lab's formulas in node against Python.

## Design

- `src/hc/data.py`: the options and lake readers, filtered at read time to 26 Nov 2025.
- `src/hc/surface.py`: Black-76, implied vol, forwards and quote cleaning, copied from the implied-vol-surface
  work.
- `src/hc/heston.py`: the Heston characteristic function, pricer, implied vols, Monte Carlo and expected
  variance.
- `src/hc/calibrate.py`: least-squares fit of one day's quotes (all five numbers, or some held) and made-up
  days with known numbers.
- `src/hc/daily.py`: daily free and stabilised fits, quote selection, hold-out tests (cached in
  `data/derived`, not committed); `stats.py`: Diebold–Mariano test.
- `src/hc/forecast.py`: realised variance windows, the implied, Heston, GARCH, EWMA and 20-day forecasts,
  past-only scaling, QLIKE.
- `src/hc/features.py`: next-21-day targets, control and Heston features, expanding-window regressions.
- `src/hc/reports.py`, `plots.py`, `site.py`: report numbers and charts, chart style, the lab page.
- Conventions: choices are made on 2015-2019 and checked once on 2020-2022 and 2023 – Nov 2025; T is calendar
  days / 365.
- Data: NSE F&O bhavcopy NIFTY options and the NSE lake, local only.
- Charts: every chart is a PNG plus an animated GIF made by `hc report`.

Research only, not investment advice. MIT licence.
