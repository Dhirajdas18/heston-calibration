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
- [ ] Calibration on made-up surfaces: which parameters can be recovered
- [ ] Daily NIFTY fits, free and stabilised, against SVI on held-out strikes
- [ ] Volatility forecasts: Heston against at-the-money implied vol and GARCH
- [ ] Risk signals beyond India VIX, implied vol, skew and the volatility risk premium
- [ ] Once-only checks on later years
- [ ] What to use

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

## Quick start

```bash
uv sync
HC_OPTIONS_DIR=/path/to/options uv run hc report pricer   # topics: pricer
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
- `src/hc/heston.py`: the Heston characteristic function, pricer, implied vols and Monte Carlo.
- `src/hc/reports.py`, `plots.py`, `site.py`: report numbers and charts, chart style, the lab page.
- Conventions: choices are made on 2015-2019 and checked once on 2020-2022 and 2023 – Nov 2025; T is calendar
  days / 365.
- Data: NSE F&O bhavcopy NIFTY options and the NSE lake, local only.
- Charts: every chart is a PNG plus an animated GIF made by `hc report`.

Research only, not investment advice. MIT licence.
