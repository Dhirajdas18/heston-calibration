# Pre-registration: once-only checks

Written and pushed on 2026-11-28, before any data after 2019-12-31 was read for these checks. Code: commit
`aa1c5c1` (`hc report check`). The check writes `runs/check.json` once and refuses to run again.

## Windows
- 2020-01-01 to 2022-12-31.
- 2023-01-01 to 2025-11-26 (later data is never read). Caveat: earlier work in this series has looked at
  NIFTY over these years, though not at these Heston fits.
- Days belong to a window by their origin date; a 21-day target window must end by 2025-11-26.

## What is frozen at its 2015-2019 value
- The free daily fit (chosen in finding 4); the fitting code, quote selection (nearest 4 expiries 7-182 days,
  at least 8 quotes, within 3 standard deviations), bounds (κ ≤ 20).
- The regression coefficients of the control model (India VIX, 30-day at-the-money implied, skew, volatility
  risk premium) and of the control + Heston model (ξ, ρ, v0 − θ, log 30-day expected variance), for both
  targets, fitted on every 2015-2019 day whose window ended by 2019-12-31 (docs/data/features.json).
- The scale factor of each 21-day variance forecast (realised ÷ forecast over 2015-2019 windows).
- The stabilised fit keeps its rule (κ, θ from the previous 21 trading days' free fits, past only).

## The rule (2a), unchanged
Heston features must lower the squared error of the next-21-day log realised variance or drawdown, paired
Diebold–Mariano t below zero with p under 0.05 (Newey–West, 21 lags), on 2015-2019 **and** in both windows
with the frozen coefficients. 2015-2019 already failed (finding 5: +2.2%, p 0.300; +3.2%, p 0.221), so
the rule cannot pass; the windows are run to see whether the result holds.

## Reported beside, deciding nothing
- Rolling refits (expanding window, monthly) of both models.
- 21-day QLIKE of Heston free, stabilised and at-the-money implied against the 20-day variance (frozen scale).
- Hold-out misses (between, wings) for free, stabilised and SVI; share of days with κ at its cap.

If the run crashes before printing anything, the code may be fixed and run again, with the fix committed and
noted here.
