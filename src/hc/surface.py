"""Forwards, Black-76 implied volatility and quote cleaning, copied unchanged from the
implied-vol-surface work (src/iv/surface.py) so both repos read the same quotes the same way.

Conventions
- Time to expiry T is calendar days / 365, from one settlement to another.
- Rates: a constant 6.5% a year (R), as in black-scholes-pricer, used only to discount option
  prices (Black-76) and in put-call parity. The forward itself comes from the option market, so
  no dividend estimate is needed.
- Log-moneyness k = ln(K / F). Total implied variance w = sigma^2 T.
- SVI is Gatheral's raw parameterisation, w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)).
"""

import numpy as np
import pandas as pd
from scipy.special import ndtr

R = 0.065  # constant annual rate for discounting (black-scholes-pricer's choice)
TICK = 0.05  # NSE's minimum price step: a quote at the tick carries no volatility information
MIN_DAYS, MAX_DAYS = 2, 365
PARITY_STRIKES = 5  # forward: median over the nearest strikes with both a call and a put
MIN_PARITY = 3  # fewer pairs than this and the futures settlement price is used instead
LEE = 2.0  # Roger Lee's bound on the total-variance slope in each wing
PARAMS = ("a", "b", "rho", "m", "sigma")


# --- Black-76 ------------------------------------------------------------------------------------


def black76(F, K, T, sigma, kind="call", r=R):
    """Black-76 price of a European option on a forward F: e^(-rT) [F N(d1) - K N(d2)] for a call.
    `kind` is "call"/"CE" or "put"/"PE". Works on scalars or arrays."""
    F, K, T, sigma = (np.asarray(x, dtype=float) for x in (F, K, T, sigma))
    sd = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(F / K) / sd + sd / 2
    d2 = d1 - sd
    call = _is_call(kind)
    undisc = np.where(call, F * ndtr(d1) - K * ndtr(d2), K * ndtr(-d2) - F * ndtr(-d1))
    return np.exp(-r * T) * undisc


def _is_call(kind):
    k = np.asarray(kind)
    return np.isin(k, ["call", "CE", "C"])


def implied_vol(price, F, K, T, kind="call", r=R, lo=1e-4, hi=5.0, tol=1e-12, iters=100):
    """Black-76 implied volatility for scalars or arrays.

    A bracketed Newton solver: each step is Newton's on the price, falling back to bisection
    whenever Newton would leave the current bracket [lo, hi], so it always converges. NaN where
    no volatility in [lo, hi] matches the price (at or below intrinsic value, or above the
    forward or strike that bounds the option's value)."""
    price, F, K, T = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (price, F, K, T)))
    kind = np.broadcast_to(np.asarray(kind), price.shape)
    scalar = price.ndim == 0
    price, F, K, T, kind = (np.atleast_1d(x).ravel() for x in (price, F, K, T, kind))
    target = price * np.exp(r * T)  # undiscounted
    call = _is_call(kind)
    intrinsic = np.where(call, np.maximum(F - K, 0), np.maximum(K - F, 0))
    upper = np.where(call, F, K)
    ok = (target > intrinsic) & (target < upper) & (T > 0) & np.isfinite(target)

    def undisc(sig):
        return black76(F, K, T, sig, kind, r=0.0)

    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    ok &= (undisc(a) <= target) & (undisc(b) >= target)
    x = np.full(price.shape, 0.2)
    sqrtT = np.sqrt(np.where(T > 0, T, 1.0))
    for _ in range(iters):
        f = undisc(x) - target
        a = np.where(f < 0, x, a)
        b = np.where(f >= 0, x, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            d1 = np.log(F / K) / (x * sqrtT) + x * sqrtT / 2
            vega = F * np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) * sqrtT
            step = x - f / vega
        bad = ~np.isfinite(step) | (step <= a) | (step >= b)
        new = np.where(bad, (a + b) / 2, step)
        done = np.abs(new - x) < tol
        x = new
        if np.all(done | ~ok):
            break
    out = np.where(ok, x, np.nan)
    return float(out[0]) if scalar else out


# --- Forwards ------------------------------------------------------------------------------------


def parity_forward(calls: pd.Series, puts: pd.Series, T: float, r: float = R,
                   ref: float | None = None, n: int = PARITY_STRIKES) -> tuple[float, int]:
    """Forward from put-call parity, F = K + e^(rT) (C - P), as the median over the `n` strikes
    nearest `ref` that have both a call and a put price (indexed by strike). Without `ref`, the
    strike where |C - P| is smallest stands in for the money. Returns (forward, pairs used);
    NaN and 0 when no strike has both."""
    both = pd.concat({"C": calls, "P": puts}, axis=1).dropna()
    if both.empty:
        return float("nan"), 0
    strikes = both.index.to_numpy(dtype=float)
    if ref is None or not np.isfinite(ref):
        ref = float(strikes[np.argmin(np.abs(both["C"] - both["P"]).to_numpy())])
    near = both.iloc[np.argsort(np.abs(strikes - ref), kind="stable")[:n]]
    f = near.index.to_numpy(dtype=float) + np.exp(r * T) * (near["C"] - near["P"]).to_numpy()
    return float(np.median(f)), len(near)


def forwards(day: pd.DataFrame, date, r: float = R) -> pd.DataFrame:
    """One day's forward for each expiry, from its option rows (expiry, strike, type, price,
    contracts, and fut_settle where a futures contract exists).

    Put-call parity on traded strikes nearest the money (`PARITY_STRIKES`, median) when at least
    `MIN_PARITY` strikes have a traded call and put, else the futures settlement price. Columns:
    expiry, T, F, source ("parity" or "futures"), pairs, fut_settle."""
    date = pd.Timestamp(date)
    rows = []
    traded = day[(day["contracts"] > 0) & (day["price"] > TICK)]
    for expiry, e in day.groupby("expiry"):
        T = (pd.Timestamp(expiry) - date).days / 365
        fut = e["fut_settle"].dropna()
        fut = float(fut.iloc[0]) if len(fut) else float("nan")
        t = traded[traded["expiry"] == expiry]
        calls = t[t["type"] == "CE"].groupby("strike")["price"].last()
        puts = t[t["type"] == "PE"].groupby("strike")["price"].last()
        F, pairs = parity_forward(calls, puts, T, r, ref=fut) if T > 0 else (float("nan"), 0)
        source = "parity"
        if pairs < MIN_PARITY:
            F, source = fut, "futures"
        rows.append({"expiry": pd.Timestamp(expiry), "T": T, "F": F, "source": source,
                     "pairs": pairs, "fut_settle": fut})
    out = pd.DataFrame(rows, columns=["expiry", "T", "F", "source", "pairs", "fut_settle"])
    return out[np.isfinite(out["F"])].reset_index(drop=True)


# --- Quotes --------------------------------------------------------------------------------------


def clean_quotes(day: pd.DataFrame, fwd: pd.DataFrame, r: float = R,
                 min_contracts: int = 1) -> pd.DataFrame:
    """The day's usable out-of-the-money quotes with implied volatility and total variance.

    Keeps options that traded (at least `min_contracts` contracts; an untraded row's close is
    stale), out of the money against the expiry's forward (puts below it, calls at or above),
    priced above the 0.05 tick and above intrinsic value, with 2 to 365 days to expiry.
    Columns: expiry, T, F, strike, type, price, contracts, oi, k, iv, w."""
    q = day.merge(fwd[["expiry", "T", "F"]], on="expiry", how="inner")
    q = q[(q["T"] >= MIN_DAYS / 365) & (q["T"] <= MAX_DAYS / 365)]
    q = q[(q["contracts"] >= min_contracts) & (q["price"] > TICK)]
    otm = ((q["type"] == "PE") & (q["strike"] < q["F"])) | (
        (q["type"] == "CE") & (q["strike"] >= q["F"]))
    q = q[otm].copy()
    if q.empty:
        return q.assign(k=[], iv=[], w=[])
    q["iv"] = implied_vol(q["price"].to_numpy(), q["F"].to_numpy(), q["strike"].to_numpy(),
                          q["T"].to_numpy(), q["type"].to_numpy(), r=r)
    q = q[np.isfinite(q["iv"])].copy()
    q["k"] = np.log(q["strike"] / q["F"])
    q["w"] = q["iv"] ** 2 * q["T"]
    cols = ["expiry", "T", "F", "strike", "type", "price", "contracts", "oi", "k", "iv", "w"]
    return q[cols].sort_values(["expiry", "k"]).reset_index(drop=True)


# --- SVI -----------------------------------------------------------------------------------------
