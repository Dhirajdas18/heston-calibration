"""Forecasting NIFTY's realised variance over the next h trading days from the close of day t, the
implied-vol-surface work's way: everything is total variance over the window (no annualising
choice). The target is the sum of the next h squared daily log returns; an implied or Heston
forecast is its annual variance times D / 365, D = calendar days from t to the h-th next trading
day.

Forecasts: Heston free and stabilised (expected average variance over D), at-the-money implied (SVI
total variance at k = 0, linear in T to D), India VIX (21 days), GJR-GARCH with Student-t shocks
refitted each January on returns before it (iv's code), EWMA (0.94) and the 20-day variance."""

import numpy as np
import pandas as pd

from hc import surface as s
from hc.heston import expected_var

HORIZONS = (5, 21, 63)
MIN_PAST = 250


def realised(close: pd.Series, horizons=HORIZONS) -> pd.DataFrame:
    """Origin date, h, window end, D (calendar days) and realised total variance of the next h
    returns; only windows that end inside the data."""
    r2 = np.log(close).diff() ** 2
    idx = close.index
    rows = []
    for h in horizons:
        s_ = r2.rolling(h).sum().shift(-h)  # at t: sum of r² over t+1..t+h
        ok = np.arange(len(idx)) + h < len(idx)
        rows.append(pd.DataFrame({"date": idx[ok], "h": h, "end": idx[np.arange(len(idx))[ok] + h],
                                  "realised": s_.to_numpy()[ok]}))
    out = pd.concat(rows, ignore_index=True)
    out["D"] = (out["end"] - out["date"]).dt.days
    return out


def atm_total(day: pd.DataFrame, D: float) -> float:
    """At-the-money SVI total variance interpolated linearly in T to D calendar days, as total
    variance over D. Shorter than the nearest expiry: that expiry's annual variance (flat), since
    before 2019 NIFTY had no expiry under a week; longer than the last: NaN."""
    t = D / 365
    if day["T"].max() < t:
        return np.nan
    if day["T"].min() > t:
        first = day.iloc[0]
        return float(first["w_atm"] / first["T"] * t)
    return float(np.interp(t, day["T"], day["w_atm"]))


def garch_paths(r_pct: pd.Series, horizons=HORIZONS, years=range(2015, 2020)) -> pd.DataFrame:
    """Date x horizon: GJR-t (refitted each January on returns before it) forecasts of the total
    variance (decimal) of the next h returns from each close. Copied from the implied-vol-surface
    work."""
    from arch import arch_model

    out = []
    hmax = max(horizons)
    for y in years:
        start = pd.Timestamp(y, 1, 1)
        upto = r_pct.loc[: pd.Timestamp(y, 12, 31)]
        if (upto.index < start).sum() < 450 or (upto.index >= start).sum() == 0:
            continue
        am = arch_model(upto, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t")
        first = upto.index[upto.index >= start][0]
        res = am.fit(last_obs=first, disp="off")
        fc = res.forecast(horizon=hmax, start=upto.index[upto.index < start][-1], reindex=False)
        cum = fc.variance.cumsum(axis=1)
        out.append(pd.DataFrame({h: cum.iloc[:, h - 1] / 1e4 for h in horizons}))
    g = pd.concat(out)
    return g[~g.index.duplicated(keep="last")]


def build(fits: pd.DataFrame, svi: pd.DataFrame, close: pd.Series, vix: pd.Series,
          horizons=HORIZONS) -> pd.DataFrame:
    """One row per origin day and horizon: realised and every forecast, as total variance."""
    out = realised(close, horizons)
    svi = svi[svi["converged"]].copy()
    svi["w_atm"] = [float(s.svi_w({x: r[x] for x in s.PARAMS}, 0.0)) for _, r in svi.iterrows()]
    by = {d: g.sort_values("T") for d, g in svi.groupby("date")}
    out["atm"] = [atm_total(by[d], D) if d in by else np.nan
                  for d, D in zip(out["date"], out["D"], strict=True)]
    f = fits.set_index("date")
    for col, pre in (("heston_free", ""), ("heston_stab", "s_")):
        vals = []
        for d, D in zip(out["date"], out["D"], strict=True):
            if d in f.index and np.isfinite(f.at[d, pre + "v0"]):
                p = {n: f.at[d, pre + n] for n in ("v0", "kappa", "theta")}
                vals.append(expected_var(p, D / 365) * D / 365)
            else:
                vals.append(np.nan)
        out[col] = vals
    r = np.log(close).diff().dropna()
    g = garch_paths(100 * r, horizons)
    out["garch"] = [g.at[d, h] if d in g.index else np.nan
                    for d, h in zip(out["date"], out["h"], strict=True)]
    r2 = r**2
    hist20 = r2.rolling(20).mean().reindex(close.index)
    ewma = r2.ewm(alpha=0.06, adjust=False).mean().reindex(close.index)
    out["hist20"] = hist20.reindex(out["date"]).to_numpy() * out["h"]
    out["ewma"] = ewma.reindex(out["date"]).to_numpy() * out["h"]
    v = vix.reindex(out["date"]).to_numpy()
    out["vix"] = np.where(out["h"] == 21, (v / 100) ** 2 * out["D"] / 365, np.nan)
    return out


def past_scale(df: pd.DataFrame, col: str, min_past: int = MIN_PAST) -> pd.Series:
    """For each row (one horizon), mean realised / mean forecast over the windows that ended before
    its origin date; NaN until at least `min_past` such windows exist."""
    ok = df[["realised", col]].notna().all(axis=1)
    done = df[ok].sort_values("end")
    ends = done["end"].to_numpy()
    cr, cf = done["realised"].cumsum().to_numpy(), done[col].cumsum().to_numpy()
    n = np.searchsorted(ends, df["date"].to_numpy(), side="left")
    k = np.full(len(df), np.nan)
    good = n >= min_past
    k[good] = cr[n[good] - 1] / cf[n[good] - 1]
    return pd.Series(k, index=df.index)


def qlike(y, f) -> np.ndarray:
    y = np.maximum(np.asarray(y, float), 1e-10)
    f = np.asarray(f, float)
    return y / f - np.log(y / f) - 1
