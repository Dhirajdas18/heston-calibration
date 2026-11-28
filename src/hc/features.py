"""Do Heston's numbers say more about NIFTY's next 21 days than the usual option measures? Targets,
control features (India VIX, 30-day at-the-money implied, skew, volatility risk premium), Heston
features from the free daily fit, and expanding-window out-of-sample regressions."""

import numpy as np
import pandas as pd

from hc import surface as s
from hc.forecast import atm_total
from hc.heston import expected_var

H = 21
CONTROLS = ["ln_vix2", "ln_atm2", "skew", "vrp"]
HESTON = ["xi", "rho", "v0_theta", "ln_hvar"]
TARGETS = ["y_vol", "y_dd"]


def drawdown_ahead(close: pd.Series, h: int = H) -> pd.Series:
    """Largest fall from a running peak over closes t..t+h (peak starts at close t), positive; NaN
    when the window runs past the data."""
    c = close.to_numpy(float)
    out = np.full(len(c), np.nan)
    for i in range(len(c) - h):
        w = c[i: i + h + 1]
        out[i] = -float(np.min(w / np.maximum.accumulate(w) - 1))
    return pd.Series(out, close.index)


def _svi_measures(svi: pd.DataFrame) -> pd.DataFrame:
    """Per day: 30-day at-the-money implied vol and the 95/105 skew of the nearest monthly expiry
    at least 7 days out."""
    svi = svi[svi["converged"]].copy()
    svi["w_atm"] = [float(s.svi_w({x: r[x] for x in s.PARAMS}, 0.0)) for _, r in svi.iterrows()]
    rows = []
    for d, day in svi.groupby("date"):
        day = day.sort_values("T")
        atm = atm_total(day, 30)
        m = day[day["monthly"] & (day["days"] >= 7)]
        skew = np.nan
        if len(m):
            r = m.iloc[0]
            p = {x: r[x] for x in s.PARAMS}
            lo, hi = s.svi_iv(p, np.log([0.95, 1.05]), r["T"])
            skew = float(lo - hi)
        rows.append({"date": d, "atm30": np.sqrt(atm / (30 / 365)) if np.isfinite(atm) else np.nan,
                     "skew": skew})
    return pd.DataFrame(rows)


def table(fits: pd.DataFrame, svi: pd.DataFrame, close: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """One row per day: targets over the next 21 trading days, controls and Heston features; only
    rows where all exist."""
    idx = close.index
    r2 = np.log(close).diff() ** 2
    days_back = pd.Series(idx, idx).diff(H).dt.days
    rv_past = np.sqrt(r2.rolling(H).sum() * 365 / days_back)
    nxt = r2.rolling(H).sum().shift(-H)
    end = pd.Series(idx, idx).shift(-H)
    D = (end - pd.Series(idx, idx)).dt.days
    d = pd.DataFrame({"date": idx, "end": end.to_numpy(), "y_vol": np.log(nxt * 365 / D).to_numpy(),
                      "y_dd": drawdown_ahead(close).to_numpy(), "rv_past": rv_past.to_numpy(),
                      "vix": vix.reindex(idx).to_numpy() / 100})
    d = d.merge(_svi_measures(svi), on="date", how="inner")
    f = fits[["date", "v0", "kappa", "theta", "xi", "rho"]]
    d = d.merge(f, on="date", how="inner")
    d["ln_vix2"] = np.log(d["vix"] ** 2)
    d["ln_atm2"] = np.log(d["atm30"] ** 2)
    d["vrp"] = d["atm30"] - d["rv_past"]
    d["v0_theta"] = d["v0"] - d["theta"]
    d["ln_hvar"] = np.log([expected_var(r, 30 / 365) for r in d[["v0", "kappa", "theta"]]
                           .to_dict("records")])
    return d.dropna(subset=TARGETS + CONTROLS + HESTON + ["end"]).sort_values("date") \
        .reset_index(drop=True)


def fit_ols(df: pd.DataFrame, y: str, X: list[str]) -> np.ndarray:
    """Intercept then slopes."""
    A = np.column_stack([np.ones(len(df)), df[X].to_numpy(float)])
    return np.linalg.lstsq(A, df[y].to_numpy(float), rcond=None)[0]


def predict(df: pd.DataFrame, X: list[str], b: np.ndarray) -> np.ndarray:
    return b[0] + df[X].to_numpy(float) @ b[1:]


def rolling_oos(df: pd.DataFrame, y: str, X: list[str], min_train: int = 250) -> pd.Series:
    """Refit at each month-end on rows whose window ended by then (at least `min_train`), predict
    the next month's rows; NaN before the first refit."""
    out = pd.Series(np.nan, index=df.index)
    month = df["date"].dt.to_period("M")
    for m in month.unique():
        cut = df.loc[month < m, "date"].max()
        if pd.isna(cut):
            continue
        train = df[df["end"] <= cut]
        if len(train) < min_train:
            continue
        rows = month == m
        out[rows] = predict(df[rows], X, fit_ols(train, y, X))
    return out
