"""Daily Heston fits to NIFTY options: free (all five numbers each day) and stabilised (κ, θ held
for a month at the median of the free fits over the 21 trading days to the previous month-end; v0,
ξ, ρ daily), each scored with SVI on the implied-vol-surface work's two hold-out tests."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from hc import surface as s
from hc.calibrate import NAMES, calibrate, model_iv

MIN_DAYS, MAX_DAYS = 7, 182
MIN_QUOTES = 8
N_EXPIRIES = 4
BAND = 3.0  # keep |k| ≤ BAND × at-the-money vol × √T: thin far wings (9 sd out on short expiries)
STAB_WINDOW = 21
SCHEMES = ("between", "wings")
CACHE = Path("data/derived")


def clean(date, day: pd.DataFrame) -> pd.DataFrame:
    """One day's out-of-the-money quotes with forwards (iv's rules): expiry, T, F, K, k, iv."""
    q = s.clean_quotes(day, s.forwards(day, pd.Timestamp(date)))
    return q.rename(columns={"strike": "K"})[["expiry", "T", "F", "K", "k", "iv"]]


def select(q: pd.DataFrame) -> pd.DataFrame:
    """Quotes within BAND standard deviations of the forward, at the nearest N_EXPIRIES expiries
    7-182 days out with at least MIN_QUOTES of them."""
    days = q["T"] * 365
    q = q[(days >= MIN_DAYS - 0.5) & (days <= MAX_DAYS + 0.5)]
    atm = q.loc[q["k"].abs().groupby(q["T"]).idxmin()].set_index("T")["iv"]
    sd = q["T"].map(atm) * np.sqrt(q["T"])
    q = q[q["k"].abs() <= BAND * sd]
    n = q.groupby("T")["K"].transform("size")
    q = q[n >= MIN_QUOTES]
    keep = np.sort(q["T"].unique())[:N_EXPIRIES]
    return q[q["T"].isin(keep)].sort_values(["T", "k"]).reset_index(drop=True)


def held_mask(q: pd.DataFrame, scheme: str) -> pd.Series:
    """iv's hold-out rules within each expiry, by strike order: "between" holds every third interior
    quote, "wings" the two lowest and two highest strikes."""
    idx = q.groupby("T")["k"].rank(method="first").astype(int) - 1
    n = q.groupby("T")["k"].transform("size")
    if scheme == "between":
        return (idx > 0) & (idx < n - 1) & (idx % 3 == 1)
    return (idx < 2) | (idx >= n - 2)


def _svi_errors(train: pd.DataFrame, held: pd.DataFrame) -> np.ndarray:
    out = np.full(len(held), np.nan)
    for T, h in held.groupby("T"):
        t = train[train["T"] == T]
        if len(t) < 6:
            continue
        f = s.fit_svi(t["k"].to_numpy(), (t["iv"] ** 2 * T).to_numpy(), T)
        if np.isfinite(f["a"]):
            p = {x: f[x] for x in s.PARAMS}
            out[held.index.get_indexer(h.index)] = s.svi_iv(p, h["k"].to_numpy(), T)
    return np.abs(out - held["iv"].to_numpy())


def _score(q: pd.DataFrame, fixed: dict | None) -> dict:
    """Hold-out misses of Heston (κ, θ held if `fixed`) and SVI on the same held quotes: expiries
    with fewer than 6 training quotes are left out for both, and a quote counts only where both
    give a finite implied vol; `<scheme>_dropped` counts the quotes left out that way."""
    out = {}
    for sc in SCHEMES:
        m = held_mask(q, sc).to_numpy()
        train, held = q[~m], q[m]
        n_train = held["T"].map(train.groupby("T").size()).fillna(0)
        held = held[n_train >= 6]
        f = calibrate(train, fixed=fixed)
        eh = np.abs(model_iv(held, f) - held["iv"].to_numpy())
        es = _svi_errors(train, held)
        ok = np.isfinite(eh) & np.isfinite(es)
        out[f"{sc}_heston"] = float(eh[ok].mean()) if ok.any() else np.nan
        out[f"{sc}_svi"] = float(es[ok].mean()) if ok.any() else np.nan
        out[f"{sc}_n"], out[f"{sc}_dropped"] = int(ok.sum()), int((~ok).sum())
    return out


def free_day(args) -> dict | None:
    """All five numbers fitted to the day's quotes, and both hold-out scores (Heston and SVI)."""
    date, q = args
    q = select(q)
    if q["T"].nunique() < 2:
        return None
    f = calibrate(q)
    return {"date": pd.Timestamp(date), "n": len(q), "expiries": q["T"].nunique(),
            **{n: f[n] for n in NAMES}, "rmse": f["rmse"], "ok": f["ok"], **_score(q, None)}


def stab_day(args) -> dict | None:
    """v0, ξ, ρ fitted with κ, θ held; both hold-out scores."""
    date, q, kt = args
    q = select(q)
    if q["T"].nunique() < 2:
        return None
    f = calibrate(q, fixed=kt)
    return {"date": pd.Timestamp(date), **{n: f[n] for n in NAMES}, "rmse": f["rmse"],
            **_score(q, kt)}


def month_kt(fits: pd.DataFrame) -> pd.DataFrame:
    """κ, θ in force on each day: the median of the free fits over the STAB_WINDOW trading days
    up to the previous month's last fit. Months with no earlier fits are left out."""
    fits = fits.sort_values("date")
    month = fits["date"].dt.to_period("M")
    rows = []
    for m in month.unique():
        past = fits[month < m].tail(STAB_WINDOW)
        if past.empty:
            continue
        rows.append(fits.loc[month == m, ["date"]].assign(kappa=past["kappa"].median(),
                                                          theta=past["theta"].median()))
    return pd.concat(rows, ignore_index=True)


def _free_raw(args):
    date, day = args
    return free_day((date, clean(date, day)))


def _stab_raw(args):
    date, day, kt = args
    return stab_day((date, clean(date, day), kt))


def run(opts: pd.DataFrame, workers: int | None = None) -> pd.DataFrame:
    """Free and stabilised fits for every day in `opts` (raw option rows), one row per day with the
    free columns plain and the stabilised ones prefixed s_."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    days = list(opts.groupby("date"))
    with ProcessPoolExecutor(workers) as ex:
        free = pd.DataFrame([r for r in ex.map(_free_raw, days, chunksize=4) if r])
        kt = month_kt(free).set_index("date")
        jobs = [(d, day, {"kappa": kt.at[d, "kappa"], "theta": kt.at[d, "theta"]})
                for d, day in days if d in kt.index]
        stab = pd.DataFrame([r for r in ex.map(_stab_raw, jobs, chunksize=4) if r])
    stab = stab.add_prefix("s_").rename(columns={"s_date": "date"})
    return free.merge(stab, on="date", how="left")


def fits(end: str, opts_loader=None) -> pd.DataFrame:
    """The daily fits up to `end`, from the cache in data/derived (not committed) or computed."""
    path = CACHE / f"fits_{end}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from hc.data import options

    out = run((opts_loader or options)(end=end))
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return out
