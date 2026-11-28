"""Fitting Heston to one day's quotes: least squares on vega-scaled price errors (≈ implied-vol
errors, without an implied-vol solve per evaluation), several starts, bounds; and made-up days with
a known answer."""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from hc import surface as s
from hc.heston import price

NAMES = ("v0", "kappa", "theta", "xi", "rho")
LO = {"v0": 1e-4, "kappa": 0.05, "theta": 1e-4, "xi": 0.01, "rho": -0.99}
HI = {"v0": 1.0, "kappa": 20.0, "theta": 1.0, "xi": 5.0, "rho": 0.99}
STARTS = ({"kappa": 2.0, "xi": 0.5, "rho": -0.5},
          {"kappa": 0.5, "xi": 1.0, "rho": -0.8},
          {"kappa": 8.0, "xi": 0.3, "rho": -0.3})
EXPIRY_DAYS = (7, 30, 60, 91)


def _vega(F, K, T, iv, r=s.R):
    d1 = (np.log(F / K) + 0.5 * iv**2 * T) / (iv * np.sqrt(T))
    return np.exp(-r * T) * F * np.sqrt(T) * np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) + 1e-12


def _slices(q: pd.DataFrame):
    """Per expiry: F, T, strikes, kinds, market prices, vegas."""
    out = []
    for (T, F), e in q.groupby(["T", "F"], sort=True):
        K, iv = e["K"].to_numpy(float), e["iv"].to_numpy(float)
        put = K < F
        mkt = np.where(put, s.black76(F, K, T, iv, "put"), s.black76(F, K, T, iv, "call"))
        out.append((F, T, K, put, mkt, _vega(F, K, T, iv)))
    return out


def _residuals(x, free, fixed, slices):
    p = dict(fixed, **dict(zip(free, x, strict=True)))
    res = []
    for F, T, K, put, mkt, vega in slices:
        call = price(F, K, T, p, "call")
        model = np.where(put, call - np.exp(-s.R * T) * (F - K), call)
        res.append((model - mkt) / vega)
    r = np.concatenate(res)
    return np.where(np.isfinite(r), r, 1.0)  # a failed evaluation counts as a 100-point miss


def calibrate(q: pd.DataFrame, fixed: dict | None = None, starts=STARTS) -> dict:
    """Fit Heston to quotes q [T, F, K, iv]; keys in `fixed` are held. Returns the five numbers,
    rmse (vol), n, ok."""
    fixed = dict(fixed or {})
    free = [n for n in NAMES if n not in fixed]
    slices = _slices(q)
    atm_var = float(np.median(q["iv"]) ** 2)
    best = None
    for st in starts:
        guess = {"v0": atm_var, "theta": atm_var, **st}
        x0 = [float(np.clip(guess[n], LO[n], HI[n])) for n in free]
        sol = least_squares(_residuals, x0, args=(free, fixed, slices),
                            bounds=([LO[n] for n in free], [HI[n] for n in free]), method="trf",
                            x_scale="jac", max_nfev=400)
        if np.isfinite(sol.cost) and (best is None or sol.cost < best.cost):
            best = sol
    p = dict(fixed, **dict(zip(free, best.x, strict=True)))
    r = _residuals(best.x, free, fixed, slices)
    return {**{n: float(p[n]) for n in NAMES}, "rmse": float(np.sqrt(np.mean(r**2))), "n": len(r),
            "ok": bool(best.success)}


def model_iv(q: pd.DataFrame, p: dict) -> np.ndarray:
    """Heston implied vols at the quotes' strikes (out-of-the-money side)."""
    from hc.heston import implied

    out = np.empty(len(q))
    for (T, F), e in q.groupby(["T", "F"]):
        K = e["K"].to_numpy(float)
        put = K < F
        out[q.index.get_indexer(e.index)] = np.where(
            put, implied(F, K, T, p, "put"), implied(F, K, T, p, "call"))
    return out


def synthetic_day(p: dict, rng, noise: float, strikes: int = 30) -> pd.DataFrame:
    """A made-up day: Heston implied vols at 4 expiries × `strikes` strikes, plus N(0, noise)."""
    rows = []
    for days in EXPIRY_DAYS:
        T = days / 365
        k = np.linspace(-0.15, 0.10, strikes) * np.sqrt(T / 0.25)
        rows.append(pd.DataFrame({"T": T, "F": 100.0, "K": 100.0 * np.exp(k)}))
    q = pd.concat(rows, ignore_index=True)
    q["iv"] = model_iv(q, p) + rng.normal(0, noise, len(q))
    return q


