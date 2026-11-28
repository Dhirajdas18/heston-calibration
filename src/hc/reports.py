"""`hc report <topic>`: each topic's numbers and charts. Every README figure is printed here."""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hc import plots
from hc.data import PICK_END

DATA = Path("docs/data")
MC_PATHS = 200_000
DEMO = {"v0": 0.03, "kappa": 2.0, "theta": 0.04, "xi": 0.5, "rho": -0.6}  # a NIFTY-like setting


def _options(end: str) -> pd.DataFrame:
    from hc.data import options

    return options(end=end)


def daily_quotes(opts: pd.DataFrame):
    """Each day's cleaned out-of-the-money quotes (iv's rules), one frame per day."""
    from hc import surface as s

    for d, day in opts.groupby("date"):
        fwd = s.forwards(day, d)
        q = s.clean_quotes(day, fwd)
        if len(q):
            yield d, q


def pricer_chart(out_dir: Path) -> None:
    from hc.heston import implied

    k = np.linspace(-0.25, 0.2, 46)
    K = 100 * np.exp(k)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for j, rho in enumerate((-0.7, 0.0, 0.4)):
        iv = implied(100.0, K, 0.25, dict(DEMO, rho=rho))
        a.plot(k, 100 * iv, color=plots.SERIES[j], lw=2)
        plots.label_line_end(a, k[-1], 100 * iv[-1], f"ρ = {rho:g}", plots.SERIES[j])
    for j, xi in enumerate((0.2, 0.8)):
        iv = implied(100.0, K, 0.25, dict(DEMO, xi=xi))
        b.plot(k, 100 * iv, color=plots.SERIES[j + 3], lw=2, label=f"ξ = {xi:g}")
    b.legend(frameon=False, loc="upper right")  # the two lines end at the same level
    for ax, title in ((a, "Spot–vol correlation ρ tilts the smile"),
                      (b, "Vol of vol ξ bends it")):
        ax.set_xlabel("Log-moneyness ln(K/F), 3-month expiry")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    a.set_ylabel("Implied volatility (%)")
    fig.subplots_adjust(wspace=0.25, right=0.9)
    plots.save(fig, out_dir, "pricer")


def report_pricer(out_dir: Path) -> dict:
    """The option data on 2015-2019 and the Heston pricer's accuracy (against Monte Carlo and the
    constant-volatility limit) and speed."""
    from hc import surface as s
    from hc.heston import implied, mc_price, price

    opts = _options(PICK_END)
    per_day = [(d, q) for d, q in daily_quotes(opts)]
    n_exp = [q["expiry"].nunique() for _, q in per_day]
    n_q = [len(q) for _, q in per_day]
    errs, zs = [], []
    for T in (1 / 12, 0.25, 1.0):
        K = 100 * np.exp(np.array([-0.2, 0.0, 0.15]))
        steps = int(250 * T) + 20
        mc_c, se_c = mc_price(100.0, K, T, DEMO, n_paths=MC_PATHS, n_steps=steps, seed=3)
        mc_p, se_p = mc_price(100.0, K, T, DEMO, n_paths=MC_PATHS, n_steps=steps, seed=3,
                              kind="put")
        put = K < 100.0  # out of the money: puts below the forward, calls above
        mc, se = np.where(put, mc_p, mc_c), np.where(put, se_p, se_c)
        for j, k in enumerate(K):
            kind = "put" if put[j] else "call"
            h = implied(100.0, [k], T, DEMO, kind)[0]
            m = s.implied_vol(mc[j], 100.0, k, T, kind)
            m_se = s.implied_vol(mc[j] + se[j], 100.0, k, T, kind) - m
            errs.append(abs(h - m))
            zs.append(abs(h - m) / m_se)
    flat = dict(DEMO, xi=1e-4, rho=0.0, v0=0.04)
    Kg = 100 * np.exp(np.linspace(-0.3, 0.3, 13))
    bs_err = float(np.max(np.abs(price(100.0, Kg, 0.5, flat) / s.black76(100.0, Kg, 0.5, 0.2) - 1)))
    t0 = time.perf_counter()
    for _ in range(50):
        price(100.0, Kg, 0.25, DEMO)
    speed = 50 * len(Kg) / (time.perf_counter() - t0)
    res = {"days": len(per_day), "first": str(per_day[0][0].date()),
           "last": str(per_day[-1][0].date()),
           "expiries_median": float(np.median(n_exp)), "quotes_median": float(np.median(n_q)),
           "mc_max_vol_err": float(max(errs)), "mc_max_z": float(max(zs)), "bs_rel_err": bs_err,
           "prices_per_second": speed}
    out = {"days with quotes, 2015-2019": f"{res['days']} ({res['first']} to {res['last']})",
           "expiries and clean quotes a day (median)":
               f"{res['expiries_median']:.0f}, {res['quotes_median']:.0f}",
           "Heston vs Monte Carlo, out-of-the-money options (3 expiries × 3 strikes): largest gap; "
           "in Monte Carlo standard errors": (f"{100 * res['mc_max_vol_err']:.2f} vol points; "
                                               f"{res['mc_max_z']:.1f}"),
           "constant-vol limit vs Black-76, largest relative price gap": f"{bs_err:.1e}",
           "prices a second (one expiry, 13 strikes at a time)": f"{speed:,.0f}"}
    pricer_chart(out_dir)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "pricer.json").write_text(json.dumps(res, indent=1))
    return out


REPORTS = {"pricer": report_pricer}
