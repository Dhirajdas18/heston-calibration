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


SETS = {"calm": {"v0": 0.015, "kappa": 3.0, "theta": 0.03, "xi": 0.5, "rho": -0.6},
        "normal": {"v0": 0.025, "kappa": 2.0, "theta": 0.04, "xi": 0.6, "rho": -0.7},
        "stressed": {"v0": 0.08, "kappa": 4.0, "theta": 0.045, "xi": 1.0, "rho": -0.5}}
NOISE = (0.0, 0.0025, 0.005, 0.01)  # implied-vol noise, 0 to 1 vol point
SEEDS = 20
HORIZON = 21 / 365  # the forecast horizon topic 4 scores


def recovery_errors(true: dict, fits: list[dict]) -> dict:
    """Median error per number: relative for v0, κ, θ, ξ, absolute for ρ, and relative for the
    expected variance over the next 21 days."""
    from hc.heston import expected_var

    out = {}
    for n in ("v0", "kappa", "theta", "xi"):
        out[n] = float(np.median([abs(f[n] / true[n] - 1) for f in fits]))
    out["rho"] = float(np.median([abs(f["rho"] - true["rho"]) for f in fits]))
    ev = expected_var(true, HORIZON)
    out["var21"] = float(np.median([abs(expected_var(f, HORIZON) / ev - 1) for f in fits]))
    return out


def synthetic_chart(out_dir: Path, cloud: list[dict], true: dict, prof: pd.DataFrame) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    a.scatter([f["kappa"] for f in cloud], [100 * np.sqrt(f["theta"]) for f in cloud], s=22,
              color=plots.SERIES[0], edgecolor=plots.SURFACE, linewidth=0.8, zorder=3)
    a.scatter([true["kappa"]], [100 * np.sqrt(true["theta"])], s=90, marker="X",
              color=plots.SERIES[1], zorder=4)
    a.annotate("true values", (true["kappa"], 100 * np.sqrt(true["theta"])), xytext=(10, -16),
               textcoords="offset points", color=plots.SERIES[1])
    a.set_xlabel("Fitted reversion speed κ (per year)")
    a.set_ylabel("Fitted long-run volatility √θ (%)")
    a.set_title("Noisy copies of one day: faster κ, lower θ", loc="left")
    b.plot(prof["kappa"], 100 * prof["rmse"], color=plots.SERIES[0], lw=2, marker="o", ms=4)
    b.axvline(true["kappa"], color=plots.SERIES[1], lw=1, ls="--")
    b.set_xscale("log")
    b.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    b.minorticks_off()
    b.set_xlabel("Reversion speed κ held at (per year, log scale)")
    b.set_ylabel("Fit error, other numbers refitted (vol points)")
    b.set_title("κ from 0.2 to 3 fits almost equally well", loc="left")
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
    fig.subplots_adjust(wspace=0.32)
    plots.save(fig, out_dir, "synthetic")


def report_synthetic(out_dir: Path) -> dict:
    """Calibration on made-up days with known numbers: what comes back, how noise hurts, and the
    κ–θ trade-off."""
    from hc.calibrate import calibrate, synthetic_day

    table, cloud = {}, []
    for name, true in SETS.items():
        for noise in NOISE:
            fits = []
            for seed in range(SEEDS):
                q = synthetic_day(true, np.random.default_rng(1000 * seed + 7), noise)
                fits.append(calibrate(q))
            table[f"{name}|{noise}"] = recovery_errors(true, fits)
            if name == "normal" and noise == 0.005:
                cloud = fits
    true = SETS["normal"]
    kt = float(np.corrcoef([f["kappa"] for f in cloud], [f["theta"] for f in cloud])[0, 1])
    q = synthetic_day(true, np.random.default_rng(7), 0.005)
    free_rmse = calibrate(q)["rmse"]
    prof = pd.DataFrame([{"kappa": k, **{x: calibrate(q, fixed={"kappa": k})[x]
                                         for x in ("rmse", "theta")}}
                         for k in np.geomspace(0.1, 12, 19)])
    flat = prof[prof["rmse"] <= free_rmse + 0.0001]  # within 0.01 vol pt of the best fit
    res = {"table": table, "kappa_theta_corr": kt, "free_rmse": free_rmse,
           "flat_kappa": [float(flat["kappa"].min()), float(flat["kappa"].max())],
           "profile": prof.to_dict("list")}
    out = {}
    for noise in NOISE:
        t = table[f"normal|{noise}"]
        out[f"normal day, noise {100 * noise:g} vol pts: median error v0/κ/θ/ξ (%), ρ (abs), "
            "21-day variance (%)"] = (
            " / ".join(f"{100 * t[n]:.1f}" for n in ("v0", "kappa", "theta", "xi"))
            + f", {t['rho']:.3f}, {100 * t['var21']:.1f}")
    for name in ("calm", "stressed"):
        t = table[f"{name}|0.005"]
        out[f"{name} day, noise 0.5: κ / θ / 21-day variance error (%)"] = (
            f"{100 * t['kappa']:.1f} / {100 * t['theta']:.1f} / {100 * t['var21']:.1f}")
    out["κ–θ correlation of fits (normal, 0.5 noise, 20 copies)"] = f"{kt:.2f}"
    out["κ range fitting within 0.01 vol pts of the best (one copy)"] = (
        f"{res['flat_kappa'][0]:.2f} to {res['flat_kappa'][1]:.2f} (true 2)")
    synthetic_chart(out_dir, cloud, true, prof)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "synthetic.json").write_text(json.dumps(res, indent=1))
    return out


POS = ("v0", "kappa", "theta", "xi")


def common(f: pd.DataFrame) -> pd.DataFrame:
    """Days where the free fit, the stabilised fit and SVI all have both hold-out errors."""
    cols = [f"{sc}_{m}" for sc in ("between", "wings") for m in ("heston", "svi")]
    cols += [f"s_{sc}_heston" for sc in ("between", "wings")]
    return f.dropna(subset=cols).sort_values("date").reset_index(drop=True)


def stability(f: pd.DataFrame, prefix: str = "") -> dict:
    """Median day-to-day change: relative (|log change|) for v0, κ, θ, ξ and the 21-day expected
    variance, absolute for ρ."""
    from hc.heston import expected_var

    out = {n: float(np.median(np.abs(np.diff(np.log(f[prefix + n]))))) for n in POS}
    out["rho"] = float(np.median(np.abs(np.diff(f[prefix + "rho"]))))
    ev = [expected_var({n: r[prefix + n] for n in ("v0", "kappa", "theta")}, HORIZON)
          for _, r in f.iterrows()]
    out["var21"] = float(np.median(np.abs(np.diff(np.log(ev)))))
    return out


def daily_chart(out_dir: Path, f: pd.DataFrame) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    a.plot(f["date"], f["kappa"], color=plots.SERIES[0], lw=0.8, alpha=0.7, label="free (daily)")
    a.plot(f["date"], f["s_kappa"], color=plots.SERIES[1], lw=2, label="stabilised (monthly)")
    a.set_ylabel("Reversion speed κ (per year)")
    a.set_title("The free fit’s κ jumps around, often at the cap", loc="left")
    a.legend(frameon=False, loc="lower left")
    m = f.set_index("date")[["wings_heston", "s_wings_heston", "wings_svi"]].resample("ME").mean()
    for j, (c, lab) in enumerate((("wings_heston", "Heston free"), ("s_wings_heston",
                                  "Heston stabilised"), ("wings_svi", "SVI per expiry"))):
        b.plot(m.index, 100 * m[c], color=plots.SERIES[j], lw=2, label=lab)
    b.set_ylabel("Miss on the end strikes (vol points)")
    b.set_title("Held-out end strikes: SVI misses least", loc="left")
    b.legend(frameon=False, loc="upper right")
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
    fig.subplots_adjust(wspace=0.28)
    plots.save(fig, out_dir, "daily")


def report_daily(out_dir: Path) -> dict:
    """Heston fitted to every NIFTY trading day 2015-2019, free and stabilised, scored with SVI on
    held-out quotes; day-to-day stability."""
    from hc.daily import fits
    from hc.stats import dm

    f = common(fits(PICK_END))
    res = {"days": len(f), "first": str(f["date"].min().date()),
           "last": str(f["date"].max().date()), "quotes_median": float(f["n"].median()),
           "expiries_median": float(f["expiries"].median()),
           "rmse": {"free": float(f["rmse"].median()), "stab": float(f["s_rmse"].median())},
           "kappa_at_cap": float((f["kappa"] > 19.9).mean()),
           "params": {n: [float(f[n].quantile(q)) for q in (0.1, 0.5, 0.9)]
                      for n in ("v0", "kappa", "theta", "xi", "rho")},
           "stab_kappa_at_cap": float((f["s_kappa"] > 19.9).mean())}
    for sc in ("between", "wings"):
        res[sc] = {"free": float(f[f"{sc}_heston"].mean()),
                   "stab": float(f[f"s_{sc}_heston"].mean()),
                   "svi": float(f[f"{sc}_svi"].mean()),
                   "dm_free_vs_stab": dm(f[f"{sc}_heston"] - f[f"s_{sc}_heston"]),
                   "dm_free_vs_svi": dm(f[f"{sc}_heston"] - f[f"{sc}_svi"])}
    res["stability"] = {"free": stability(f), "stab": stability(f, "s_")}
    res["dropped"] = {sc: [int(f[f"{sc}_dropped"].sum()), int((f[f"{sc}_n"]
                                                             + f[f"{sc}_dropped"]).sum())]
                      for sc in ("between", "wings")}
    out = {"days scored (all three fits, both hold-outs)": f"{res['days']} ({res['first']} to "
           f"{res['last']}); median {res['quotes_median']:.0f} quotes, "
           f"{res['expiries_median']:.0f} expiries",
           "in-sample error, median (vol pts): free / stabilised":
               f"{100 * res['rmse']['free']:.2f} / {100 * res['rmse']['stab']:.2f}"}
    for sc in ("between", "wings"):
        r = res[sc]
        out[f"hold-out '{sc}', mean miss (vol pts): free / stabilised / SVI"] = (
            f"{100 * r['free']:.2f} / {100 * r['stab']:.2f} / {100 * r['svi']:.2f}")
        out[f"  free vs stabilised t, p; free vs SVI t, p ({sc})"] = (
            f"{r['dm_free_vs_stab'][0]:.2f}, {r['dm_free_vs_stab'][1]:.3f}; "
            f"{r['dm_free_vs_svi'][0]:.2f}, {r['dm_free_vs_svi'][1]:.3f}")
    for k in ("free", "stab"):
        st = res["stability"][k]
        out[f"median daily change ({k}): v0 / κ / θ / ξ (%), ρ, 21-day variance (%)"] = (
            " / ".join(f"{100 * st[n]:.1f}" for n in POS)
            + f", {st['rho']:.3f}, {100 * st['var21']:.1f}")
    out["held quotes left out (no finite value from Heston or SVI): between, wings"] = ", ".join(
        f"{v[0]:,} of {v[1]:,}" for v in res["dropped"].values())
    out["share of days at the κ cap of 20: free / stabilised"] = (
        f"{100 * res['kappa_at_cap']:.0f}% / {100 * res['stab_kappa_at_cap']:.0f}%")
    out["free fit, 10/50/90%: v0, κ, θ, ξ, ρ"] = "; ".join(
        "/".join(f"{x:.3g}" for x in v) for v in res["params"].values())
    daily_chart(out_dir, f)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "daily.json").write_text(json.dumps(res, indent=1))
    return out


FC_NAMES = {"heston_free": "Heston free", "heston_stab": "Heston stabilised",
            "atm": "at-the-money implied", "vix": "India VIX", "garch": "GJR-GARCH", "ewma": "EWMA"}
SCALED = ("heston_free", "heston_stab", "atm", "vix", "garch")  # forecasts with a level bias


def forecast_table(end: str = PICK_END) -> pd.DataFrame:
    """Every forecast and its past-only scaled version, for each origin day and horizon."""
    from hc.daily import fits
    from hc.data import market, svi_daily
    from hc.forecast import build, past_scale

    m = market(end=end).set_index("date")
    d = build(fits(end), svi_daily(end), m["nifty"].dropna(), m["vix"])
    parts = []
    for _, g in d.groupby("h"):
        g = g.copy()
        for c in SCALED:
            g[c + "_scaled"] = g[c] * past_scale(g, c)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def forecast_chart(out_dir: Path, rel: dict) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.7))
    show = ["heston_free_scaled", "heston_stab_scaled", "atm_scaled", "garch_scaled", "ewma"]
    hs = sorted(rel)
    width = 0.16
    for j, c in enumerate(show):
        x = np.arange(len(hs)) + (j - 2) * width
        y = [100 * rel[h][c][0] for h in hs]
        name = FC_NAMES[c.replace("_scaled", "")] + (", scaled" if c.endswith("_scaled") else "")
        ax.bar(x, y, width * 0.9, color=plots.SERIES[j], label=name)
    ax.axhline(0, color=plots.MUTED, lw=1)
    ax.set_xticks(np.arange(len(hs)), [f"next {h} trading days" for h in hs])
    ax.set_ylabel("Forecast loss vs the 20-day variance (%)")
    ax.set_title("Below zero beats the last 20 days’ variance (QLIKE, 2016-2019)", loc="left")
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, -0.32))
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(bottom=0.25)
    plots.save(fig, out_dir, "forecast")


def report_forecast(out_dir: Path) -> dict:
    """Forecasting NIFTY's realised variance over 5, 21, 63 days, 2015-2019, scored by QLIKE on days
    where every past-only scaled forecast exists; the free/stabilised winner by rule 1a."""
    from hc.forecast import qlike
    from hc.stats import dm

    d = forecast_table()
    res, out, rel = {"h": {}}, {}, {}
    for h, g in d.groupby("h"):
        cols = [c for c in ("heston_free", "heston_stab", "atm", "garch", "ewma", "hist20")]
        cols += [c + "_scaled" for c in ("heston_free", "heston_stab", "atm", "garch")]
        if h == 21:
            cols += ["vix", "vix_scaled"]
        g = g.dropna(subset=cols + ["realised"]).sort_values("date")
        base = qlike(g["realised"], g["hist20"])
        loss = {c: qlike(g["realised"], g[c]) for c in cols if c != "hist20"}
        rel[h] = {c: (float(v.mean() / base.mean() - 1), dm(v - base, h)[0])
                  for c, v in loss.items()}
        ratio = {c: float(g[c].mean() / g["realised"].mean()) for c in SCALED if c in cols}
        fs_raw = dm(loss["heston_free"] - loss["heston_stab"], h)
        fs_sc = dm(loss["heston_free_scaled"] - loss["heston_stab_scaled"], h)
        h_atm = dm(loss["heston_free_scaled"] - loss["atm_scaled"], h)
        h_garch = dm(loss["heston_free_scaled"] - loss["garch_scaled"], h)
        res["h"][int(h)] = {"days": len(g), "first": str(g["date"].min().date()),
                            "last": str(g["date"].max().date()), "rel": rel[h], "ratio": ratio,
                            "free_vs_stab_raw": fs_raw, "free_vs_stab_scaled": fs_sc,
                            "heston_vs_atm_scaled": h_atm, "heston_vs_garch_scaled": h_garch,
                            "mean": {c: float(v.mean()) for c, v in loss.items()}}
        out[f"{h} days: origins"] = (f"{len(g):,} ({g['date'].min():%Y-%m-%d} to "
                                     f"{g['date'].max():%Y-%m-%d})")
        out[f"  {h} days: average forecast / average realised"] = ", ".join(
            f"{FC_NAMES[c]} {v:.2f}" for c, v in ratio.items())
        out[f"  {h} days: QLIKE vs 20-day variance (t)"] = "; ".join(
            f"{FC_NAMES[c.replace('_scaled', '')]}{' scaled' if c.endswith('_scaled') else ''} "
            f"{v:+.1%} ({t:.1f})" for c, (v, t) in rel[h].items())
        out[f"  {h} days: free − stabilised t (raw / scaled); free scaled − implied scaled t; "
            "− GARCH scaled t"] = (f"{fs_raw[0]:.2f} / {fs_sc[0]:.2f}; {h_atm[0]:.2f}; "
                                   f"{h_garch[0]:.2f}")
    w = res["h"][21]
    t = w["free_vs_stab_scaled"][0]
    winner = ("free" if t < -1.96 else "stabilised" if t > 1.96 else "free")  # tie → topic 3 wings
    res["winner"] = winner
    res["winner_reason"] = ("a tie (|t| < 1.96), broken by the smaller miss on held-out end strikes"
                            if abs(t) < 1.96 else "lower 21-day scaled QLIKE")
    out["rule 1a winner (21-day scaled QLIKE; tie → hold-out wings)"] = (
        f"{winner}: {res['winner_reason']} (t {t:.2f})")
    forecast_chart(out_dir, rel)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "forecast.json").write_text(json.dumps(res, indent=1))
    return out


def features_table(end: str = PICK_END) -> pd.DataFrame:
    from hc.daily import fits
    from hc.data import market, svi_daily
    from hc.features import table

    m = market(end=end).set_index("date")
    return table(fits(end), svi_daily(end), m["nifty"].dropna(), m["vix"])


def features_chart(out_dir: Path, d: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.7))
    tl = d.set_index("date")
    for j, (c, lab) in enumerate((("y_vol", "realised (next 21 days)"),
                                  ("p_vol_c", "control model"), ("p_vol_h", "control + Heston"))):
        v = 100 * np.sqrt(np.exp(tl[c]))
        ax.plot(v.index, v, color=[plots.MUTED, plots.SERIES[0], plots.SERIES[1]][j],
                lw=1 if j == 0 else 2, label=lab)
    ax.set_ylabel("NIFTY volatility, next 21 days (% a year)")
    ax.set_title("Adding Heston’s numbers barely moves the forecast", loc="left")
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, -0.28))
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(bottom=0.22)
    plots.save(fig, out_dir, "features")


def _coefs(names: list[str], b: np.ndarray) -> dict:
    return dict(zip(["const", *names], b.tolist(), strict=True))


def report_features(out_dir: Path) -> dict:
    """Rule 2a on 2015-2019: Heston features (free fit) added to a control model (India VIX, 30-day
    at-the-money implied, skew, volatility risk premium) for NIFTY's next-21-day realised variance
    and drawdown, out of sample (expanding window, monthly refits, finished windows only)."""
    from hc.features import CONTROLS, HESTON, TARGETS, fit_ols, rolling_oos
    from hc.stats import dm

    d = features_table()
    res = {"rows": len(d), "first": str(d["date"].min().date()),
           "last": str(d["date"].max().date()), "targets": {}}
    out = {"rows (all features and targets)": f"{len(d):,} ({res['first']} to {res['last']})"}
    for y in TARGETS:
        key = y.split("_")[1]
        d[f"p_{key}_c"] = rolling_oos(d, y, CONTROLS)
        d[f"p_{key}_h"] = rolling_oos(d, y, CONTROLS + HESTON)
        g = d.dropna(subset=[f"p_{key}_c", f"p_{key}_h"])
        ec = (g[y] - g[f"p_{key}_c"]) ** 2
        eh = (g[y] - g[f"p_{key}_h"]) ** 2
        t, p = dm(eh - ec, 21)  # overlapping 21-day windows
        frozen = d[d["end"] <= pd.Timestamp(PICK_END)]
        bc, bh = fit_ols(frozen, y, CONTROLS), fit_ols(frozen, y, CONTROLS + HESTON)
        res["targets"][y] = {"days": len(g), "first": str(g["date"].min().date()),
                             "mse_control": float(ec.mean()), "mse_heston": float(eh.mean()),
                             "change": float(eh.mean() / ec.mean() - 1), "t": t, "p": p,
                             "pass": bool(t < 0 and p < 0.05),
                             "frozen": {"control": _coefs(CONTROLS, bc),
                                        "heston": _coefs(CONTROLS + HESTON, bh)}}
        name = "realised variance (log)" if key == "vol" else "drawdown"
        out[f"{name}: out-of-sample days"] = f"{len(g):,} (from {g['date'].min():%Y-%m-%d})"
        out[f"  {name}: squared error, control → control + Heston"] = (
            f"{ec.mean():.4g} → {eh.mean():.4g} ({eh.mean() / ec.mean() - 1:+.1%}); "
            f"t {t:.2f}, p {p:.3f}")
    res["pass"] = any(v["pass"] for v in res["targets"].values())
    extreme = d[(d["theta"] > 0.99) | (d["kappa"] < 0.1)]  # θ at its bound / κ near zero
    res["theta_or_kappa_at_edge"] = {"days": len(extreme),
                                     "v0_theta_min": float(d["v0_theta"].min())}
    out["days with θ at its bound of 1 or κ below 0.1 (v0 − θ unreliable); lowest v0 − θ"] = (
        f"{len(extreme)}; {d['v0_theta'].min():.2f}")
    corr = d[CONTROLS + HESTON].corr().loc[HESTON, CONTROLS]
    res["corr"] = corr.round(3).to_dict()
    out["largest correlation of each Heston feature with a control"] = "; ".join(
        f"{h} {corr.loc[h].abs().idxmax()} {corr.loc[h, corr.loc[h].abs().idxmax()]:+.2f}"
        for h in HESTON)
    out["rule 2a on 2015-2019 (either target, Heston better, p < 0.05)"] = (
        "pass" if res["pass"] else "fail")
    features_chart(out_dir, d.dropna(subset=["p_vol_c", "p_vol_h"]))
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "features.json").write_text(json.dumps(res, indent=1))
    return out


RUNS = Path("runs")
WINDOWS = {"2020-2022": ("2020-01-01", "2022-12-31"), "2023-2025": ("2023-01-01", "2025-11-26")}


def _window(df: pd.DataFrame, w: str) -> pd.DataFrame:
    a, b = WINDOWS[w]
    return df[(df["date"] >= a) & (df["date"] <= b)]


def report_check(out_dir: Path) -> dict:
    """The pre-registered once-only checks (runs/preregistration.md) on 2020-2022 and 2023 – Nov
    2025. Writes runs/check.json and refuses to run again."""
    from hc.data import LAST_DAY
    from hc.features import CONTROLS, HESTON, TARGETS, predict, rolling_oos
    from hc.forecast import past_scale, qlike
    from hc.stats import dm

    path = RUNS / "check.json"
    if path.exists():
        raise SystemExit(f"{path} exists: the checks run once only")
    frozen = json.loads((DATA / "features.json").read_text())
    res, out = {"windows": {}}, {}

    # 1. Rule 2a with the 2015-2019 coefficients frozen (rolling refits beside)
    d = features_table(LAST_DAY)
    d = d[d["end"] <= pd.Timestamp(LAST_DAY)].copy()
    for y in TARGETS:
        key = y.split("_")[1]
        for model, X in (("control", CONTROLS), ("heston", CONTROLS + HESTON)):
            b = frozen["targets"][y]["frozen"][model]
            d[f"f_{key}_{model}"] = predict(d, X, np.array([b["const"]] + [b[x] for x in X]))
            d[f"r_{key}_{model}"] = rolling_oos(d, y, X)

    # 2. Forecasts at 21 days: scaled by the 2015-2019 factor (frozen) and past-only (beside)
    fc = forecast_table(LAST_DAY)
    g21 = fc[fc["h"] == 21].copy()
    g21 = g21[g21["end"] <= pd.Timestamp(LAST_DAY)]
    pick = g21[g21["end"] <= pd.Timestamp(PICK_END)]
    for c in ("heston_free", "heston_stab", "atm", "garch"):
        pc = pick.dropna(subset=[c])
        k = pc["realised"].sum() / pc[c].sum()
        g21[c + "_frozen"] = g21[c] * k
        g21[c + "_rolling"] = g21[c] * past_scale(g21, c)

    # 3. Daily fits: hold-out misses
    from hc.daily import fits

    fa = common(fits(LAST_DAY))

    for w in WINDOWS:
        r = {}
        dw = _window(d, w)
        for y in TARGETS:
            key = y.split("_")[1]
            e = {m: (dw[y] - dw[f"f_{key}_{m}"]) ** 2 for m in ("control", "heston")}
            er = {m: (dw[y] - dw[f"r_{key}_{m}"]) ** 2 for m in ("control", "heston")}
            t, p = dm(e["heston"] - e["control"], 21)
            tr, pr = dm(er["heston"] - er["control"], 21)
            r[y] = {"days": len(dw), "change": float(e["heston"].mean() / e["control"].mean() - 1),
                    "t": t, "p": p, "better": bool(t < 0 and p < 0.05),
                    "rolling_change": float(er["heston"].mean() / er["control"].mean() - 1),
                    "rolling_t": tr, "rolling_p": pr}
            name = "realised variance" if key == "vol" else "drawdown"
            out[f"{w} {name}: + Heston, frozen (rolling)"] = (
                f"{r[y]['change']:+.1%}, t {t:.2f}, p {p:.3f} ({r[y]['rolling_change']:+.1%}, "
                f"t {tr:.2f}); {len(dw):,} days")
        gw = _window(g21, w).dropna(subset=["hist20"] + [c + "_frozen" for c in
                                                        ("heston_free", "heston_stab", "atm")])
        base = qlike(gw["realised"], gw["hist20"])
        loss = {c: qlike(gw["realised"], gw[c + "_frozen"]) for c in ("heston_free",
                                                                      "heston_stab", "atm")}
        r["forecast21"] = {"days": len(gw), **{c: float(v.mean() / base.mean() - 1)
                                               for c, v in loss.items()},
                           "free_vs_stab_t": dm(loss["heston_free"] - loss["heston_stab"], 21)[0],
                           "free_vs_atm_t": dm(loss["heston_free"] - loss["atm"], 21)[0]}
        f4 = r["forecast21"]
        out[f"{w} 21-day QLIKE vs 20-day (frozen scale): Heston free / stabilised / implied"] = (
            f"{f4['heston_free']:+.1%} / {f4['heston_stab']:+.1%} / {f4['atm']:+.1%}; free − "
            f"stabilised t {f4['free_vs_stab_t']:.2f}, free − implied t {f4['free_vs_atm_t']:.2f}")
        fw = _window(fa, w)
        r["holdout"] = {sc: {"free": float(fw[f"{sc}_heston"].mean()),
                             "stab": float(fw[f"s_{sc}_heston"].mean()),
                             "svi": float(fw[f"{sc}_svi"].mean())} for sc in ("between", "wings")}
        r["kappa_at_cap"] = float((fw["kappa"] > 19.9).mean())
        hb, hw = r["holdout"]["between"], r["holdout"]["wings"]
        out[f"{w} hold-out between / wings (vol pts): free, stabilised, SVI"] = (
            f"{100 * hb['free']:.2f}, {100 * hb['stab']:.2f}, {100 * hb['svi']:.2f} / "
            f"{100 * hw['free']:.2f}, {100 * hw['stab']:.2f}, {100 * hw['svi']:.2f}; κ at cap "
            f"{100 * r['kappa_at_cap']:.0f}% ({len(fw):,} days)")
        res["windows"][w] = r
    both = {y: all(res["windows"][w][y]["better"] for w in WINDOWS) for y in TARGETS}
    # the same target must pass in 2015-2019 and in both windows
    same = {y: frozen["targets"][y]["pass"] and both[y] for y in TARGETS}
    res["rule_2a"] = {"pick_2015_2019": frozen["pass"], "both_windows": both,
                      "pass": bool(any(same.values()))}
    out["rule 2a overall (2015-2019 and both windows)"] = (
        "pass" if res["rule_2a"]["pass"] else
        f"fail (2015-2019 {'pass' if frozen['pass'] else 'fail'}; better in both windows: "
        + ", ".join(f"{y} {'yes' if v else 'no'}" for y, v in both.items()) + ")")
    RUNS.mkdir(exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return out


def report_checkview(out_dir: Path) -> dict:
    """Chart of the once-only checks, read from runs/check.json (never reruns them)."""
    chk = json.loads((RUNS / "check.json").read_text())
    feat = json.loads((DATA / "features.json").read_text())
    periods = ["2015-2019", *chk["windows"]]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    out = {}
    for j, (y, lab) in enumerate((("y_vol", "volatility, next 21 days"),
                                  ("y_dd", "drawdown, next 21 days"))):
        vals = [feat["targets"][y]["change"]]
        vals += [chk["windows"][w][y]["change"] for w in periods[1:]]
        x = np.arange(len(periods)) + (j - 0.5) * 0.36
        ax.bar(x, [100 * v for v in vals], 0.33, color=plots.SERIES[j], label=lab)
        out[f"error change with Heston, {lab}: " + " / ".join(periods)] = " / ".join(
            f"{v:+.1%}" for v in vals)
    ax.axhline(0, color=plots.MUTED, lw=1)
    ax.set_xticks(np.arange(len(periods)), [p.replace("-", "–") for p in periods])
    ax.set_ylabel("Forecast error change when Heston is added (%)")
    ax.set_title("Above zero: Heston’s numbers make the forecast worse", loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    plots.save(fig, out_dir, "check")
    return out


def report_verdict(out_dir: Path) -> dict:
    """What to use: the saved results of findings 3-6 side by side (reads docs/data and
    runs/check.json; recomputes nothing)."""
    daily = json.loads((DATA / "daily.json").read_text())
    fc = json.loads((DATA / "forecast.json").read_text())
    chk = json.loads((RUNS / "check.json").read_text())
    feat = json.loads((DATA / "features.json").read_text())
    periods = ["2015-2019", *chk["windows"]]
    wings = {"2015-2019": daily["wings"]} | {w: chk["windows"][w]["holdout"]["wings"]
                                             for w in chk["windows"]}
    q21 = {"2015-2019": {"heston_free": fc["h"]["21"]["rel"]["heston_free_scaled"][0],
                         "atm": fc["h"]["21"]["rel"]["atm_scaled"][0]}}
    q21 |= {w: {"heston_free": chk["windows"][w]["forecast21"]["heston_free"],
                "atm": chk["windows"][w]["forecast21"]["atm"]} for w in chk["windows"]}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    x = np.arange(len(periods))
    for j, (k, lab) in enumerate((("svi", "SVI per expiry"), ("free", "Heston free"),
                                  ("stab", "Heston stabilised"))):
        a.bar(x + (j - 1) * 0.26, [100 * wings[p][k] for p in periods], 0.24,
              color=[plots.SERIES[2], plots.SERIES[0], plots.SERIES[1]][j], label=lab)
    a.set_ylabel("Miss on held-out end strikes (vol points)")
    a.set_title("For the smile: SVI every period", loc="left")
    for j, (k, lab) in enumerate((("heston_free", "Heston free, scaled"),
                                  ("atm", "at-the-money implied, scaled"))):
        b.bar(x + (j - 0.5) * 0.36, [100 * q21[p][k] for p in periods], 0.33,
              color=[plots.SERIES[0], plots.SERIES[2]][j], label=lab)
    b.axhline(0, color=plots.MUTED, lw=1)
    b.set_ylabel("21-day forecast loss vs 20-day variance (%)")
    b.set_title("For a forecast: implied does as well", loc="left")
    for ax in (a, b):
        ax.set_xticks(x, [p.replace("-", "–") for p in periods])
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.3), ncol=2)
        ax.grid(axis="x", visible=False)
    fig.subplots_adjust(bottom=0.27, wspace=0.28)
    plots.save(fig, out_dir, "verdict")
    out = {f"hold-out wings miss {p}: SVI / free / stabilised (vol pts)":
           " / ".join(f"{100 * wings[p][k]:.2f}" for k in ("svi", "free", "stab")) for p in periods}
    out |= {f"21-day loss vs 20-day {p}: Heston free / implied (scaled)":
            f"{q21[p]['heston_free']:+.1%} / {q21[p]['atm']:+.1%}" for p in periods}
    out["Heston features added to VIX, implied, skew, VRP (vol / drawdown error)"] = "; ".join(
        [f"2015-2019 {feat['targets']['y_vol']['change']:+.1%} / "
         f"{feat['targets']['y_dd']['change']:+.1%}"]
        + [f"{w} {chk['windows'][w]['y_vol']['change']:+.1%} / "
           f"{chk['windows'][w]['y_dd']['change']:+.1%}" for w in chk["windows"]])
    return out


REPORTS = {"verdict": report_verdict, "pricer": report_pricer, "synthetic": report_synthetic,
           "daily": report_daily, "forecast": report_forecast, "features": report_features,
           "check": report_check, "checkview": report_checkview}
