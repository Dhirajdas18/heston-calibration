import numpy as np
import pandas as pd
import pytest

from hc.calibrate import synthetic_day
from hc.daily import free_day, held_mask, month_kt, select
from hc.stats import dm

TRUE = {"v0": 0.025, "kappa": 2.0, "theta": 0.04, "xi": 0.6, "rho": -0.7}


def _day(seed=0, noise=0.002):
    q = synthetic_day(TRUE, np.random.default_rng(seed), noise, strikes=12)
    q["expiry"] = pd.Timestamp("2017-01-02") + pd.to_timedelta(np.round(q["T"] * 365), "D")
    q["k"] = np.log(q["K"] / q["F"])
    return q


def test_select_keeps_four_nearest_usable_expiries():
    q = _day()
    extra = q[q["T"] == q["T"].max()].assign(T=300 / 365)  # too long
    thin = q[q["T"] == q["T"].min()].head(5).assign(T=14 / 365)  # too few quotes
    out = select(pd.concat([q, extra, thin], ignore_index=True))
    assert sorted(out["T"].unique() * 365) == pytest.approx([7, 30, 60, 91])


def test_held_masks_follow_iv_rules():
    q = _day()
    e = q[q["T"] == q["T"].min()].sort_values("k")
    b = held_mask(e, "between").to_numpy()
    w = held_mask(e, "wings").to_numpy()
    idx = np.arange(len(e))
    assert (b == ((idx > 0) & (idx < len(e) - 1) & (idx % 3 == 1))).all()
    assert (w == ((idx < 2) | (idx >= len(e) - 2))).all()


def test_month_kt_uses_only_past_months():
    days = pd.bdate_range("2017-01-02", "2017-03-31")
    fits = pd.DataFrame({"date": days, "kappa": 2.0, "theta": 0.04})
    fits.loc[fits["date"] >= "2017-02-01", "kappa"] = 50.0  # must not reach February
    kt = month_kt(fits)
    feb = kt[(kt["date"] >= "2017-02-01") & (kt["date"] < "2017-03-01")]
    assert (feb["kappa"] == 2.0).all() and kt["date"].min() >= pd.Timestamp("2017-02-01")


def test_free_day_errors_small_on_model_data():
    r = free_day((pd.Timestamp("2017-01-02"), _day(noise=0.0)))
    assert r["rmse"] < 1e-3 and r["between_heston"] < 0.002 and r["between_svi"] < 0.01


def test_dm_sign():
    rng = np.random.default_rng(0)
    t, p = dm(rng.normal(-0.5, 1, 500))
    assert t < -3 and p < 0.01


def test_select_drops_far_wings():
    q = _day()
    far = q[q["T"] == q["T"].min()].head(1).assign(K=50.0, k=np.log(0.5), iv=0.9)
    out = select(pd.concat([q, far], ignore_index=True))
    assert out["k"].min() > np.log(0.5)


def test_scores_use_the_same_quotes_for_heston_and_svi():
    from hc.daily import _score

    q = _day(noise=0.001)
    short = q["T"] == q["T"].min()
    q = pd.concat([q[~short], q[short].iloc[2:10]], ignore_index=True)  # one expiry with 8 quotes
    out = _score(select(q), None)
    assert out["wings_n"] == 3 * 4  # the 8-quote expiry leaves 4 to train SVI: scored for neither
    assert out["between_n"] > 0 and out["wings_dropped"] == 0
