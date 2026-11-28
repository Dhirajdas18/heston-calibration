import numpy as np
import pandas as pd
import pytest

from hc.features import drawdown_ahead, rolling_oos


def test_drawdown_from_running_peak():
    idx = pd.bdate_range("2017-01-02", periods=6)
    close = pd.Series([100, 110, 99, 120, 108, 130.0], idx)
    dd = drawdown_ahead(close, 4)
    assert dd.iloc[0] == pytest.approx(0.10)  # peak 110 → 99 inside 1..4; 120 → 108 also 10%
    assert np.isnan(dd.iloc[2])  # window runs past the data


def test_rolling_oos_trains_only_on_finished_windows():
    dates = pd.bdate_range("2016-01-04", periods=500)
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    df = pd.DataFrame({"date": dates, "end": dates + pd.Timedelta(days=30), "x": x, "y": 2 * x})
    df.loc[df["date"] >= "2017-06-01", "y"] = -50 * df["x"]  # later relation must not leak back
    p = rolling_oos(df, "y", ["x"], min_train=100)
    early = (df["date"] < "2017-05-01") & p.notna()
    assert early.any()
    assert np.allclose(p[early], 2 * df.loc[early, "x"], atol=1e-8)


def test_skew_positive_when_puts_dearer():
    from hc.features import _svi_measures

    row = {"date": pd.Timestamp("2017-01-02"), "T": 30 / 365, "days": 30, "monthly": True,
           "converged": True, "a": 0.001, "b": 0.02, "rho": -0.7, "m": 0.0, "sigma": 0.1}
    out = _svi_measures(pd.DataFrame([row]))
    assert out["skew"].iloc[0] > 0 and out["atm30"].iloc[0] > 0
