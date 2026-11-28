import numpy as np
import pandas as pd
import pytest

from hc.forecast import past_scale, qlike, realised


def test_realised_sums_next_h_squared_returns():
    idx = pd.bdate_range("2017-01-02", periods=10)
    close = pd.Series(100 * np.exp(np.cumsum([0, 0.01, -0.02, 0.03, 0, 0, 0, 0, 0, 0])), idx)
    r = realised(close, horizons=(2,))
    first = r[r["date"] == idx[0]].iloc[0]
    assert first["realised"] == pytest.approx(0.01**2 + 0.02**2)
    assert first["D"] == (idx[2] - idx[0]).days
    assert r["date"].max() == idx[-3]  # no window past the data


def test_past_scale_uses_only_finished_windows():
    dates = pd.bdate_range("2016-01-04", periods=400)
    df = pd.DataFrame({"date": dates, "end": dates + pd.Timedelta(days=7), "realised": 1.0,
                       "f": 2.0})
    df.loc[300:, "realised"] = 100.0  # later windows must not reach earlier origins
    k = past_scale(df, "f", min_past=250)
    assert np.isnan(k.iloc[100])
    assert k.iloc[290] == pytest.approx(0.5)


def test_qlike_zero_at_truth():
    assert qlike([0.01], [0.01])[0] == pytest.approx(0)
    assert qlike([0.01], [0.02])[0] > 0


def test_atm_total_flat_below_nearest_expiry():
    from hc.forecast import atm_total

    day = pd.DataFrame({"T": [20 / 365, 50 / 365], "w_atm": [0.04 * 20 / 365, 0.05 * 50 / 365]})
    assert atm_total(day, 7) == pytest.approx(0.04 * 7 / 365)
    assert np.isnan(atm_total(day, 90))
