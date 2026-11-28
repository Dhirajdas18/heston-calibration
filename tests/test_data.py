import numpy as np
import pandas as pd
import pytest

from hc import surface as s
from hc.data import LAST_DAY, options


def test_options_never_past_last_day(tmp_path):
    days = pd.bdate_range("2025-11-20", "2025-12-05")
    pd.DataFrame({"date": days, "strike": 100.0}).to_parquet(tmp_path / "nifty_options.parquet")
    o = options(end="2026-06-30", start="2025-01-01", options_dir=tmp_path)
    assert o["date"].max() <= pd.Timestamp(LAST_DAY) and len(o) == 5


def test_black76_implied_round_trip():
    for K in (90.0, 100.0, 115.0):
        for kind in ("call", "put"):
            p = s.black76(100.0, K, 0.25, 0.22, kind)
            assert s.implied_vol(p, 100.0, K, 0.25, kind) == pytest.approx(0.22, abs=1e-8)
    assert np.isfinite(s.black76(100.0, 100.0, 0.5, 0.2))
