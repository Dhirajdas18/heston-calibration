import numpy as np
import pandas as pd

from hc.calibrate import NAMES, calibrate, synthetic_day

TRUE = {"v0": 0.025, "kappa": 3.0, "theta": 0.04, "xi": 0.6, "rho": -0.6}


def test_noise_free_recovery():
    q = synthetic_day(TRUE, np.random.default_rng(0), noise=0.0)
    f = calibrate(q)
    assert f["ok"] and f["rmse"] < 1e-4
    for n in ("v0", "theta", "xi", "rho"):
        assert abs(f[n] - TRUE[n]) < 0.02 * max(1, abs(TRUE[n]) * 10), n


def test_fixed_values_stay():
    q = synthetic_day(TRUE, np.random.default_rng(1), noise=0.002)
    f = calibrate(q, fixed={"kappa": 1.0, "theta": 0.05})
    assert f["kappa"] == 1.0 and f["theta"] == 0.05 and np.isfinite(f["rmse"])


def test_short_expiry_far_strikes_finite():
    q = pd.DataFrame({"T": 3 / 365, "F": 100.0, "K": [80.0, 100.0, 120.0], "iv": [0.4, 0.15, 0.2]})
    f = calibrate(q)
    assert all(np.isfinite(f[n]) for n in NAMES) and np.isfinite(f["rmse"])
