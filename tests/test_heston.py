import numpy as np
import pytest

from hc import surface as s
from hc.heston import implied, mc_price, price

P = {"v0": 0.04, "kappa": 2.0, "theta": 0.04, "xi": 0.6, "rho": -0.7}


def test_constant_vol_limit_is_black76():
    # with ρ ≠ 0 the smile moves at first order in ξ; at ρ = 0 only at second order
    p = dict(P, xi=1e-4, rho=0.0)
    K = np.array([80.0, 100.0, 125.0])
    got = price(100.0, K, 0.5, p, "call")
    want = s.black76(100.0, K, 0.5, 0.2, "call")
    assert np.allclose(got, want, rtol=1e-6)


def test_put_call_parity():
    K = np.array([70.0, 100.0, 140.0])
    c, p = price(100.0, K, 0.75, P, "call"), price(100.0, K, 0.75, P, "put")
    assert np.allclose(c - p, np.exp(-s.R * 0.75) * (100.0 - K), atol=1e-8 * 100)


def test_monte_carlo_agrees():
    K = np.array([85.0, 100.0, 115.0])
    mc, se = mc_price(100.0, K, 0.5, P, n_paths=200_000, n_steps=200, seed=1)
    assert np.all(np.abs(price(100.0, K, 0.5, P, "call") - mc) < 3 * se + 0.02)


def test_far_strikes_and_short_expiry_finite():
    K = 100.0 * np.exp(np.array([-0.4, 0.4]))
    for T in (2 / 365, 0.5):
        v = price(100.0, K, T, P, "call")
        assert np.all(np.isfinite(v)) and np.all(v >= 0)


def test_negative_rho_lifts_the_put_side():
    K = np.array([90.0, 110.0])
    iv = implied(100.0, K, 0.25, P, "call")
    assert iv[0] > iv[1]
    flat = implied(100.0, K, 0.25, dict(P, rho=0.0), "call")
    assert abs(flat[0] - flat[1]) < iv[0] - iv[1]


def test_expected_variance_limits():
    from hc.heston import expected_var

    assert expected_var(P | {"v0": 0.09}, 1e-9) == pytest.approx(0.09, rel=1e-6)
    assert expected_var(P | {"v0": 0.09}, 1e4) == pytest.approx(P["theta"], rel=1e-3)
