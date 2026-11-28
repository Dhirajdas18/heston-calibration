"""The Heston model: variance v follows dv = κ(θ − v)dt + ξ√v dW₂, the forward dF/F = √v dW₁,
with corr(dW₁, dW₂) = ρ. European prices from the characteristic function of ln(F_T/F) in the
"little trap" form (Albrecher, Mayer, Schoutens and Tistaert, 2007), through Lewis's single
integral by Gauss–Legendre, discounted like Black-76; and a Monte Carlo check (full-truncation
Euler)."""

import numpy as np

from hc import surface as s

NODES = 512
_x, _w = np.polynomial.legendre.leggauss(NODES)


def cf(u, T, v0, kappa, theta, xi, rho):
    """E[exp(i·u·ln(F_T/F))] for complex u, written to stay accurate as ξ → 0: a − d is computed as
    −ξ²(iu + u²)/(a + d) instead of by subtraction, and the log term with log1p."""
    a = kappa - rho * xi * 1j * u
    q = 1j * u + u**2
    d = np.sqrt(a**2 + xi**2 * q)
    amd = -(xi**2) * q / (a + d)  # a − d without cancellation
    g = amd / (a + d)
    e = np.exp(-d * T)
    ln_ratio = np.log1p(-g * e) - np.log1p(-g)
    C = kappa * theta * (-q / (a + d) * T) - 2 * kappa * theta / xi**2 * ln_ratio
    D = -q / (a + d) * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


def _upper(T, p) -> float:
    """Integration bound: past it the integrand has decayed like exp(−30) for the lower variance."""
    v = max(min(p["v0"], p["theta"]), 1e-4)
    return float(np.clip(np.sqrt(60 / (v * T)), 50, 3000))


def price(F, K, T, p: dict, kind: str = "call", r: float = s.R):
    """Heston price of European options on a forward F, strikes K (array), expiry T in years, by
    Lewis's single integral: call = e^{−rT}[F − √(FK)/π ∫₀^∞ Re(e^{−iuk} φ(u − i/2)) / (u² + ¼) du],
    k = ln(K/F)."""
    K = np.atleast_1d(np.asarray(K, float))
    U = _upper(T, p)
    u = U * (_x + 1) / 2  # Gauss–Legendre nodes on (0, U)
    w = U / 2 * _w
    phi = cf(u - 0.5j, T, p["v0"], p["kappa"], p["theta"], p["xi"], p["rho"])
    k = np.log(K / F)[:, None]
    integral = (np.real(np.exp(-1j * u * k) * phi) / (u**2 + 0.25)) @ w
    call = np.exp(-r * T) * (F - np.sqrt(F * K) / np.pi * integral)
    if kind != "call":
        call = call - np.exp(-r * T) * (F - K)  # put by parity
    return np.maximum(call, 0.0)  # rounding can leave a far-wing price a hair below zero


def implied(F, K, T, p: dict, kind: str = "call", r: float = s.R) -> np.ndarray:
    """Black-76 implied volatility of the Heston prices."""
    K = np.atleast_1d(np.asarray(K, float))
    v = price(F, K, T, p, kind, r)
    return np.array([s.implied_vol(x, F, k, T, kind, r) for x, k in zip(v, K, strict=True)])


def mc_price(F, K, T, p: dict, n_paths: int = 100_000, n_steps: int = 200, seed: int = 0,
             r: float = s.R, kind: str = "call") -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo prices and their standard errors (full-truncation Euler)."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    x = np.zeros(n_paths)
    v = np.full(n_paths, p["v0"])
    for _ in range(n_steps):
        z2 = rng.standard_normal(n_paths)
        z1 = p["rho"] * z2 + np.sqrt(1 - p["rho"] ** 2) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0)
        x += -0.5 * vp * dt + np.sqrt(vp * dt) * z1
        v += p["kappa"] * (p["theta"] - vp) * dt + p["xi"] * np.sqrt(vp * dt) * z2
    gain = F * np.exp(x)[:, None] - np.atleast_1d(K)[None, :]
    payoff = np.maximum(gain if kind == "call" else -gain, 0) * np.exp(-r * T)
    return payoff.mean(axis=0), payoff.std(axis=0, ddof=1) / np.sqrt(n_paths)


def expected_var(p: dict, h: float) -> float:
    """Average expected variance over the next h years: θ + (v0 − θ)(1 − e^{−κh})/(κh)."""
    kh = p["kappa"] * h
    return p["theta"] + (p["v0"] - p["theta"]) * (-np.expm1(-kh) / kh)
