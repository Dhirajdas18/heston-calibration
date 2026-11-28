"""Small tests shared by the reports."""

import numpy as np
from scipy.stats import norm


def dm(d, lags: int = 5) -> tuple[float, float]:
    """Diebold–Mariano: t statistic and two-sided p for mean(d) = 0, Newey–West variance with
    `lags`. d = loss of A − loss of B, so a negative t means A's losses are smaller."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    e = d - d.mean()
    var = e @ e / n
    for lag in range(1, lags + 1):
        var += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    t = d.mean() / np.sqrt(var / n)
    return float(t), float(2 * norm.sf(abs(t)))
