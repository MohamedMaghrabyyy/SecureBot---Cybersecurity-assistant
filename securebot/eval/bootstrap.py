"""Bootstrap confidence intervals (design.md §9.3 statistics): 1,000 resamples, seed 0.

`bootstrap_ci` gives the mean of one run with its 95% interval; `paired_bootstrap` gives the
difference between two runs on the same questions, resampling questions (not runs), so the
interval reflects how much the comparison depends on which questions are in the set.
"""

import numpy as np


def bootstrap_ci(values: list[float], n_resamples: int = 1000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high)."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_resamples, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return (float(x.mean()), float(lo), float(hi))


def paired_bootstrap(a: list[float], b: list[float], n_resamples: int = 1000, seed: int = 0,
                     level: float = 0.95) -> tuple[float, float, float]:
    """(mean of b - a, low, high) over the same questions in the same order."""
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs the same questions in both runs")
    return bootstrap_ci([y - x for x, y in zip(a, b)], n_resamples, seed, level)
