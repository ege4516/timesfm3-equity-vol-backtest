"""Per-step return quantiles -> cumulative return quantiles -> price bands.

Quantiles are not additive: summing the per-day p10s assumes every day lands at its own
10th percentile at the same time (perfect comonotonicity), which makes the multi-day band
far too wide. The default here is Monte Carlo under independence across steps:

  * inside [0.1, 0.9] each step's quantile function is linearly interpolated;
  * below 0.1 / above 0.9 a normal tail is attached whose scale matches the
    (p50 - p10) / (p90 - p50) spread, which also keeps skew;
  * the same uniforms are reused for every window (common random numbers).

`gaussian` is the closed form under normality (mu = sum of medians, sigma = sqrt(sum of
step variances)); `naive` is the quantile-wise sum, kept only for comparison.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .config import MEDIAN_INDEX, QUANTILE_LEVELS

METHODS = ("mc", "gaussian", "naive")
_Z = norm.ppf(QUANTILE_LEVELS)
_Z_LO = norm.ppf(QUANTILE_LEVELS[0])  # -1.2816
_Z_HI = norm.ppf(QUANTILE_LEVELS[-1])  # +1.2816


def sample_steps(q_steps: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Draw per-step samples from interpolated quantile functions.

    q_steps: (W, H, 9) sorted quantiles. u: (n, H) uniforms. Returns (W, n, H).
    """
    lv = QUANTILE_LEVELS
    width = lv[1] - lv[0]
    p = (u - lv[0]) / width
    k = np.clip(np.floor(p).astype(np.int64), 0, len(lv) - 2)
    frac = np.clip(p - k, 0.0, 1.0)
    h_idx = np.arange(q_steps.shape[1])[None, :]
    lo = q_steps[:, h_idx, k]  # (W, n, H)
    hi = q_steps[:, h_idx, k + 1]
    values = lo + frac[None] * (hi - lo)

    z_u = norm.ppf(u)
    sig_lo = (q_steps[..., MEDIAN_INDEX] - q_steps[..., 0]) / (0.0 - _Z_LO)  # (W, H)
    sig_hi = (q_steps[..., -1] - q_steps[..., MEDIAN_INDEX]) / _Z_HI
    below = (u < lv[0])[None]
    above = (u > lv[-1])[None]
    lower_tail = q_steps[:, None, :, 0] + sig_lo[:, None, :] * (z_u - _Z_LO)[None]
    upper_tail = q_steps[:, None, :, -1] + sig_hi[:, None, :] * (z_u - _Z_HI)[None]
    values = np.where(below, lower_tail, values)
    values = np.where(above, upper_tail, values)
    return values


def aggregate(
    q_steps: np.ndarray,
    method: str = "mc",
    n: int = 20000,
    seed: int = 42,
    chunk: int = 32,
) -> np.ndarray:
    """Cumulative-return quantiles for every step 1..H. q_steps: (W, H, 9) -> (W, H, 9)."""
    q_steps = np.asarray(q_steps, dtype=np.float64)
    if q_steps.ndim != 3 or q_steps.shape[-1] != len(QUANTILE_LEVELS):
        raise ValueError(f"expected (W, H, 9) quantiles, got {q_steps.shape}")
    if method == "naive":
        return np.cumsum(q_steps, axis=1)
    if method == "gaussian":
        mu = np.cumsum(q_steps[..., MEDIAN_INDEX], axis=1)
        sigma_step = (q_steps[..., -1] - q_steps[..., 0]) / (_Z_HI - _Z_LO)
        sigma = np.sqrt(np.cumsum(sigma_step**2, axis=1))
        return mu[..., None] + sigma[..., None] * _Z[None, None, :]
    if method != "mc":
        raise ValueError(f"unknown aggregation method '{method}' (choose from {METHODS})")

    rng = np.random.default_rng(seed)
    u = np.clip(rng.random((n, q_steps.shape[1])), 1e-9, 1 - 1e-9)
    out = np.empty_like(q_steps)
    for start in range(0, q_steps.shape[0], chunk):
        block = q_steps[start : start + chunk]
        paths = np.cumsum(sample_steps(block, u), axis=2)  # (w, n, H)
        out[start : start + chunk] = np.moveaxis(np.quantile(paths, QUANTILE_LEVELS, axis=1), 0, -1)
    return out


def price_band(p0: np.ndarray, cum_q: np.ndarray) -> np.ndarray:
    """Convert cumulative log-return quantiles (W, H, 9) to price quantiles."""
    return np.asarray(p0, dtype=np.float64)[:, None, None] * np.exp(cum_q)
