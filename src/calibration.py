"""Adaptive conformal inference (Gibbs & Candes 2021) for the p10/p90 bands, without leakage.

Each side of the band and each horizon step is calibrated separately:
    lower score s_lo = q10 - y   (> 0 means the outcome fell below the band)
    upper score s_hi = y - q90   (> 0 means the outcome rose above the band)
At window k the offset delta is the (1 - alpha_k) quantile of the scores of the last
`window` windows whose outcomes were already known at origin k (target_end <= origin_k),
and alpha follows the ACI recursion alpha <- alpha + gamma * (alpha_target - miss).
The first `warmup` windows keep the raw band (delta = 0) and are excluded from the
raw-vs-conformal comparison.
"""

from __future__ import annotations

import numpy as np


def aci_offsets(
    scores: np.ndarray,
    origins: np.ndarray,
    known_at: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.005,
    window: int = 100,
    warmup: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-sided ACI. Returns (delta, active, alpha_path), each of length W.

    scores[j] is only read once window j's outcome is known (known_at[j] <= origins[k]).
    """
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    delta = np.zeros(n)
    active = np.zeros(n, dtype=bool)
    alpha_path = np.full(n, alpha)
    miss = np.zeros(n, dtype=bool)
    a = alpha
    known = 0  # windows 0..known-1 have outcomes folded into `a`
    for k in range(n):
        while known < k and known_at[known] <= origins[k]:
            if active[known]:
                a += gamma * (alpha - float(miss[known]))
            known += 1
        if known >= warmup:
            past = scores[max(0, known - window):known]
            delta[k] = np.quantile(past, float(np.clip(1.0 - a, 0.0, 1.0)))
            active[k] = True
        alpha_path[k] = a
        miss[k] = scores[k] > delta[k]  # used only after window k's outcome becomes known
    return delta, active, alpha_path


def conformalize(
    y: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    origins: np.ndarray,
    known_at: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.005,
    window: int = 100,
    warmup: int = 20,
) -> dict:
    """Calibrate (W, H) bands step by step. Returns adjusted bounds and the active mask."""
    y, q_lo, q_hi = (np.atleast_2d(np.asarray(a, dtype=float).T).T for a in (y, q_lo, q_hi))
    lo_adj, hi_adj = np.empty_like(q_lo), np.empty_like(q_hi)
    active = None
    alpha_lo = np.empty_like(q_lo)
    alpha_hi = np.empty_like(q_hi)
    for h in range(q_lo.shape[1]):
        d_lo, act, a_lo = aci_offsets(q_lo[:, h] - y[:, h], origins, known_at, alpha, gamma, window, warmup)
        d_hi, _, a_hi = aci_offsets(y[:, h] - q_hi[:, h], origins, known_at, alpha, gamma, window, warmup)
        lo_adj[:, h] = q_lo[:, h] - d_lo
        hi_adj[:, h] = q_hi[:, h] + d_hi
        alpha_lo[:, h], alpha_hi[:, h] = a_lo, a_hi
        active = act
    return {"lo": lo_adj, "hi": hi_adj, "active": active, "alpha_lo": alpha_lo, "alpha_hi": alpha_hi}
