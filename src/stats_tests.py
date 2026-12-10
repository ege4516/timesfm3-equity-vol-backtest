"""Significance tests: binomial, Diebold-Mariano (HLN), Kupiec, Christoffersen, bootstrap."""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import xlogy

from .metrics import sharpe


def binomial_greater(hits: int, n: int, p0: float) -> dict:
    """One-sided test that the hit rate exceeds p0."""
    if n == 0:
        return {"p_value": float("nan"), "hits": 0, "n": 0, "p0": p0}
    res = stats.binomtest(int(hits), int(n), float(p0), alternative="greater")
    return {"p_value": float(res.pvalue), "hits": int(hits), "n": int(n), "p0": float(p0)}


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1) -> dict:
    """DM test of equal predictive loss with the Harvey-Leybourne-Newbold correction.

    d = loss_a - loss_b; a negative statistic means model a has the lower loss. `h` is the
    overlap of the forecast errors (1 for non-overlapping windows, as with step >= horizon).
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return {"stat": float("nan"), "p_value": float("nan"), "mean_diff": float("nan"), "n": n}
    mean = d.mean()
    centered = d - mean
    lrv = centered @ centered / n
    for k in range(1, h):
        lrv += 2.0 * (centered[k:] @ centered[:-k]) / n
    if lrv <= 0:
        lrv = centered @ centered / n
    if lrv <= 0:  # identical losses: no evidence either way
        return {"stat": 0.0, "p_value": 1.0, "mean_diff": float(mean), "n": n}
    dm = mean / np.sqrt(lrv / n)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2.0 * stats.t.sf(abs(hln), df=n - 1)
    return {"stat": float(hln), "p_value": float(p), "mean_diff": float(mean), "n": n}


def kupiec_pof(exceed: np.ndarray, p: float) -> dict:
    """Proportion-of-failures LR test: is the exceedance rate equal to p?"""
    exceed = np.asarray(exceed, dtype=bool)
    n, x = len(exceed), int(exceed.sum())
    pi = x / n if n else float("nan")
    log_l0 = xlogy(x, p) + xlogy(n - x, 1 - p)
    log_l1 = xlogy(x, pi) + xlogy(n - x, 1 - pi)
    lr = max(-2.0 * (log_l0 - log_l1), 0.0)
    return {"stat": float(lr), "p_value": float(stats.chi2.sf(lr, 1)), "rate": float(pi), "n": n, "x": x}


def christoffersen(exceed: np.ndarray, p: float) -> dict:
    """Independence (do exceedances cluster?) and conditional-coverage LR tests."""
    e = np.asarray(exceed, dtype=int)
    prev, cur = e[:-1], e[1:]
    n00 = int(((prev == 0) & (cur == 0)).sum())
    n01 = int(((prev == 0) & (cur == 1)).sum())
    n10 = int(((prev == 1) & (cur == 0)).sum())
    n11 = int(((prev == 1) & (cur == 1)).sum())
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    log_l0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    log_l1 = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr_ind = max(-2.0 * (log_l0 - log_l1), 0.0)
    lr_cc = kupiec_pof(exceed, p)["stat"] + lr_ind
    return {
        "ind": {"stat": float(lr_ind), "p_value": float(stats.chi2.sf(lr_ind, 1))},
        "cc": {"stat": float(lr_cc), "p_value": float(stats.chi2.sf(lr_cc, 2))},
        "transitions": {"n00": n00, "n01": n01, "n10": n10, "n11": n11},
    }


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap: geometric blocks with random starts, wrapped."""
    p = 1.0 / mean_block
    m = int(np.ceil(3 * n * p)) + 10
    lengths = rng.geometric(p, size=m)
    while lengths.sum() < n:
        lengths = np.concatenate([lengths, rng.geometric(p, size=m)])
    starts = rng.integers(0, n, size=len(lengths))
    offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return ((np.repeat(starts, lengths) + offsets) % n)[:n]


def sharpe_bootstrap(ret_a: np.ndarray, ret_b: np.ndarray, reps: int = 2000, mean_block: float = 10.0,
                     seed: int = 42) -> dict:
    """Paired bootstrap CI for Sharpe(a) - Sharpe(b) and for each Sharpe on its own."""
    a = np.asarray(ret_a, dtype=float)
    b = np.asarray(ret_b, dtype=float)
    rng = np.random.default_rng(seed)
    sa, sb = np.empty(reps), np.empty(reps)
    for i in range(reps):
        idx = stationary_bootstrap_indices(len(a), mean_block, rng)
        sa[i], sb[i] = sharpe(a[idx]), sharpe(b[idx])
    diff = sa - sb
    return {
        "diff": float(sharpe(a) - sharpe(b)),
        "ci_low": float(np.nanpercentile(diff, 2.5)),
        "ci_high": float(np.nanpercentile(diff, 97.5)),
        "p_value_le_0": float(np.mean(diff <= 0)),
        "sharpe_a_ci": [float(np.nanpercentile(sa, 2.5)), float(np.nanpercentile(sa, 97.5))],
        "sharpe_b_ci": [float(np.nanpercentile(sb, 2.5)), float(np.nanpercentile(sb, 97.5))],
        "reps": reps,
        "mean_block": mean_block,
    }


def newey_west_lags(n: int) -> int:
    """Rule-of-thumb bandwidth floor(4 (n/100)^(2/9)), at least 1."""
    return max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))


def hac_mean_test(d: np.ndarray, lags: int | None = None) -> dict:
    """t-test of mean(d) = 0 with a Newey-West (Bartlett) long-run variance.

    p_less is the one-sided p-value for H1: mean(d) < 0.
    """
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return {"mean": float("nan"), "stat": float("nan"), "p_less": float("nan"), "p_two_sided": float("nan"),
                "n": n, "lags": 0}
    lags = newey_west_lags(n) if lags is None else lags
    mean = d.mean()
    c = d - mean
    lrv = c @ c / n
    for lag in range(1, lags + 1):
        lrv += 2.0 * (1.0 - lag / (lags + 1.0)) * (c[lag:] @ c[:-lag]) / n
    if lrv <= 0:
        return {"mean": float(mean), "stat": 0.0, "p_less": 0.5, "p_two_sided": 1.0, "n": n, "lags": lags}
    stat = mean / np.sqrt(lrv / n)
    return {
        "mean": float(mean),
        "stat": float(stat),
        "p_less": float(stats.t.cdf(stat, df=n - 1)),
        "p_two_sided": float(2.0 * stats.t.sf(abs(stat), df=n - 1)),
        "n": n,
        "lags": lags,
    }


def panel_dm(loss_a, loss_b, lags: int | None = None) -> dict:
    """Pooled Diebold-Mariano across tickers.

    loss_a, loss_b: DataFrames indexed by origin date, one column per ticker (NaN = no window).
    At each date only tickers present in both are used. The cross-sectional mean of the loss
    differential per date absorbs cross-ticker correlation; the resulting time series gets a
    Newey-West test. The loss ratio is computed on the same date-averaged series.
    """
    a, b = loss_a.align(loss_b, join="outer")
    mask = a.notna() & b.notna()
    a, b = a.where(mask), b.where(mask)
    per_date = mask.sum(axis=1)
    keep = per_date > 0
    mean_a = a.mean(axis=1)[keep]
    mean_b = b.mean(axis=1)[keep]
    res = hac_mean_test((mean_a - mean_b).to_numpy(), lags)
    res.update({
        "ratio": float(mean_a.mean() / mean_b.mean()) if mean_b.mean() != 0 else float("nan"),
        "mean_loss_a": float(mean_a.mean()),
        "mean_loss_b": float(mean_b.mean()),
        "dates": int(keep.sum()),
        "tickers_per_date": {"min": int(per_date[keep].min()), "median": float(per_date[keep].median()),
                             "max": int(per_date[keep].max())} if keep.any() else {},
        "diff_series": (mean_a - mean_b),
    })
    return res


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (NaNs are left out)."""
    items = sorted(((k, v) for k, v in p_values.items() if np.isfinite(v)), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (k, v) in enumerate(items):
        running = max(running, min(1.0, (m - i) * v))
        adjusted[k] = running
    return adjusted
