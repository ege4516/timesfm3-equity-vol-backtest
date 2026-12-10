"""M0 probe: load TimesFM 3.0 and run predict_batch with the exact shapes the backtest uses.

Checks output shapes, NaN/inf, the RV clamp, peak VRAM and time per window before any
project module depends on these assumptions.

Usage: uv run python scripts/probe_timesfm.py [--device cuda|cpu] [--batch-size 32]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

N_WINDOWS, CONTEXT, HORIZON = 32, 256, 5
EXPLICIT_KWARGS = dict(
    return_quantiles=True,
    use_symmetric_averaging=False,
    make_positive=True,
    sort_quantiles=True,
    use_znorm=False,
    padding_mode="none",
)


def synthetic_inputs(rng: np.random.Generator):
    """Build per-window targets (2,L), past-only (4,L) and sparse past-future (5,L+H) arrays."""
    contexts, past_only, past_future = [], [], []
    t = np.arange(CONTEXT + HORIZON)
    calendar = np.stack(
        [
            (t % 5) / 4.0,  # day of week
            (t % 21 == 20).astype(float),  # month end
            (t % 21 == 14).astype(float),  # opex
            (t % 32 == 7).astype(float),  # fomc
            (t % 63 == 30).astype(float),  # earnings
        ]
    ).astype(np.float32)
    for _ in range(N_WINDOWS):
        ret = rng.standard_t(4, CONTEXT) * 0.015
        rv5 = np.sqrt(np.convolve(ret**2, np.ones(5))[:CONTEXT])
        contexts.append(np.stack([ret, rv5]).astype(np.float32))
        past_only.append(rng.normal(size=(4, CONTEXT)).astype(np.float32))
        past_future.append(calendar.copy())
    return contexts, past_only, past_future


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    import torch
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()} | device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    t0 = time.perf_counter()
    model = TimesFM3Evaluator(
        ModelConfig(
            checkpoint_path="google/timesfm-3.0-pytorch",
            per_core_batch_size=args.batch_size,
            device=device,
        )
    )
    print(f"model load: {time.perf_counter() - t0:.1f}s")

    rng = np.random.default_rng(0)
    contexts, past_only, past_future = synthetic_inputs(rng)

    # Warm-up so CUDA initialisation does not pollute the timings.
    list(model.predict_batch(contexts=contexts[:2], horizon=HORIZON, **EXPLICIT_KWARGS))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    variants = {
        "uni": dict(univariate=True),
        "joint": {},
        "joint_po": dict(past_only_covariates=past_only),
        "full": dict(past_only_covariates=past_only, past_future_covariates=past_future),
    }
    ok = True
    for name, extra in variants.items():
        t0 = time.perf_counter()
        outs = list(model.predict_batch(contexts=contexts, horizon=HORIZON, **EXPLICIT_KWARGS, **extra))
        elapsed = time.perf_counter() - t0
        forecast = np.stack([o.forecast for o in outs])
        quantiles = np.stack([o.quantiles for o in outs])
        checks = {
            "shape": forecast.shape == (N_WINDOWS, 2, HORIZON)
            and quantiles.shape == (N_WINDOWS, 2, HORIZON, 9),
            "finite": bool(np.isfinite(quantiles).all()),
            "median==q[4]": bool(np.allclose(quantiles[..., 4], forecast)),
            "sorted": bool((np.diff(quantiles, axis=-1) >= 0).all()),
            "rv>=0": bool((quantiles[:, 1] >= 0).all()),
            "ret<0 possible": bool((quantiles[:, 0] < 0).any()),
        }
        ok &= all(checks.values())
        flags = " ".join(f"{k}={'OK' if v else 'FAIL'}" for k, v in checks.items())
        print(
            f"{name:9s} forecast{forecast.shape} quantiles{quantiles.shape} "
            f"{elapsed / N_WINDOWS * 1000:7.1f} ms/window | {flags}"
        )
        print(
            f"          ret median[0]={np.round(forecast[0, 0], 5)} "
            f"rv median[0]={np.round(forecast[0, 1], 5)}"
        )

    if device == "cuda":
        peak = torch.cuda.max_memory_allocated() / 2**30
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"peak VRAM allocated: {peak:.2f} GiB of {total:.2f} GiB")
        ok &= peak < total
    print("PROBE", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
