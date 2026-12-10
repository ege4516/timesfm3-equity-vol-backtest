"""TimesFM 3.0 adapters (PyTorch / MLX), a deterministic mock, and backend auto-detection.

Verified against google-research/timesfm src/timesfm3 (pip `timesfm` 3.0.2, import `timesfm3`).
The backends have different predict_batch defaults (the torch Evaluator turns symmetric
averaging and make_positive on, the MLX forecaster turns them off), so every keyword is
passed explicitly here to make both behave identically.
"""

from __future__ import annotations

import logging
import os
import platform
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
from scipy.stats import norm

from .config import MEDIAN_INDEX, QUANTILE_LEVELS

log = logging.getLogger(__name__)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DEFAULT_CHECKPOINT = "google/timesfm-3.0-pytorch"
DEFAULT_BATCH = {"cuda": 32, "cpu": 8, "mlx": 16, "mock": 64}
_FIXED_KWARGS = dict(
    return_quantiles=True,
    make_positive=True,  # clamps only rows whose context is all >= 0 (the RV row)
    sort_quantiles=True,
    use_znorm=False,
    padding_mode="none",
)


class TimesFMUnavailableError(RuntimeError):
    """TimesFM 3.0 could not be imported or loaded. The message says how to fix it."""


@dataclass(frozen=True)
class ForecastOutput:
    """Backend-independent forecast for one window."""

    forecast: np.ndarray  # (V, H) median
    quantiles: np.ndarray  # (V, H, 9) for levels 0.1 ... 0.9, sorted


class Forecaster(Protocol):
    name: str

    def predict(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        past_only_covariates: Sequence[np.ndarray] | None = None,
        past_future_covariates: Sequence[np.ndarray] | None = None,
        univariate: bool = False,
        symmetric: bool = False,
    ) -> list[ForecastOutput]: ...


def _install_hint() -> str:
    return (
        "How to fix:\n"
        "  1. Install the dependencies: `uv sync` (on Apple Silicon: `uv sync --extra mlx`).\n"
        "  2. The first run downloads the ~1.3 GB checkpoint google/timesfm-3.0-pytorch from\n"
        "     Hugging Face: check your network connection and free disk space. The cache lives\n"
        "     in HF_HOME (default ~/.cache/huggingface). HF_HUB_OFFLINE=1 only works once the\n"
        "     checkpoint is already cached.\n"
        "  3. To run the pipeline without the model, use `--backend mock`."
    )


class _BaseForecaster(ABC):
    """Shared validation, univariate unrolling and output normalisation."""

    name = "base"

    def predict(
        self,
        contexts: Sequence[np.ndarray],
        horizon: int,
        past_only_covariates: Sequence[np.ndarray] | None = None,
        past_future_covariates: Sequence[np.ndarray] | None = None,
        univariate: bool = False,
        symmetric: bool = False,
    ) -> list[ForecastOutput]:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        ctx = [np.atleast_2d(np.asarray(c, dtype=np.float32)) for c in contexts]
        if not ctx:
            return []
        n_var = ctx[0].shape[0]
        if any(c.shape[0] != n_var for c in ctx):
            raise ValueError("all contexts must have the same number of target variates")
        po = self._check_cov(past_only_covariates, ctx, 0, "past_only_covariates")
        pf = self._check_cov(past_future_covariates, ctx, horizon, "past_future_covariates")

        if univariate:
            flat = [row for c in ctx for row in c]
            raw = self._predict_raw(flat, horizon, None, None, symmetric)
            outs = []
            for i in range(len(ctx)):
                chunk = raw[i * n_var : (i + 1) * n_var]
                f = np.stack([np.asarray(r[0]).reshape(-1) for r in chunk])
                q = np.stack([np.asarray(r[1]).reshape(horizon, -1) for r in chunk])
                outs.append((f, q))
        else:
            outs = self._predict_raw(ctx, horizon, po, pf, symmetric)

        results = []
        for f, q in outs:
            f = np.atleast_2d(np.asarray(f, dtype=np.float64))
            q = np.asarray(q, dtype=np.float64)
            if q.ndim == 2:
                q = q[None]
            if q.shape != (n_var, horizon, len(QUANTILE_LEVELS)) or f.shape != (n_var, horizon):
                raise RuntimeError(f"{self.name}: unexpected output shapes {f.shape}, {q.shape}")
            if not (np.isfinite(f).all() and np.isfinite(q).all()):
                raise RuntimeError(f"{self.name}: forecast contains NaN or inf")
            results.append(ForecastOutput(forecast=f, quantiles=q))
        if len(results) != len(ctx):
            raise RuntimeError(f"{self.name}: got {len(results)} outputs for {len(ctx)} inputs")
        return results

    @staticmethod
    def _check_cov(covs, ctx, extra: int, name: str):
        if covs is None:
            return None
        covs = [np.atleast_2d(np.asarray(c, dtype=np.float32)) for c in covs]
        if len(covs) != len(ctx):
            raise ValueError(f"{name} must have one entry per context")
        for c, x in zip(covs, ctx):
            if c.shape[-1] != x.shape[-1] + extra:
                raise ValueError(f"{name}: time length {c.shape[-1]} != {x.shape[-1] + extra}")
            if not np.isfinite(c).all():
                raise ValueError(f"{name} contains NaN or inf")
        return covs

    @abstractmethod
    def _predict_raw(self, contexts, horizon, po, pf, symmetric) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return (forecast, quantiles) per context, in input order."""


class TimesFM3TorchAdapter(_BaseForecaster):
    name = "timesfm3-torch"

    def __init__(self, device: str, batch_size: int | None = None, checkpoint: str = DEFAULT_CHECKPOINT):
        try:
            from timesfm3 import ModelConfig, TimesFM3Evaluator
        except Exception as exc:  # ImportError or AttributeError from the lazy re-export
            raise TimesFMUnavailableError(
                f"Could not import the TimesFM 3.0 PyTorch backend ({exc!r}).\n" + _install_hint()
            ) from exc
        self.device = device
        self.batch_size = batch_size or DEFAULT_BATCH.get(device, 8)
        self.checkpoint = checkpoint
        try:
            self._model = TimesFM3Evaluator(
                ModelConfig(checkpoint_path=checkpoint, per_core_batch_size=self.batch_size, device=device)
            )
        except Exception as exc:
            raise TimesFMUnavailableError(
                f"Could not load the TimesFM 3.0 checkpoint '{checkpoint}' on {device} ({exc!r}).\n"
                + _install_hint()
            ) from exc

    def _predict_raw(self, contexts, horizon, po, pf, symmetric):
        outs = self._model.predict_batch(
            contexts=contexts,
            horizon=horizon,
            past_only_covariates=po,
            past_future_covariates=pf,
            use_symmetric_averaging=symmetric,
            **_FIXED_KWARGS,
        )
        return [(o.forecast, o.quantiles) for o in outs]


class TimesFM3MLXAdapter(_BaseForecaster):
    name = "timesfm3-mlx"

    def __init__(self, batch_size: int | None = None, checkpoint: str = DEFAULT_CHECKPOINT):
        try:
            from timesfm3.mlx import TimesFM3Forecaster
        except Exception as exc:
            raise TimesFMUnavailableError(
                f"Could not import the TimesFM 3.0 MLX backend ({exc!r}).\n" + _install_hint()
            ) from exc
        self.device = "mlx"
        self.batch_size = batch_size or DEFAULT_BATCH["mlx"]
        self.checkpoint = checkpoint
        try:
            self._model = TimesFM3Forecaster.from_pretrained(checkpoint, per_core_batch_size=self.batch_size)
        except Exception as exc:
            raise TimesFMUnavailableError(
                f"Could not load the TimesFM 3.0 checkpoint '{checkpoint}' with MLX ({exc!r}).\n"
                + _install_hint()
            ) from exc

    def _predict_raw(self, contexts, horizon, po, pf, symmetric):
        outs = self._model.predict_batch(
            contexts=contexts,
            horizon=horizon,
            past_only_covariates=po,
            past_future_covariates=pf,
            use_symmetric_averaging=symmetric,
            **_FIXED_KWARGS,
        )
        return [(o.forecast, o.quantiles) for o in outs]


class MockForecaster(_BaseForecaster):
    """Deterministic stand-in: Gaussian quantiles from the mean/std of the last `lookback` points.

    Mirrors the real output contract (median == quantile index 4, sorted, non-negative rows
    clamped at 0) so the full pipeline can run without the model.
    """

    name = "mock"

    def __init__(self, lookback: int = 60):
        self.lookback = lookback
        self.device = "cpu"
        self.batch_size = DEFAULT_BATCH["mock"]
        self.checkpoint = "mock"
        self._z = norm.ppf(QUANTILE_LEVELS)

    def _predict_raw(self, contexts, horizon, po, pf, symmetric):
        outs = []
        for c in contexts:
            c2 = np.atleast_2d(c).astype(np.float64)
            tail = c2[:, -self.lookback :]
            mu = tail.mean(axis=1)
            sd = tail.std(axis=1) + 1e-8
            q = mu[:, None, None] + sd[:, None, None] * self._z[None, None, :]
            q = np.repeat(q, horizon, axis=1)  # (V, H, 9)
            nonneg = (c2 >= 0).all(axis=1)
            q[nonneg] = np.maximum(q[nonneg], 0.0)
            f = q[..., MEDIAN_INDEX]
            if np.ndim(c) == 1:
                f, q = f[0], q[0]
            outs.append((f, q))
        return outs


# --------------------------------------------------------------------------- backend selection


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _mlx_available() -> bool:
    try:
        import timesfm3.mlx  # noqa: F401

        return True
    except Exception:
        return False


def _torch():
    try:
        import torch

        return torch
    except Exception:
        return None


def resolve_backend(requested: str = "auto") -> tuple[str, str]:
    """Map --backend to (backend, device): auto prefers CUDA, then Apple MLX, then CPU."""
    requested = requested.lower()
    if requested == "mock":
        return "mock", "cpu"
    if requested == "mlx":
        if not _is_apple_silicon():
            raise TimesFMUnavailableError("The MLX backend needs Apple Silicon (macOS arm64). "
                                          "Use --backend auto, cuda or cpu instead.")
        return "mlx", "mlx"
    torch = _torch()
    if requested == "cuda":
        if torch is None or not torch.cuda.is_available():
            raise TimesFMUnavailableError(
                "--backend cuda was requested but torch.cuda.is_available() is False. Check that the "
                "CUDA build of torch is installed (uv sync uses the cu130 wheel index on Windows/Linux) "
                "and that the NVIDIA driver works (nvidia-smi). Use --backend cpu to run on the CPU."
            )
        return "torch", "cuda"
    if requested == "cpu":
        if torch is None:
            raise TimesFMUnavailableError("PyTorch is not installed.\n" + _install_hint())
        return "torch", "cpu"
    if requested != "auto":
        raise ValueError(f"unknown backend '{requested}'")
    if torch is not None and torch.cuda.is_available():
        return "torch", "cuda"
    if _is_apple_silicon() and _mlx_available():
        return "mlx", "mlx"
    if torch is not None:
        return "torch", "cpu"
    raise TimesFMUnavailableError("Neither PyTorch nor the MLX backend is available.\n" + _install_hint())


def make_forecaster(
    backend: str = "auto",
    batch_size: int | None = None,
    checkpoint: str = DEFAULT_CHECKPOINT,
) -> _BaseForecaster:
    kind, device = resolve_backend(backend)
    if kind == "mock":
        return MockForecaster()
    if kind == "mlx":
        model = TimesFM3MLXAdapter(batch_size=batch_size, checkpoint=checkpoint)
    else:
        model = TimesFM3TorchAdapter(device=device, batch_size=batch_size, checkpoint=checkpoint)
    log.info("loaded %s on %s (batch size %d)", model.name, device, model.batch_size)
    return model


def describe_device(forecaster) -> dict:
    info = {"backend": forecaster.name, "device": getattr(forecaster, "device", "?"),
            "batch_size": getattr(forecaster, "batch_size", None)}
    torch = _torch()
    if torch is not None:
        info["torch"] = torch.__version__
        if info["device"] == "cuda" and torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    try:
        from importlib.metadata import version

        info["timesfm"] = version("timesfm")
    except Exception:
        info["timesfm"] = None
    return info
