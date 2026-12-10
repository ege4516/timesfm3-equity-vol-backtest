"""Adapter behaviour without the real model: clear errors, explicit kwargs, univariate mode."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from src import model as model_mod
from src.model import TimesFM3TorchAdapter, TimesFMUnavailableError, resolve_backend


def _fake_timesfm3(record: dict) -> types.ModuleType:
    """A stand-in `timesfm3` module whose evaluator records the predict_batch kwargs."""
    mod = types.ModuleType("timesfm3")

    class ModelConfig:
        def __init__(self, **kw):
            record["config"] = kw

    class Out:
        def __init__(self, forecast, quantiles):
            self.forecast, self.quantiles = forecast, quantiles

    class TimesFM3Evaluator:
        def __init__(self, config):
            pass

        def predict_batch(self, contexts, horizon, past_only_covariates=None, past_future_covariates=None, **kw):
            record["kwargs"] = kw
            record["contexts"] = contexts
            record["po"] = past_only_covariates
            levels = np.linspace(-1, 1, 9)
            for c in contexts:
                c = np.asarray(c)
                if c.ndim == 1:
                    q = np.tile(levels, (horizon, 1))
                    yield Out(q[:, 4], q)
                else:
                    q = np.tile(levels, (c.shape[0], horizon, 1))
                    yield Out(q[..., 4], q)

    mod.ModelConfig = ModelConfig
    mod.TimesFM3Evaluator = TimesFM3Evaluator
    return mod


def test_missing_timesfm3_gives_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "timesfm3", None)  # makes `import timesfm3` fail
    with pytest.raises(TimesFMUnavailableError) as err:
        TimesFM3TorchAdapter(device="cpu")
    message = str(err.value)
    assert "uv sync" in message and "--backend mock" in message


def test_adapter_passes_every_kwarg_explicitly(monkeypatch):
    record: dict = {}
    monkeypatch.setitem(sys.modules, "timesfm3", _fake_timesfm3(record))
    adapter = TimesFM3TorchAdapter(device="cpu", batch_size=4)
    assert record["config"]["per_core_batch_size"] == 4
    assert record["config"]["checkpoint_path"] == "google/timesfm-3.0-pytorch"

    ctx = [np.random.default_rng(i).normal(size=(2, 64)).astype(np.float32) for i in range(3)]
    po = [np.zeros((4, 64), np.float32) for _ in range(3)]
    outs = adapter.predict(ctx, 5, past_only_covariates=po)
    assert record["kwargs"] == {
        "use_symmetric_averaging": False,
        "return_quantiles": True,
        "make_positive": True,
        "sort_quantiles": True,
        "use_znorm": False,
        "padding_mode": "none",
    }
    assert len(outs) == 3 and outs[0].quantiles.shape == (2, 5, 9)

    adapter.predict(ctx, 5, symmetric=True)
    assert record["kwargs"]["use_symmetric_averaging"] is True


def test_univariate_mode_unrolls_rows_and_drops_covariates(monkeypatch):
    record: dict = {}
    monkeypatch.setitem(sys.modules, "timesfm3", _fake_timesfm3(record))
    adapter = TimesFM3TorchAdapter(device="cpu")
    ctx = [np.ones((2, 32), np.float32) * i for i in range(3)]
    po = [np.zeros((4, 32), np.float32) for _ in range(3)]
    outs = adapter.predict(ctx, 5, past_only_covariates=po, univariate=True)
    assert len(record["contexts"]) == 6 and all(np.ndim(c) == 1 for c in record["contexts"])
    assert record["po"] is None
    assert [o.forecast.shape for o in outs] == [(2, 5)] * 3


def test_resolve_backend(monkeypatch):
    assert resolve_backend("mock") == ("mock", "cpu")
    monkeypatch.setattr(model_mod, "_is_apple_silicon", lambda: False)
    with pytest.raises(TimesFMUnavailableError):
        resolve_backend("mlx")
    with pytest.raises(ValueError):
        resolve_backend("tpu")
