"""Real TimesFM 3.0 smoke test. Run with: uv run pytest -m slow (downloads ~1.3 GB once)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.slow

L, H = 256, 5


@pytest.mark.skipif(importlib.util.find_spec("timesfm3") is None, reason="timesfm3 is not installed")
def test_real_model_contract():
    from src.model import make_forecaster

    model = make_forecaster("auto", batch_size=8)
    rng = np.random.default_rng(0)
    ret = rng.standard_t(4, (4, L)) * 0.015
    rv = np.sqrt(np.stack([np.convolve(r**2, np.ones(5))[:L] for r in ret]))
    contexts = [np.stack([ret[i], rv[i]]).astype(np.float32) for i in range(4)]
    past_only = [rng.normal(size=(4, L)).astype(np.float32) for _ in range(4)]

    for kwargs in ({"past_only_covariates": past_only}, {"univariate": True}):
        outs = model.predict(contexts, H, **kwargs)
        assert len(outs) == 4
        for o in outs:
            assert o.forecast.shape == (2, H) and o.quantiles.shape == (2, H, 9)
            assert np.isfinite(o.quantiles).all()
            assert (np.diff(o.quantiles, axis=-1) >= 0).all()
            np.testing.assert_allclose(o.quantiles[..., 4], o.forecast)
            assert (o.quantiles[1] >= 0).all()  # make_positive clamps the RV row only
        assert any((o.quantiles[0] < 0).any() for o in outs)  # returns can go negative
