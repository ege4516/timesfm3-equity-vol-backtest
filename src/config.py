"""Run configuration: plain dataclasses that serialise to JSON."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

QUANTILE_LEVELS = np.round(np.arange(0.1, 1.0, 0.1), 2)  # 0.1 ... 0.9
MEDIAN_INDEX = 4
LOWER_INDEX = 0  # p10
UPPER_INDEX = 8  # p90

TARGET_COLS = ("ret", "rv5")
PAST_ONLY_COLS = ("vol_chg", "vix_chg", "tnx_chg", "spy_ret")
COVARIATE_SYMBOLS = {"vix": "^VIX", "tnx": "^TNX", "spy": "SPY"}

VARIANTS = ("uni", "joint", "joint_po", "full", "full_sym")
BACKENDS = ("auto", "cuda", "cpu", "mlx", "mock")


@dataclass
class DataConfig:
    ticker: str = "NVDA"
    years: int = 10
    end: str | None = None  # inclusive YYYY-MM-DD; None = latest complete session
    rv_window: int = 5
    cache_dir: str = "data/cache"
    refresh: bool = False
    use_earnings: bool = True
    rv_estimator: str = "close"  # "close" (squared close-to-close) or "gkyz" (Garman-Klass-Yang-Zhang)


@dataclass
class ForecastConfig:
    context_len: int = 256
    horizon: int = 5
    step: int = 5
    backend: str = "auto"
    batch_size: int | None = None  # None = backend default
    checkpoint: str = "google/timesfm-3.0-pytorch"
    variant: str = "full"
    agg_method: str = "mc"
    n_mc: int = 20000
    use_cache: bool = True


@dataclass
class StrategyConfig:
    cost_bps: float = 10.0  # per side, charged on |delta weight|
    execution: str = "next_open"  # next_open | close
    band_rule: str = "expanding_pct"  # expanding_pct | fixed
    band_pct: float = 0.7
    band_fixed: float | None = None
    min_history: int = 20  # warm-up windows before any strategy trades
    min_edge: float = 0.0
    vol_target: float = 0.20  # annualised
    max_leverage: float = 1.0


@dataclass
class EvalConfig:
    conformal: bool = True
    conformal_alpha: float = 0.10  # per side
    conformal_gamma: float = 0.005
    conformal_window: int = 100
    conformal_warmup: int = 20
    bootstrap_reps: int = 2000
    bootstrap_block: float = 10.0
    seed: int = 42


@dataclass
class RunConfig:
    data: DataConfig = field(default_factory=DataConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    out_dir: str = "outputs"
    live: bool = True
    html: bool = True
    ablation: bool = False
    context_sweep: tuple[int, ...] = (128, 256, 512)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")

    def with_ticker(self, ticker: str) -> "RunConfig":
        return dataclasses.replace(self, data=dataclasses.replace(self.data, ticker=ticker))
