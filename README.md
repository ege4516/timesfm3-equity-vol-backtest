# TimesFM 3.0 on US Equities: Walk-Forward Backtest and a Pre-Registered Volatility Test

A leak-free evaluation framework for Google's **TimesFM 3.0** time-series foundation model (330M parameters,
natively multivariate, zero-shot). The project covers 5-day **log-return** and **realised-volatility** forecasts
on US stocks, plus a **pre-registered** decision experiment on the S&P 100 that asks whether TimesFM is worth
pursuing for volatility forecasting.

> **Research and education only. Not investment advice.** The code in this repository is Apache-2.0. The
> TimesFM 3.0 **weights** are a separate download under the *TimesFM Non-Commercial License v1.0*: non-commercial,
> non-production use only. Google offers commercial use through BigQuery.

## Key findings

**1. Returns and direction: no edge.** Tested on NVDA, AAPL and MSFT over 10 years (450 non-overlapping 5-day
windows each).
- Directional accuracy never beat the "always up" base rate.
- The p10–p90 bands were slightly too narrow, with 12–14% of outcomes falling below p10 against a 10% target.
- Pinball loss was 2–3% worse than an EWMA baseline.
- A long-only signal strategy was statistically indistinguishable from buy-and-hold (bootstrap Sharpe CIs
  include 0).

**2. Volatility: no edge over a well-specified classical model.** 98 S&P 100 stocks, 430 weekly origins,
Garman-Klass-Yang-Zhang realised variance.

| Comparison (recalibrated QLIKE; ratio < 1 means TimesFM is better) | Ratio | One-sided p | TimesFM better on |
|---|---|---|---|
| vs **log-HAR-X** (past volatility + earnings dates, no VIX) | 0.96 | 0.28 | 65% of stocks |
| vs **log-HAR-XV** (adds the VIX level as implied variance) | 1.07 | 0.97 | 26% of stocks |
| vs HAR-X in levels, 1000-day window | 0.91 | 0.03 | 81% of stocks |
| vs EWMA | 0.68 | <0.001 | 100% of stocks |

- **The pre-registered rule returned "CONTINUE", but that was an artefact of the benchmark.** The pre-registered
  benchmark was a HAR model estimated in levels. Its 1000-day window spans COVID, and its forecasts occasionally
  collapsed to the floor (mostly in 2023), so it was a weak opponent.
- **Against the benchmark without VIX, TimesFM has no significant edge.** This comparison is the most
  conservative one: TimesFM sees strictly more information than log-HAR-X, and log-HAR-X was not picked as the
  "best" model.
- **A log-HAR with the VIX level beats TimesFM in 8 of 9 years.** TimesFM sees only VIX changes, not the level;
  feeding it the VIX level was not tested.
- **Verdict for the volatility direction: STOP.** The log-HAR analysis is post hoc. The stopping rule ("if TimesFM
  cannot beat log-HAR, the volatility direction closes") was stated before any log-HAR result was seen.

**3. Byproduct.** `log_har_forecast` in `src/vol_models.py` is the best of the models tested. It needs no GPU and
no model licence. It was selected in-sample from four log-HAR variants.

The full write-up (in Turkish) is in `docs/vol_experiment_results.md`. The frozen pre-registration is
`docs/vol_experiment_plan.md`; its SHA-256 (`272e6a87...3d259`) is recorded in the experiment's output.

## Installation

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is optional.

```bash
uv sync                 # creates .venv; on Windows/Linux torch comes from the CUDA (cu130) wheel index
uv sync --extra mlx     # Apple Silicon only: MLX backend
```

- PyPI's torch wheels are CPU-only on Windows, so `pyproject.toml` pins torch to
  `https://download.pytorch.org/whl/cu130`. Use `cu126` if your driver does not support CUDA 13.
- The first run downloads the ~1.3 GB checkpoint `google/timesfm-3.0-pytorch` from Hugging Face. It is cached in
  `HF_HOME`, by default `~/.cache/huggingface`. No token is needed.
- Without uv:
  `pip install "timesfm[torch]>=3.0.2" torch yfinance pandas numpy scipy matplotlib huggingface_hub pytest --extra-index-url https://download.pytorch.org/whl/cu130`

**Hardware.** This is not a heavy-GPU workload. Measured speeds:

| Variant | RTX 3050 Laptop (4 GB) | Ryzen 5 5600H CPU |
|---|---|---|
| `full`, ms per window | 36 | 358 |
| `uni`, ms per window | 18 | 76 |
| Peak VRAM | 1.45 GB | - |

A single-stock backtest takes about 15 s on that GPU. The full S&P 100 experiment takes about 45 min on the GPU
and an estimated 5–6 h on the CPU.

Check the installation against the real model:

```bash
uv run python scripts/probe_timesfm.py   # shapes, NaN check, peak VRAM, time per window
```

## Usage

```bash
uv run python main.py --ticker AAPL                       # one stock, all defaults
uv run python main.py --ticker NVDA --horizon 5 --context 256 --backend auto
uv run python main.py --tickers NVDA,AAPL,MSFT            # several stocks + a combined summary
uv run python main.py --ticker AAPL --ablation            # variant and context-length ablation
uv run python main.py --ticker AAPL --backend mock        # end to end without the model
```

| Flag | Default | Meaning |
|---|---|---|
| `--ticker` / `--tickers` | `NVDA` | Target stock(s); a comma-separated list runs the multi-stock mode |
| `--years` | `10` | Years of daily history to download |
| `--horizon` / `--context` / `--step` | `5` / `256` / `5` | Trading days |
| `--backend` | `auto` | `auto` (CUDA, then MLX, then CPU), `cuda`, `cpu`, `mlx`, `mock` |
| `--variant` | `full` | `uni`, `joint`, `joint_po`, `full`, `full_sym` (see Methodology) |
| `--rv-estimator` | `close` | Volatility channel: squared close-to-close returns or `gkyz` |
| `--agg` | `mc` | Per-step to cumulative quantiles: `mc` or `gaussian` |
| `--execution` | `next_open` | Trade at the next open (`next_open`) or at the signal close (`close`) |
| `--cost-bps` | `10` | Commission plus slippage per side |
| `--band-rule` / `--band-pct` / `--band-fixed` | `expanding_pct` / `0.7` | Uncertainty filter |
| `--vol-target` | `0.20` | Annual target for the volatility-targeted variants |
| `--no-conformal`, `--no-live`, `--no-html`, `--no-earnings` | | Switch off the module |
| `--refresh-data`, `--no-cache` | | Ignore the download / forecast cache |

Exit codes:
- `0`: success.
- `2`: TimesFM could not be loaded; the message explains how to fix it.
- `3`: data could not be downloaded.

### Outputs (`outputs/<TICKER>/`)

| File | Content |
|---|---|
| `fan_chart_last_window.png` | Last evaluated window: decile fan, median, realised path, conformal band |
| `fan_chart_live.png`, `live_forecast.json` | Next 5 sessions after the latest close (forecast only) |
| `equity_curves.png` | Strategies vs buy-and-hold, log scale, with a drawdown panel |
| `calibration.png` | Reliability diagram, coverage by step, rolling coverage |
| `volatility.png` | 5-day volatility forecast vs realised |
| `ablation.png`, `context_sweep.png`, `*.csv` | With `--ablation` |
| `summary.json`, `windows.csv`, `config.json`, `run_meta.json` | All metrics, the per-window table, settings, versions |
| `report.html` | Self-contained report (Turkish) |

The multi-stock mode also writes `outputs/universe/`. Downloaded data (`data/cache/`) and outputs are not part of
this repository; see "Data sources" below.

## Methodology

**Data.** yfinance provides split- and dividend-adjusted daily OHLCV. Every series is aligned to the stock's
trading calendar as of each date. Gaps are only forward-filled, never back-filled. A partial bar for the current
day is dropped while the market is open.

**Targets (2 variates).**
- Daily log return.
- 5-day realised volatility, from squared close-to-close returns or from the Garman-Klass-Yang-Zhang estimator.

**Covariates known only up to the origin (`past_only_covariates`).**
- Log volume change.
- ^VIX log change.
- ^TNX change.
- SPY log return.

**Covariates known in advance (`past_future_covariates`, `full` variant).**
- Day of week.
- Month end.
- Monthly options expiry.
- Scheduled FOMC statement days (`src/static/fomc_dates.csv`, from federalreserve.gov).
- Earnings reaction days.

These channels are built from dates only, never from prices.

**Leakage control.** The model is frozen (zero-shot), so each window is built only from data up to its origin,
and all windows go through the model in one batched call. Normalisation happens inside the model per window
(RevIN); nothing is normalised globally. The tests scramble every value after an origin and check that the
model's inputs for that origin stay bit-identical.

**Cumulative bands.** Summing daily p10/p90 values assumes perfect comonotonicity and overstates the band. The
code instead samples from each step's interpolated quantile function (Monte Carlo, independence across steps);
`--agg gaussian` is a closed-form alternative.

**Evaluation.**
- Directional accuracy against 50%, the "always up" base rate and momentum, with binomial tests.
- p10–p90 coverage, reliability diagrams and pinball loss on log returns.
- VaR exceedance with Kupiec and Christoffersen tests.
- Volatility losses: QLIKE, MSE and Mincer-Zarnowitz regression.
- Diebold-Mariano tests (Harvey-Leybourne-Newbold correction) against EWMA, random-walk and historical-simulation
  baselines.
- Stationary-bootstrap confidence intervals for Sharpe differences.

**Conformal calibration.** Adaptive conformal inference (Gibbs & Candès 2021). Each band side and each horizon
step is calibrated separately, using only outcomes already known at the origin.

**Strategies.** The signal goes long when the median 5-day return is positive and the band is narrower than the
70th percentile of past band widths. Trades execute at the next open with 10 bps per side. Volatility-targeted
variants and buy-and-hold run through the same accounting engine over the same dates.

**Ablation.** `uni`, `joint`, `joint_po`, `full` and `full_sym` on a common set of origins, plus a context-length
sweep over 128, 256 and 512.

## The pre-registered volatility experiment

```bash
uv run python vol_experiment.py                  # S&P 100; resumes from per-stock results if interrupted
uv run python vol_experiment.py --max-tickers 3  # short smoke run
uv run python vol_experiment.py --time-budget-min 7.5   # stop cleanly after N minutes; rerun to continue
uv run python vol_posthoc.py                     # post-hoc log-HAR analysis (no model, no GPU)
```

**Setup.**
- Universe: S&P 100 (`src/static/sp100_tickers.csv`).
- Target: 5-day Garman-Klass-Yang-Zhang realised variance.
- Benchmarks: HAR family (Corsi 2009), each estimated per origin on data available at the origin only, and EWMA.
- Leak-free scale recalibration, identical for every model.

**Statistics.**
- The pooled Diebold-Mariano test averages loss differences across stocks for each origin date, then applies a
  Newey-West test to that time series.
- Decision rule: the QLIKE ratio must be ≤ 0.97, the one-sided p-value < 0.05, and TimesFM must win on at least
  60% of stocks.

**Outputs (`outputs/vol_experiment/`).**
- `summary.json`, `comparisons.csv`, `models.csv`, `tickers.csv`, `sectors.csv`, charts and `report.html`.
- The verdict labels in these files are Turkish: DEVAM = continue, DUR = stop, GECERSIZ = invalid.

## Tests

```bash
uv run pytest            # 72 offline tests: synthetic data, mock model, no network
uv run pytest -m slow    # contract test against the real TimesFM 3.0 checkpoint
```

## Project structure

```
main.py                     CLI for backtests
vol_experiment.py           CLI for the pre-registered volatility experiment
vol_posthoc.py              CLI for the post-hoc log-HAR analysis
scripts/probe_timesfm.py    real-model probe (shapes, NaN, VRAM, speed)
src/config.py               settings (dataclasses)
src/data.py                 download, cache, alignment, features, GKYZ variance
src/market_calendar.py      NYSE calendar and calendar covariates
src/model.py                TimesFM 3.0 PyTorch/MLX adapters, mock, backend selection
src/backtest.py             windows, batched inference, forecast cache
src/aggregation.py          per-step to cumulative quantiles, price bands
src/baselines.py            EWMA, random walk, historical simulation
src/calibration.py          adaptive conformal calibration
src/strategy.py             signals, volatility targeting, accounting engine
src/metrics.py              metrics
src/stats_tests.py          statistical tests (incl. pooled Newey-West DM)
src/vol_models.py           HAR / HAR-X / HAR-XV / log-HAR / EWMA, recalibration
src/vol_experiment.py       pre-registered experiment
src/vol_posthoc.py          post-hoc log-HAR analysis
src/ablation.py, src/live.py, src/pipeline.py, src/universe.py, src/plotting.py, src/report.py
docs/                       pre-registration and results (Turkish)
tests/                      test suite
```

## Limitations

- **Adjusted prices, Sharpe with a zero risk-free rate.**
- **Survivorship bias:** the universe is today's S&P 100.
- **yfinance** is an unofficial API, so data can change between downloads. The experiment pins its end date
  (2026-12-08).
- **Earnings dates** are yfinance's realised dates and are assumed to be known in advance.
- **Live mode** projects future sessions from NYSE holiday rules, so unscheduled closures are not predicted.
- **Model setting:** one horizon (5 days), one context length (256) and zero-shot use only. Fine-tuning was not
  tested.

## Data sources and attribution

- **Market data:** Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance). Downloaded data is
  **not** redistributed here; the code downloads it on demand.
- **FOMC meeting dates:** [federalreserve.gov](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm).
- **S&P 100 constituents:** from [Wikipedia](https://en.wikipedia.org/wiki/S%26P_100), as of 2026-09-21.

## License

This project is licensed under the [Apache License 2.0](LICENSE). TimesFM is developed by Google Research; its code
is Apache-2.0 and its 3.0 weights are distributed under the TimesFM Non-Commercial License v1.0.

## References

- TimesFM: <https://github.com/google-research/timesfm>
- Model card: <https://huggingface.co/google/timesfm-3.0-pytorch>
- Announcement: <https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/>
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*.
- Garman, M. & Klass, M. (1980); Yang, D. & Zhang, Q. (2000), range-based volatility estimators.
- Patton, A. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*.
- Diebold, F. & Mariano, R. (1995); Harvey, D., Leybourne, S. & Newbold, P. (1997).
- Gibbs, I. & Candès, E. (2021). Adaptive conformal inference under distribution shift.
