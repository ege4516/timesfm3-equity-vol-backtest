"""CLI: TimesFM 3.0 multivariate return/volatility forecasts with a walk-forward backtest.

Example: python main.py --ticker NVDA --horizon 5 --context 256 --backend auto
"""

from __future__ import annotations

import argparse
import logging
import sys

from src.config import BACKENDS, VARIANTS, DataConfig, EvalConfig, ForecastConfig, RunConfig, StrategyConfig
from src.data import DataError
from src.model import TimesFMUnavailableError, make_forecaster


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--ticker", default="NVDA", help="target stock")
    g.add_argument("--tickers", default=None, help="comma-separated list; overrides --ticker")
    g.add_argument("--years", type=int, default=10, help="years of daily history to download")
    g.add_argument("--end", default=None, help="last date (YYYY-MM-DD); default: latest complete session")
    g.add_argument("--refresh-data", action="store_true", help="ignore the CSV download cache")
    g.add_argument("--no-earnings", action="store_true", help="drop the earnings-date calendar channel")
    g.add_argument("--rv-estimator", choices=("close", "gkyz"), default="close",
                   help="realised-vol channel: squared close-to-close returns or Garman-Klass-Yang-Zhang")

    g = p.add_argument_group("model")
    g.add_argument("--horizon", type=int, default=5)
    g.add_argument("--context", type=int, default=256)
    g.add_argument("--step", type=int, default=5)
    g.add_argument("--backend", choices=BACKENDS, default="auto")
    g.add_argument("--batch-size", type=int, default=None, help="default: 32 on cuda, 8 on cpu")
    g.add_argument("--variant", choices=VARIANTS, default=ForecastConfig.variant)
    g.add_argument("--agg", choices=("mc", "gaussian"), default="mc", help="per-step -> cumulative quantiles")
    g.add_argument("--no-cache", action="store_true", help="do not reuse cached forecasts")
    g.add_argument("--ablation", action="store_true", help="also run variant and context-length ablations")

    g = p.add_argument_group("strategy")
    g.add_argument("--execution", choices=("next_open", "close"), default="next_open")
    g.add_argument("--cost-bps", type=float, default=10.0, help="per side")
    g.add_argument("--band-rule", choices=("expanding_pct", "fixed"), default="expanding_pct")
    g.add_argument("--band-pct", type=float, default=0.7, help="percentile of past band widths")
    g.add_argument("--band-fixed", type=float, default=None, help="fixed p90-p10 width (log return)")
    g.add_argument("--vol-target", type=float, default=0.20, help="annualised, for vol-targeted variants")

    g = p.add_argument_group("output")
    g.add_argument("--no-conformal", action="store_true")
    g.add_argument("--no-live", action="store_true")
    g.add_argument("--no-html", action="store_true")
    g.add_argument("--out-dir", default="outputs")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> RunConfig:
    return RunConfig(
        data=DataConfig(ticker=args.ticker.upper(), years=args.years, end=args.end, refresh=args.refresh_data,
                        use_earnings=not args.no_earnings, rv_estimator=args.rv_estimator),
        forecast=ForecastConfig(
            context_len=args.context, horizon=args.horizon, step=args.step, backend=args.backend,
            batch_size=args.batch_size, variant=args.variant, agg_method=args.agg, use_cache=not args.no_cache,
        ),
        strategy=StrategyConfig(
            cost_bps=args.cost_bps, execution=args.execution, band_rule=args.band_rule,
            band_pct=args.band_pct, band_fixed=args.band_fixed, vol_target=args.vol_target,
        ),
        evaluation=EvalConfig(conformal=not args.no_conformal, seed=args.seed),
        out_dir=args.out_dir,
        live=not args.no_live,
        html=not args.no_html,
        ablation=args.ablation,
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("yfinance", "urllib3", "matplotlib", "PIL", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = build_config(args)
    tickers = [t.strip().upper() for t in (args.tickers or args.ticker).split(",") if t.strip()]

    try:
        forecaster = make_forecaster(cfg.forecast.backend, cfg.forecast.batch_size, cfg.forecast.checkpoint)
    except TimesFMUnavailableError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 2

    from src.universe import run_universe

    try:
        run_universe(cfg, tickers, forecaster)
    except DataError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
