"""CLI for the pre-registered volatility decision experiment (docs/vol_experiment_plan.md).

Example: python vol_experiment.py                      # S&P 100, TimesFM on the best device
         python vol_experiment.py --max-tickers 5      # quick partial run
Results are written per ticker as they finish; rerunning resumes from them (--fresh to redo).
"""

from __future__ import annotations

import argparse
import logging
import sys

from src.data import DataError
from src.model import TimesFMUnavailableError, make_forecaster
from src.vol_experiment import VolExperimentConfig, load_universe, run_experiment


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--tickers", default=None, help="comma-separated list instead of the S&P 100 file")
    p.add_argument("--max-tickers", type=int, default=None, help="only the first N tickers (smoke runs)")
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--end", default=None)
    p.add_argument("--backend", default="auto", choices=("auto", "cuda", "cpu", "mlx", "mock"))
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--variants", default="full,uni")
    p.add_argument("--min-windows", type=int, default=100, help="pre-registered: 100")
    p.add_argument("--out-dir", default="outputs/vol_experiment")
    p.add_argument("--fresh", action="store_true", help="ignore per-ticker results from earlier runs")
    p.add_argument("--time-budget-min", type=float, default=None,
                   help="stop cleanly after this many minutes; rerun the same command to continue")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("yfinance", "urllib3", "matplotlib", "PIL", "huggingface_hub", "filelock", "httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    universe = load_universe()
    sectors = dict(zip(universe["symbol"], universe["sector"]))
    tickers = ([t.strip().upper() for t in args.tickers.split(",") if t.strip()] if args.tickers
               else list(universe["symbol"]))
    if args.max_tickers:
        tickers = tickers[: args.max_tickers]

    cfg = VolExperimentConfig(tickers=tickers, years=args.years, end=args.end,
                              variants=tuple(v.strip() for v in args.variants.split(",")),
                              min_windows=args.min_windows, out_dir=args.out_dir, fresh=args.fresh,
                              time_budget_s=args.time_budget_min * 60 if args.time_budget_min else None)
    try:
        forecaster = make_forecaster(args.backend, args.batch_size)
    except TimesFMUnavailableError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 2
    try:
        run_experiment(cfg, forecaster, sectors)
    except DataError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
