"""Post-hoc (not pre-registered) analyses of the volatility experiment: log-HAR benchmarks.

Reads outputs/vol_experiment/per_ticker/ and the data/earnings caches; needs no model and no GPU.
Example: python vol_posthoc.py
"""

from __future__ import annotations

import argparse
import logging
import sys

from src.vol_posthoc import run_posthoc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-dir", default="outputs/vol_experiment")
    p.add_argument("--end", default="2026-12-08", help="must match the experiment's --end")
    p.add_argument("--years", type=int, default=10)
    args = p.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    logging.basicConfig(level="WARNING", format="%(levelname)s %(name)s: %(message)s")
    run_posthoc(args.exp_dir, years=args.years, end=args.end)
    return 0


if __name__ == "__main__":
    sys.exit(main())
