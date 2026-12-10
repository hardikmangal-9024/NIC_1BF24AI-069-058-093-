"""Run the PSO vs Harris Hawks Optimization study for the NIC AAT.

Example
-------
python simulate.py
python simulate.py --runs 30 --dim 30 --pop 30 --fes 15000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from benchmarks import check_optima, get_benchmarks
from experiment import run_study
from report import write_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Particle Swarm Optimization and Harris Hawks Optimization."
    )
    parser.add_argument("--dim", type=int, default=30, help="Decision-variable dimension")
    parser.add_argument("--pop", type=int, default=30, help="Population size for both algorithms")
    parser.add_argument("--fes", type=int, default=15000, help="Shared function-evaluation budget")
    parser.add_argument("--runs", type=int, default=30, help="Independent paired runs per function")
    parser.add_argument("--seed", type=int, default=42, help="Master seed")
    parser.add_argument("--out", type=str, default="results", help="Directory for tables and figures")
    parser.add_argument("--report", type=str, default="REPORT.md", help="Report path")
    parser.add_argument("--no-report", action="store_true", help="Skip writing the report")
    args = parser.parse_args()
    if min(args.dim, args.pop, args.fes, args.runs) < 1:
        parser.error("--dim, --pop, --fes, and --runs must be positive")
    if args.fes < args.pop:
        parser.error("--fes must be at least --pop")
    return args


def main() -> None:
    args = parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    print("Checking benchmark optima...", flush=True)
    check_optima(args.dim)
    print(
        f"PSO vs HHO | D={args.dim} | pop={args.pop} | FEs={args.fes} | "
        f"runs={args.runs} | seed={args.seed}",
        flush=True,
    )
    payload = run_study(
        get_benchmarks(),
        dim=args.dim,
        pop=args.pop,
        max_fes=args.fes,
        runs=args.runs,
        seed=args.seed,
        out_dir=Path(args.out),
    )
    if not args.no_report:
        report_path = Path(args.report)
        write_report(payload, report_path)
        print(f"Wrote {report_path}", flush=True)
    print(f"Tables and figures: {Path(args.out).resolve()}", flush=True)


if __name__ == "__main__":
    main()
