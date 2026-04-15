#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transport_sampling.benchmarking import default_benchmark_suite, run_benchmark_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the fair sampler benchmark suite for hard-target constrained samplers."
    )
    parser.add_argument("--output-root", type=Path, default=Path("results/benchmarks"))
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--base-seed", type=int, default=314)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suite = default_benchmark_suite(
        output_root=args.output_root,
        repeats=args.repeats,
        base_seed=args.base_seed,
    )
    benchmark_dir = run_benchmark_suite(suite)
    print(benchmark_dir)


if __name__ == "__main__":
    main()
