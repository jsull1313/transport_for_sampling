#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transport_sampling.soft_benchmarking import default_soft_benchmark_suite, run_soft_benchmark_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the softened-sampler benchmark suite.")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--base-seed", type=int, default=2718)
    parser.add_argument("--output-root", type=Path, default=Path("results/benchmarks"))
    args = parser.parse_args()

    suite = default_soft_benchmark_suite(
        output_root=args.output_root,
        repeats=args.repeats,
        base_seed=args.base_seed,
    )
    benchmark_dir = run_soft_benchmark_suite(suite)
    print(f"benchmark_dir={benchmark_dir}")


if __name__ == "__main__":
    main()
