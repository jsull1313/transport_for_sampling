#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transport_sampling.config import ExperimentConfig
from transport_sampling.pipeline import evaluate_proposals_on_saved_run
from transport_sampling.registry import PROBLEM_REGISTRY, PROPOSAL_REGISTRY


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit a proposal and evaluate metrics on an existing saved sampler run."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--problem", default="parabola", choices=sorted(PROBLEM_REGISTRY))
    parser.add_argument("--proposal", default="gaussian", choices=sorted(PROPOSAL_REGISTRY))
    parser.add_argument("--proposal-coordinate-system", default="flattened")
    parser.add_argument("--target-reference-samples", type=int, default=50000)
    parser.add_argument("--target-reference-seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--main-reference-seed", type=int, default=2026)
    parser.add_argument("--proposal-metric-samples", type=int, default=5000)
    parser.add_argument("--proposal-fit-time", type=float, default=None)
    parser.add_argument("--mixture-components", type=int, default=3)
    parser.add_argument("--mixture-em-iterations", type=int, default=50)
    parser.add_argument("--mixture-regularization", type=float, default=1.0e-5)
    parser.add_argument("--mixture-init-seed", type=int, default=1234)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    problem = PROBLEM_REGISTRY[args.problem]()
    proposal_kwargs = {"coordinate_system": args.proposal_coordinate_system}
    if args.proposal == "gaussian":
        proposal_kwargs["regularization"] = args.mixture_regularization
    if args.proposal == "gaussian_mixture":
        proposal_kwargs.update(
            {
                "num_components": args.mixture_components,
                "regularization": args.mixture_regularization,
                "max_iterations": args.mixture_em_iterations,
                "init_seed": args.mixture_init_seed,
            }
        )
    proposal_fitter = PROPOSAL_REGISTRY[args.proposal](**proposal_kwargs)

    run_dir = args.run_dir.resolve()
    sampler_meta = json.loads((run_dir / "sampler_stage_metadata.json").read_text())
    config = ExperimentConfig(output_root=run_dir.parent, run_name=run_dir.name)
    config.sampler.step_size = sampler_meta["sampler_config"]["step_size"]
    config.proposal_eval.proposal_fit_time = (
        args.proposal_fit_time
        if args.proposal_fit_time is not None
        else sampler_meta["sampler_config"]["save_time"]
    )
    config.proposal_eval.proposal_coordinate_system = args.proposal_coordinate_system
    config.proposal_eval.target_reference_samples = args.target_reference_samples
    config.proposal_eval.target_reference_seeds = args.target_reference_seeds
    config.proposal_eval.main_reference_seed = args.main_reference_seed
    config.proposal_eval.proposal_metric_samples = args.proposal_metric_samples

    proposal_dir = evaluate_proposals_on_saved_run(
        problem=problem,
        proposal_fitter=proposal_fitter,
        config=config,
        run_dir=run_dir,
    )
    print(proposal_dir)


if __name__ == "__main__":
    main()
