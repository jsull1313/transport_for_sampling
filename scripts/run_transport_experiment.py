#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transport_sampling.config import ExperimentConfig
from transport_sampling.pipeline import (
    build_run_dir,
    evaluate_proposals_on_saved_run,
    run_sampler_stage,
)
from transport_sampling.registry import (
    PROBLEM_REGISTRY,
    PROPOSAL_REGISTRY,
    SAMPLER_REGISTRY,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a modular transport-sampling experiment and proposal evaluation."
    )
    parser.add_argument("--problem", default="parabola", choices=sorted(PROBLEM_REGISTRY))
    parser.add_argument("--sampler", default="reflected_euler", choices=sorted(SAMPLER_REGISTRY))
    parser.add_argument("--proposal", default="gaussian", choices=sorted(PROPOSAL_REGISTRY))
    parser.add_argument("--proposal-coordinate-system", default="flattened")
    parser.add_argument("--output-root", type=Path, default=Path("results/runs"))
    parser.add_argument("--run-name", default="")
    parser.add_argument("--num-particles", type=int, default=5000)
    parser.add_argument("--step-size", type=float, default=1.0e-7)
    parser.add_argument("--final-time", type=float, default=1.0)
    parser.add_argument("--save-time", type=float, default=0.02)
    parser.add_argument("--proposal-fit-time", type=float, default=0.02)
    parser.add_argument("--aldi-smoothing-scale", type=float, default=0.05)
    parser.add_argument("--aldi-smoothing-shift", type=float, default=None)
    parser.add_argument(
        "--aldi-initialization",
        default="base",
        choices=["base", "projected_origin_jitter"],
    )
    parser.add_argument("--aldi-initial-jitter", type=float, default=0.5)
    parser.add_argument("--reflection-hit-tolerance", type=float, default=1.0e-10)
    parser.add_argument("--reflection-hit-max-iterations", type=int, default=80)
    parser.add_argument("--penalty-lambda", type=float, default=0.05)
    parser.add_argument(
        "--penalty-projection-mode",
        default="analytic",
        choices=["analytic", "numeric"],
    )
    parser.add_argument("--mamla-interior-eps", type=float, default=1.0e-10)
    parser.add_argument("--mamla-newton-tol", type=float, default=1.0e-10)
    parser.add_argument("--mamla-max-newton-iterations", type=int, default=40)
    parser.add_argument("--mamla-max-backtracks", type=int, default=40)
    parser.add_argument("--mamla-initial-jitter", type=float, default=0.0)
    parser.add_argument("--mixture-components", type=int, default=3)
    parser.add_argument("--mixture-em-iterations", type=int, default=50)
    parser.add_argument("--mixture-regularization", type=float, default=1.0e-5)
    parser.add_argument("--mixture-init-seed", type=int, default=1234)
    parser.add_argument("--seed", type=int, default=151)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--progress-steps", type=int, default=100000)
    parser.add_argument("--point-times", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.1, 0.2, 1.0])
    parser.add_argument("--target-reference-samples", type=int, default=50000)
    parser.add_argument("--target-reference-seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--main-reference-seed", type=int, default=2026)
    parser.add_argument("--proposal-metric-samples", type=int, default=5000)
    parser.add_argument("--sample-w2-reference-samples", type=int, default=5000)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    problem = PROBLEM_REGISTRY[args.problem]()
    sampler_kwargs = {}
    if args.sampler in {"aldi", "aldi_gradient_free"}:
        sampler_kwargs = {
            "smoothing_scale": args.aldi_smoothing_scale,
            "smoothing_shift": args.aldi_smoothing_shift,
            "initialization": args.aldi_initialization,
            "initial_jitter": args.aldi_initial_jitter,
        }
    if args.sampler == "local_reflected_euler":
        sampler_kwargs = {
            "hit_tolerance": args.reflection_hit_tolerance,
            "hit_max_iterations": args.reflection_hit_max_iterations,
        }
    if args.sampler == "penalized_langevin":
        sampler_kwargs = {
            "penalty_lambda": args.penalty_lambda,
            "projection_mode": args.penalty_projection_mode,
        }
    if args.sampler == "mamla":
        sampler_kwargs = {
            "interior_eps": args.mamla_interior_eps,
            "newton_tol": args.mamla_newton_tol,
            "max_newton_iterations": args.mamla_max_newton_iterations,
            "max_backtracks": args.mamla_max_backtracks,
            "initial_jitter": args.mamla_initial_jitter,
        }
    sampler = SAMPLER_REGISTRY[args.sampler](**sampler_kwargs)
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

    run_name = args.run_name or f"{problem.name}__{sampler.name}"
    config = ExperimentConfig(output_root=args.output_root, run_name=run_name)
    config.sampler.num_particles = args.num_particles
    config.sampler.step_size = args.step_size
    config.sampler.final_time = args.final_time
    config.sampler.save_time = args.save_time
    config.sampler.seed = args.seed
    config.sampler.progress = args.progress
    config.sampler.progress_steps = args.progress_steps
    config.plotting.point_times = args.point_times
    config.proposal_eval.proposal_fit_time = args.proposal_fit_time
    config.proposal_eval.proposal_coordinate_system = args.proposal_coordinate_system
    config.proposal_eval.target_reference_samples = args.target_reference_samples
    config.proposal_eval.target_reference_seeds = args.target_reference_seeds
    config.proposal_eval.main_reference_seed = args.main_reference_seed
    config.proposal_eval.proposal_metric_samples = args.proposal_metric_samples
    config.proposal_eval.sample_w2_reference_samples = args.sample_w2_reference_samples

    if args.smoke_test:
        config.sampler.num_particles = 1200
        config.sampler.step_size = 1.0e-4
        config.sampler.final_time = 0.1
        config.sampler.save_time = 0.02
        config.sampler.progress_steps = 200
        config.plotting.point_times = [0.0, 0.02, 0.04, 0.06, 0.08, 0.1]
        config.proposal_eval.target_reference_samples = 4000
        config.proposal_eval.target_reference_seeds = [2026, 2027]
        config.proposal_eval.proposal_metric_samples = 1200
        config.proposal_eval.sample_w2_reference_samples = 1200

    run_dir = build_run_dir(config.output_root, config.run_name)
    run_sampler_stage(problem=problem, sampler=sampler, config=config, run_dir=run_dir)
    evaluate_proposals_on_saved_run(
        problem=problem,
        proposal_fitter=proposal_fitter,
        config=config,
        run_dir=run_dir,
    )
    print(run_dir)


if __name__ == "__main__":
    main()
