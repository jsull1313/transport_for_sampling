from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from transport_sampling.config import ExperimentConfig
from transport_sampling.metrics import (
    proposal_failure_estimate,
    proposal_kl_pi_to_q,
    proposal_wasserstein,
    sliced_w2,
)
from transport_sampling.plotting import (
    plot_point_cloud_convergence,
    plot_sampler_diagnostics,
    plot_proposal_metrics,
    plot_sample_wasserstein,
)
from transport_sampling.proposals.base import ProposalFitter
from transport_sampling.problems.base import Problem
from transport_sampling.samplers.base import Sampler
from transport_sampling.storage import (
    ensure_run_layout,
    save_proposal_records,
    save_reference_cache,
    save_sampler_trajectory,
    write_array_text,
    write_csv,
    write_json,
)


def time_to_num_steps(final_time: float, step_size: float) -> int:
    return max(1, int(round(final_time / step_size)))


def time_to_save_every(save_time: float, step_size: float) -> int:
    return max(1, int(round(save_time / step_size)))


def build_run_dir(output_root: Path, run_name: str) -> Path:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    return output_root / f"{run_name}__{timestamp}"


def metric_rows_to_arrays(rows: list[dict[str, float]]) -> dict[str, np.ndarray]:
    if not rows:
        return {}
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    arrays: dict[str, np.ndarray] = {}
    for key in keys:
        default_value = 0.0 if key.startswith("cost_") else np.nan
        arrays[key] = np.array([row.get(key, default_value) for row in rows], dtype=float)
    return arrays


def split_cost_metrics(values: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
    costs: dict[str, float] = {}
    diagnostics: dict[str, float] = {}
    for key, value in values.items():
        if key.startswith("cost_"):
            costs[key] = float(value)
        else:
            diagnostics[key] = float(value)
    return costs, diagnostics


def accumulate_costs(
    cumulative_costs: dict[str, float],
    step_costs: dict[str, float],
) -> None:
    for key, value in step_costs.items():
        cumulative_costs[key] = cumulative_costs.get(key, 0.0) + float(value)


def _save_steps_for_times(
    point_times: list[float], *, final_time: float, step_size: float, save_time: float
) -> list[int]:
    num_steps = time_to_num_steps(final_time, step_size)
    save_every = time_to_save_every(save_time, step_size)
    steps = {0, num_steps}
    for time_value in point_times:
        if 0.0 <= time_value <= final_time:
            steps.add(int(round(time_value / step_size)))
    for step in range(0, num_steps + 1, save_every):
        steps.add(step)
    return sorted(steps)


def run_sampler_stage(
    *,
    problem: Problem,
    sampler: Sampler,
    config: ExperimentConfig,
    run_dir: Path,
) -> dict[str, Path]:
    paths = ensure_run_layout(run_dir)
    write_json(run_dir / "experiment_config.json", config.to_dict())

    step_size = config.sampler.step_size
    num_steps = time_to_num_steps(config.sampler.final_time, step_size)
    save_steps = _save_steps_for_times(
        config.plotting.point_times,
        final_time=config.sampler.final_time,
        step_size=step_size,
        save_time=config.sampler.save_time,
    )
    save_step_set = set(save_steps)

    target_reference = problem.sample_target(
        config.proposal_eval.sample_w2_reference_samples,
        seed=config.proposal_eval.sample_w2_reference_seed,
    )
    rng = np.random.default_rng(config.sampler.seed)
    particles = sampler.initialize(problem, config.sampler.num_particles, rng=rng)
    metrics: list[dict[str, float]] = []
    snapshots_x: dict[int, np.ndarray] = {}
    storage_snapshots: dict[str, dict[int, np.ndarray]] = {}
    start_clock = time.perf_counter()
    last_progress_step = -1
    last_step_diagnostics: dict[str, float] = {}
    cumulative_costs: dict[str, float] = {}

    for step in range(num_steps + 1):
        if step in save_step_set:
            elapsed = time.perf_counter() - start_clock
            sample_w2 = sliced_w2(
                particles,
                target_reference,
                num_angles=config.proposal_eval.sample_w2_num_angles,
            )
            row = {
                "step": float(step),
                "time": float(step * step_size),
                "elapsed_sampler_seconds": float(elapsed),
                "particle_steps_completed": float(step * config.sampler.num_particles),
                "sample_sliced_w2": sample_w2,
                "event_fraction": float(np.mean(problem.event_indicator(particles))),
            }
            row.update(sampler.observe(particles, problem=problem))
            row.update(last_step_diagnostics)
            row.update(cumulative_costs)
            metrics.append(row)
            snapshots_x[step] = particles.copy()
            for key, value in problem.storage_views(particles).items():
                storage_snapshots.setdefault(key, {})[step] = value

        should_report = (
            config.sampler.progress
            and (
                step == 0
                or step == num_steps
                or step - last_progress_step >= max(1, config.sampler.progress_steps)
            )
        )
        if should_report:
            elapsed = time.perf_counter() - start_clock
            fraction_done = step / num_steps if num_steps else 1.0
            eta = (elapsed / fraction_done - elapsed) if fraction_done > 0 else float("inf")
            eta_msg = f"{eta / 60:.1f} min" if np.isfinite(eta) else "unknown"
            print(
                "[progress] "
                f"sampler={sampler.name} "
                f"step={step}/{num_steps} "
                f"t={step * step_size:.6f}/{config.sampler.final_time:.6f} "
                f"elapsed={elapsed / 60:.1f} min "
                f"eta={eta_msg}",
                flush=True,
            )
            last_progress_step = step

        if step == num_steps:
            break

        particles, step_info = sampler.step(
            particles,
            problem=problem,
            step_size=step_size,
            rng=rng,
        )
        step_costs, last_step_diagnostics = split_cost_metrics(step_info)
        accumulate_costs(cumulative_costs, step_costs)

    ordered_steps = np.array(sorted(snapshots_x), dtype=int)
    ordered_times = ordered_steps.astype(float) * step_size
    storage_arrays = {
        key: np.stack([views[int(step)] for step in ordered_steps], axis=0)
        for key, views in storage_snapshots.items()
    }
    save_sampler_trajectory(
        paths["sampler_data"] / "trajectory.npz",
        steps=ordered_steps,
        times=ordered_times,
        particles_x=np.stack([snapshots_x[int(step)] for step in ordered_steps], axis=0),
        storage_views=storage_arrays,
    )
    write_csv(paths["sampler_data"] / "sample_metrics.csv", metrics)
    sample_arrays = metric_rows_to_arrays(metrics)
    np.savez_compressed(paths["sampler_data"] / "sample_metrics.npz", **sample_arrays)
    write_array_text(paths["sampler_data"] / "sample_metrics.txt", sample_arrays)

    plot_point_cloud_convergence(
        paths["figures"] / "point_cloud_convergence.png",
        problem=problem,
        snapshots_x=snapshots_x,
        point_times=config.plotting.point_times,
        step_size=step_size,
        scatter_points=config.plotting.scatter_points,
        seed=config.sampler.seed + 17,
        bins=config.plotting.grid_bins,
    )
    plot_sample_wasserstein(
        paths["figures"] / "sample_wasserstein_convergence.png",
        times=sample_arrays["time"],
        wasserstein_values=sample_arrays["sample_sliced_w2"],
    )
    plot_sampler_diagnostics(
        paths["figures"] / "sampler_diagnostics.png",
        times=sample_arrays["time"],
        metric_arrays=sample_arrays,
    )

    write_json(
        run_dir / "sampler_stage_metadata.json",
        {
            "problem": problem.name,
            "sampler": sampler.name,
            "sampler_metadata": sampler.get_metadata(),
            "total_sampler_wall_seconds": float(time.perf_counter() - start_clock),
            "num_steps": int(num_steps),
            "num_particles": int(config.sampler.num_particles),
            "total_particle_steps": int(num_steps * config.sampler.num_particles),
            "cumulative_costs": cumulative_costs,
            "save_steps": ordered_steps.tolist(),
            "point_times": config.plotting.point_times,
            "sampler_config": config.sampler.__dict__,
        },
    )
    return paths


def evaluate_proposals_on_saved_run(
    *,
    problem: Problem,
    proposal_fitter: ProposalFitter,
    config: ExperimentConfig,
    run_dir: Path,
) -> Path:
    paths = ensure_run_layout(run_dir)
    proposal_dir = paths["proposal_root"] / proposal_fitter.name
    proposal_dir.mkdir(parents=True, exist_ok=True)

    trajectory = np.load(paths["sampler_data"] / "trajectory.npz")
    steps = trajectory["steps"].astype(int)
    times = trajectory["times"]
    particles_x = trajectory["particles_x"]

    reference_seeds = np.array(config.proposal_eval.target_reference_seeds, dtype=int)
    target_reference_samples = np.stack(
        [problem.sample_target(config.proposal_eval.target_reference_samples, seed=int(seed)) for seed in reference_seeds],
        axis=0,
    )
    save_reference_cache(
        paths["reference_data"] / "target_reference_samples.npz",
        target_reference_seeds=reference_seeds,
        target_reference_samples=target_reference_samples,
    )
    main_seed = config.proposal_eval.main_reference_seed
    main_idx = list(reference_seeds).index(main_seed)
    main_reference = target_reference_samples[main_idx]
    proposal_metric_reference = main_reference[: config.proposal_eval.proposal_metric_samples]

    fit_every = time_to_save_every(
        config.proposal_eval.proposal_fit_time, config.sampler.step_size
    )
    fit_mask = np.array([step % fit_every == 0 or step == steps[-1] for step in steps], dtype=bool)
    fit_steps = steps[fit_mask]
    fit_times = times[fit_mask]
    fit_particles = particles_x[fit_mask]

    proposal_records = []
    metrics: list[dict[str, float]] = []
    proposal_stage_start = time.perf_counter()
    cumulative_fit_seconds = 0.0
    cumulative_metric_seconds = 0.0
    for idx, (step, time_value, particles) in enumerate(zip(fit_steps, fit_times, fit_particles)):
        fit_start = time.perf_counter()
        proposal = proposal_fitter.fit(particles, problem=problem)
        fit_seconds = time.perf_counter() - fit_start
        cumulative_fit_seconds += fit_seconds
        proposal_records.append(proposal.to_record())

        proposal_seed = config.proposal_eval.proposal_metric_seed + idx
        metric_start = time.perf_counter()
        proposal_kl = proposal_kl_pi_to_q(
            proposal=proposal,
            problem=problem,
            reference_target_samples=main_reference,
        )
        proposal_w2 = proposal_wasserstein(
            proposal=proposal,
            reference_target_samples=proposal_metric_reference,
            num_samples=config.proposal_eval.proposal_metric_samples,
            seed=proposal_seed,
            num_angles=config.proposal_eval.proposal_w2_num_angles,
        )
        pf_estimate, pf_abs_error, pf_rel_error, pf_ess = proposal_failure_estimate(
            proposal=proposal,
            problem=problem,
            num_samples=config.proposal_eval.proposal_metric_samples,
            seed=proposal_seed + 5000,
        )
        metric_seconds = time.perf_counter() - metric_start
        cumulative_metric_seconds += metric_seconds
        metrics.append(
            {
                "step": float(step),
                "time": float(time_value),
                "elapsed_proposal_stage_seconds": float(time.perf_counter() - proposal_stage_start),
                "proposal_fit_seconds": float(fit_seconds),
                "proposal_metric_seconds": float(metric_seconds),
                "cumulative_proposal_fit_seconds": float(cumulative_fit_seconds),
                "cumulative_proposal_metric_seconds": float(cumulative_metric_seconds),
                "cost_proposal_fit_particles": float(len(particles)),
                "cost_kl_reference_samples": float(len(main_reference)),
                "cost_proposal_samples_for_w2": float(config.proposal_eval.proposal_metric_samples),
                "cost_proposal_samples_for_pf": float(config.proposal_eval.proposal_metric_samples),
                "proposal_kl_pi_to_q": proposal_kl,
                "proposal_sliced_w2": proposal_w2,
                "proposal_pf_estimate": pf_estimate,
                "proposal_pf_abs_error": pf_abs_error,
                "proposal_pf_rel_error": pf_rel_error,
                "proposal_pf_ess": pf_ess,
            }
        )

    save_proposal_records(
        proposal_dir,
        times=fit_times,
        steps=fit_steps,
        records=proposal_records,
    )
    write_csv(proposal_dir / "proposal_metrics.csv", metrics)
    metric_arrays = metric_rows_to_arrays(metrics)
    np.savez_compressed(proposal_dir / "proposal_metrics.npz", **metric_arrays)
    write_array_text(proposal_dir / "proposal_metrics.txt", metric_arrays)
    plot_proposal_metrics(
        proposal_dir / "proposal_metrics_convergence.png",
        times=fit_times,
        proposal_kl=metric_arrays["proposal_kl_pi_to_q"],
        proposal_w2=metric_arrays["proposal_sliced_w2"],
        proposal_pf_error=metric_arrays["proposal_pf_abs_error"],
    )
    write_json(
        proposal_dir / "proposal_eval_metadata.json",
        {
            "proposal_name": proposal_fitter.name,
            "proposal_coordinate_system": getattr(proposal_fitter, "coordinate_system", "state"),
            "proposal_metadata": proposal_fitter.get_metadata(),
            "target_reference_seeds": reference_seeds.tolist(),
            "main_reference_seed": main_seed,
            "fit_steps": fit_steps.tolist(),
            "fit_times": fit_times.tolist(),
            "num_fit_times": int(len(fit_times)),
            "total_proposal_stage_seconds": float(time.perf_counter() - proposal_stage_start),
            "proposal_eval_config": config.proposal_eval.__dict__,
        },
    )
    return proposal_dir
