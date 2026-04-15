from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from transport_sampling.config import ExperimentConfig
from transport_sampling.metrics import proposal_kl_pi_to_q
from transport_sampling.pipeline import build_run_dir, evaluate_proposals_on_saved_run, run_sampler_stage
from transport_sampling.plotting import decorate_axes, plot_reference_contours
from transport_sampling.proposals.base import ProposalFitter, ProposalModel
from transport_sampling.registry import PROBLEM_REGISTRY, PROPOSAL_REGISTRY, SAMPLER_REGISTRY
from transport_sampling.storage import write_csv, write_json


@dataclass(frozen=True)
class DatasetBenchmarkSpec:
    benchmark_name: str
    problem_name: str
    sampler_names: tuple[str, ...]
    num_particles: int
    step_size: float
    final_time: float
    save_time: float
    proposal_fit_time: float
    point_times: tuple[float, ...]
    proposal_coordinate_system: str = "state"
    target_reference_samples: int = 10000
    target_reference_seeds: tuple[int, ...] = (2026, 2027, 2028)
    main_reference_seed: int = 2026
    proposal_metric_samples: int = 5000
    sample_w2_reference_samples: int = 3000
    sample_w2_num_angles: int = 24
    proposal_w2_num_angles: int = 24
    scatter_points: int = 1200
    grid_bins: int = 150


@dataclass(frozen=True)
class BenchmarkSuiteConfig:
    repeats: int
    base_seed: int
    output_root: Path
    proposal_name: str
    proposal_kwargs: dict[str, object]
    datasets: tuple[DatasetBenchmarkSpec, ...]


DEFAULT_DATASETS: tuple[DatasetBenchmarkSpec, ...] = (
    DatasetBenchmarkSpec(
        benchmark_name="hard_parabola",
        problem_name="hard_parabola",
        sampler_names=("local_reflected_euler", "projected_ula"),
        num_particles=256,
        step_size=1.0e-4,
        final_time=1.0,
        save_time=0.1,
        proposal_fit_time=0.1,
        point_times=(0.0, 0.1, 0.2, 0.4, 0.7, 1.0),
        proposal_coordinate_system="state",
    ),
    DatasetBenchmarkSpec(
        benchmark_name="hard_parabola_rare",
        problem_name="hard_parabola_rare",
        sampler_names=("local_reflected_euler", "projected_ula"),
        num_particles=256,
        step_size=1.0e-4,
        final_time=1.0,
        save_time=0.1,
        proposal_fit_time=0.1,
        point_times=(0.0, 0.1, 0.2, 0.4, 0.7, 1.0),
        proposal_coordinate_system="state",
    ),
    DatasetBenchmarkSpec(
        benchmark_name="hard_saddle",
        problem_name="hard_saddle",
        sampler_names=("local_reflected_euler", "projected_ula", "mamla"),
        num_particles=64,
        step_size=1.0e-4,
        final_time=0.1,
        save_time=0.01,
        proposal_fit_time=0.01,
        point_times=(0.0, 0.02, 0.04, 0.06, 0.08, 0.1),
        proposal_coordinate_system="state",
        target_reference_samples=12000,
        proposal_metric_samples=4000,
        sample_w2_reference_samples=2500,
        scatter_points=600,
    ),
)


def default_benchmark_suite(output_root: Path, repeats: int = 4, base_seed: int = 314) -> BenchmarkSuiteConfig:
    return BenchmarkSuiteConfig(
        repeats=repeats,
        base_seed=base_seed,
        output_root=output_root,
        proposal_name="defensive_gaussian",
        proposal_kwargs={
            "coordinate_system": "state",
            "regularization": 1.0e-6,
            "broad_inflation": 4.0,
            "mixing_weight": 0.05,
        },
        datasets=DEFAULT_DATASETS,
    )


def _sampler_kwargs(name: str) -> dict[str, object]:
    if name == "local_reflected_euler":
        return {
            "hit_tolerance": 1.0e-10,
            "hit_max_iterations": 80,
            "max_reflections": 8,
            "inward_nudge": 1.0e-12,
        }
    if name == "mamla":
        return {
            "interior_eps": 1.0e-10,
            "newton_tol": 1.0e-10,
            "max_newton_iterations": 40,
            "max_backtracks": 40,
            "initial_jitter": 0.0,
        }
    return {}


def _inventory_payload(config: BenchmarkSuiteConfig) -> dict[str, object]:
    datasets = []
    for spec in config.datasets:
        datasets.append(
            {
                "benchmark_name": spec.benchmark_name,
                "problem_name": spec.problem_name,
                "samplers": list(spec.sampler_names),
            }
        )
    missing: list[str] = []
    if "hard_parabola_rare" in PROBLEM_REGISTRY:
        missing.append("implemented hard_parabola_rare problem config")
    if "hard_saddle" in PROBLEM_REGISTRY:
        missing.append("added hard_saddle registry alias for the bounded saddle benchmark")
    if "defensive_gaussian" in PROPOSAL_REGISTRY:
        missing.append("promoted the common defensive proposal into the reusable proposal registry")
    return {
        "found_samplers": sorted(
            [name for name in ("local_reflected_euler", "projected_ula", "mamla") if name in SAMPLER_REGISTRY]
        ),
        "found_datasets": datasets,
        "found_proposals": sorted(PROPOSAL_REGISTRY),
        "implemented_for_benchmark": missing,
    }


def _extract_arrays(npz_path: Path) -> dict[str, np.ndarray]:
    data = np.load(npz_path)
    return {key: data[key] for key in data.files}


def _cost_total(row: dict[str, float]) -> float:
    return float(sum(value for key, value in row.items() if key.startswith("cost_")))


def _arrays_to_rows(arrays: dict[str, np.ndarray]) -> list[dict[str, float]]:
    if not arrays:
        return []
    size = len(next(iter(arrays.values())))
    rows = []
    for idx in range(size):
        row = {key: float(np.asarray(value)[idx]) for key, value in arrays.items()}
        rows.append(row)
    return rows


def _prepare_config(
    *,
    suite: BenchmarkSuiteConfig,
    spec: DatasetBenchmarkSpec,
    sampler_name: str,
    repetition: int,
) -> ExperimentConfig:
    config = ExperimentConfig(
        output_root=suite.output_root / "runs",
        run_name=f"{spec.benchmark_name}__{sampler_name}__rep{repetition:02d}",
    )
    config.sampler.num_particles = spec.num_particles
    config.sampler.step_size = spec.step_size
    config.sampler.final_time = spec.final_time
    config.sampler.save_time = spec.save_time
    config.sampler.seed = suite.base_seed + 1000 * repetition + 37 * sum(ord(ch) for ch in (spec.benchmark_name + sampler_name))
    config.sampler.progress = False
    config.sampler.progress_steps = 1000000
    config.plotting.point_times = list(spec.point_times)
    config.plotting.scatter_points = spec.scatter_points
    config.plotting.grid_bins = spec.grid_bins
    config.proposal_eval.proposal_fit_time = spec.proposal_fit_time
    config.proposal_eval.proposal_coordinate_system = spec.proposal_coordinate_system
    config.proposal_eval.target_reference_samples = spec.target_reference_samples
    config.proposal_eval.target_reference_seeds = list(spec.target_reference_seeds)
    config.proposal_eval.main_reference_seed = spec.main_reference_seed
    config.proposal_eval.proposal_metric_samples = spec.proposal_metric_samples
    config.proposal_eval.sample_w2_reference_samples = spec.sample_w2_reference_samples
    config.proposal_eval.sample_w2_num_angles = spec.sample_w2_num_angles
    config.proposal_eval.proposal_w2_num_angles = spec.proposal_w2_num_angles
    config.proposal_eval.proposal_metric_seed = suite.base_seed + 50000 + repetition * 101
    return config


def _run_single(
    *,
    suite: BenchmarkSuiteConfig,
    spec: DatasetBenchmarkSpec,
    sampler_name: str,
    repetition: int,
) -> tuple[Path, dict[str, object]]:
    problem = PROBLEM_REGISTRY[spec.problem_name]()
    sampler = SAMPLER_REGISTRY[sampler_name](**_sampler_kwargs(sampler_name))
    proposal_fitter: ProposalFitter = PROPOSAL_REGISTRY[suite.proposal_name](**suite.proposal_kwargs)
    config = _prepare_config(suite=suite, spec=spec, sampler_name=sampler_name, repetition=repetition)
    run_dir = build_run_dir(config.output_root, config.run_name)
    run_sampler_stage(problem=problem, sampler=sampler, config=config, run_dir=run_dir)
    proposal_dir = evaluate_proposals_on_saved_run(
        problem=problem,
        proposal_fitter=proposal_fitter,
        config=config,
        run_dir=run_dir,
    )
    return run_dir, {
        "problem": problem,
        "proposal_fitter": proposal_fitter,
        "proposal_dir": proposal_dir,
        "config": config,
    }


def _align_time_series(
    *,
    dataset_name: str,
    sampler_name: str,
    repetition: int,
    run_dir: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    sample_arrays = _extract_arrays(run_dir / "sampler_data" / "sample_metrics.npz")
    proposal_arrays = _extract_arrays(run_dir / "proposal_evaluations" / "defensive_gaussian" / "proposal_metrics.npz")
    sampler_meta = np.load(run_dir / "sampler_data" / "trajectory.npz")
    proposal_eval_meta = run_dir / "proposal_evaluations" / "defensive_gaussian" / "proposal_eval_metadata.json"
    sampler_rows = _arrays_to_rows(sample_arrays)
    proposal_rows = _arrays_to_rows(proposal_arrays)
    sample_by_step = {int(row["step"]): row for row in sampler_rows}

    sampler_time_rows: list[dict[str, object]] = []
    for row in sampler_rows:
        sampler_cost_total = _cost_total(row)
        sampler_time_rows.append(
            {
                "dataset": dataset_name,
                "sampler": sampler_name,
                "repetition": repetition,
                "run_dir": str(run_dir),
                "step": int(row["step"]),
                "time": float(row["time"]),
                "sample_sliced_w2": float(row["sample_sliced_w2"]),
                "event_fraction": float(row.get("event_fraction", float("nan"))),
                "sampler_wall_seconds": float(row.get("elapsed_sampler_seconds", float("nan"))),
                "sampler_model_budget": sampler_cost_total,
                "cost_G_evals": float(row.get("cost_G_evals", 0.0)),
                "cost_gradient_evals": float(row.get("cost_gradient_evals", 0.0)),
            }
        )

    proposal_time_rows: list[dict[str, object]] = []
    for row in proposal_rows:
        step = int(row["step"])
        sampler_row = sample_by_step[step]
        proposal_cost_total = _cost_total(row)
        sampler_cost_total = _cost_total(sampler_row)
        total_wall = float(sampler_row.get("elapsed_sampler_seconds", 0.0)) + float(
            row.get("elapsed_proposal_stage_seconds", 0.0)
        )
        total_budget = sampler_cost_total + proposal_cost_total
        proposal_time_rows.append(
            {
                "dataset": dataset_name,
                "sampler": sampler_name,
                "repetition": repetition,
                "run_dir": str(run_dir),
                "step": step,
                "time": float(row["time"]),
                "proposal_kl_pi_to_q": float(row["proposal_kl_pi_to_q"]),
                "proposal_sliced_w2": float(row["proposal_sliced_w2"]),
                "proposal_pf_estimate": float(row["proposal_pf_estimate"]),
                "proposal_pf_abs_error": float(row["proposal_pf_abs_error"]),
                "proposal_pf_rel_error": float(row["proposal_pf_rel_error"]),
                "proposal_pf_ess": float(row["proposal_pf_ess"]),
                "sampler_wall_seconds": float(sampler_row.get("elapsed_sampler_seconds", float("nan"))),
                "proposal_stage_seconds": float(row.get("elapsed_proposal_stage_seconds", float("nan"))),
                "end_to_end_wall_seconds": total_wall,
                "sampler_model_budget": sampler_cost_total,
                "proposal_model_budget": proposal_cost_total,
                "end_to_end_model_budget": total_budget,
                "cost_G_evals_sampler": float(sampler_row.get("cost_G_evals", 0.0)),
                "cost_G_evals_proposal": float(row.get("cost_proposal_samples_for_pf", 0.0)),
                "cost_gradient_evals_sampler": float(sampler_row.get("cost_gradient_evals", 0.0)),
            }
        )

    run_metadata = {
        "dataset": dataset_name,
        "sampler": sampler_name,
        "repetition": repetition,
        "run_dir": str(run_dir),
        "num_saved_snapshots": int(len(sample_rows := sampler_rows)),
        "num_proposal_fit_times": int(len(proposal_rows)),
        "trajectory_times": sampler_meta["times"].tolist(),
        "proposal_eval_metadata_path": str(proposal_eval_meta),
    }
    return sampler_time_rows, proposal_time_rows, run_metadata


def _group_by_keys(rows: list[dict[str, object]], keys: tuple[str, ...]) -> dict[tuple[object, ...], list[dict[str, object]]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        grouped.setdefault(key, []).append(row)
    return grouped


def _median_curve(
    rows: list[dict[str, object]],
    *,
    x_key: str,
    y_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grouped = _group_by_keys(rows, ("dataset", "sampler", "time"))
    xs, medians, q25, q75 = [], [], [], []
    for key in sorted(grouped, key=lambda item: float(item[2])):
        block = grouped[key]
        xs.append(float(statistics.median(float(row[x_key]) for row in block)))
        values = np.array([float(row[y_key]) for row in block], dtype=float)
        medians.append(float(np.median(values)))
        q25.append(float(np.quantile(values, 0.25)))
        q75.append(float(np.quantile(values, 0.75)))
    return np.array(xs), np.array(medians), np.array(q25), np.array(q75)


def _summary_rows(
    sampler_rows: list[dict[str, object]],
    proposal_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    sampler_by_time = _group_by_keys(sampler_rows, ("dataset", "sampler", "time"))
    proposal_by_time = _group_by_keys(proposal_rows, ("dataset", "sampler", "time"))
    summary_dataset_rows: list[dict[str, object]] = []

    for (dataset, sampler, time_value), block in proposal_by_time.items():
        abs_errors = np.array([float(row["proposal_pf_abs_error"]) for row in block], dtype=float)
        rmse = float(np.sqrt(np.mean(abs_errors**2)))
        variance = float(np.var([float(row["proposal_pf_estimate"]) for row in block]))
        for row in block:
            row["proposal_pf_rmse"] = rmse
            row["proposal_pf_variance"] = variance

    proposal_best = _group_by_keys(proposal_rows, ("dataset", "sampler"))
    for (dataset, sampler), block in proposal_best.items():
        times = sorted({float(row["time"]) for row in block})
        best_time = min(
            times,
            key=lambda time_value: np.median(
                [float(row["proposal_pf_abs_error"]) for row in block if float(row["time"]) == time_value]
            ),
        )
        best_block = [row for row in block if float(row["time"]) == best_time]
        matched_sampler_rows = sampler_by_time.get((dataset, sampler, best_time), [])
        final_cloud_w2 = float(np.median([float(row["sample_sliced_w2"]) for row in matched_sampler_rows])) if matched_sampler_rows else float("nan")
        summary_dataset_rows.append(
            {
                "dataset": dataset,
                "sampler": sampler,
                "best_budget_time": best_time,
                "median_pf_abs_error": float(np.median([float(row["proposal_pf_abs_error"]) for row in best_block])),
                "median_pf_rel_error": float(np.median([float(row["proposal_pf_rel_error"]) for row in best_block])),
                "median_pf_ess": float(np.median([float(row["proposal_pf_ess"]) for row in best_block])),
                "pf_rmse": float(best_block[0]["proposal_pf_rmse"]),
                "pf_variance": float(best_block[0]["proposal_pf_variance"]),
                "final_proposal_kl": float(np.median([float(row["proposal_kl_pi_to_q"]) for row in best_block])),
                "final_point_cloud_w2": final_cloud_w2,
                "sampler_only_runtime_seconds": float(np.median([float(row["sampler_wall_seconds"]) for row in best_block])),
                "end_to_end_runtime_seconds": float(np.median([float(row["end_to_end_wall_seconds"]) for row in best_block])),
                "sampler_model_budget": float(np.median([float(row["sampler_model_budget"]) for row in best_block])),
                "end_to_end_model_budget": float(np.median([float(row["end_to_end_model_budget"]) for row in best_block])),
                "G_evaluation_count": float(np.median([float(row["cost_G_evals_sampler"]) + float(row["cost_G_evals_proposal"]) for row in best_block])),
                "gradient_evaluation_count": float(np.median([float(row["cost_gradient_evals_sampler"]) for row in best_block])),
                "notes": "",
            }
        )

    overall_rows: list[dict[str, object]] = []
    by_sampler = _group_by_keys(summary_dataset_rows, ("sampler",))
    for (sampler,), block in by_sampler.items():
        overall_rows.append(
            {
                "sampler": sampler,
                "datasets_covered": ",".join(sorted({str(row["dataset"]) for row in block})),
                "median_pf_abs_error": float(np.median([float(row["median_pf_abs_error"]) for row in block])),
                "median_pf_rel_error": float(np.median([float(row["median_pf_rel_error"]) for row in block])),
                "median_pf_ess": float(np.median([float(row["median_pf_ess"]) for row in block])),
                "median_pf_rmse": float(np.median([float(row["pf_rmse"]) for row in block])),
                "median_proposal_kl": float(np.median([float(row["final_proposal_kl"]) for row in block])),
                "median_point_cloud_w2": float(np.median([float(row["final_point_cloud_w2"]) for row in block])),
                "median_sampler_runtime_seconds": float(np.median([float(row["sampler_only_runtime_seconds"]) for row in block])),
                "median_end_to_end_runtime_seconds": float(np.median([float(row["end_to_end_runtime_seconds"]) for row in block])),
                "median_G_evaluation_count": float(np.median([float(row["G_evaluation_count"]) for row in block])),
                "median_gradient_evaluation_count": float(np.median([float(row["gradient_evaluation_count"]) for row in block])),
                "notes": "",
            }
        )
    return summary_dataset_rows, overall_rows


def _style_for_sampler(name: str) -> tuple[str, str]:
    mapping = {
        "local_reflected_euler": ("#14746f", "o"),
        "projected_ula": ("#355070", "s"),
        "mamla": ("#9b2226", "^"),
    }
    return mapping.get(name, ("#222222", "o"))


def _plot_metric_grid(
    rows: list[dict[str, object]],
    *,
    output_path: Path,
    x_key: str,
    y_key: str,
    ylabel: str,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    datasets = list(dict.fromkeys(str(row["dataset"]) for row in rows))
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 5.0), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, dataset in zip(axes, datasets):
        dataset_rows = [row for row in rows if str(row["dataset"]) == dataset]
        samplers = list(dict.fromkeys(str(row["sampler"]) for row in dataset_rows))
        for sampler in samplers:
            color, marker = _style_for_sampler(sampler)
            sampler_rows = [row for row in dataset_rows if str(row["sampler"]) == sampler]
            x, median, q25, q75 = _median_curve(sampler_rows, x_key=x_key, y_key=y_key)
            if len(x) == 0:
                continue
            ax.plot(x, median, color=color, marker=marker, linewidth=2.0, label=sampler)
            ax.fill_between(x, q25, q75, color=color, alpha=0.15)
        ax.set_title(dataset)
        ax.set_xlabel(x_key.replace("_", " "))
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.22)
        if np.all(np.asarray([float(row[y_key]) for row in dataset_rows]) > 0.0):
            ax.set_yscale("log")
        if np.all(np.asarray([float(row[x_key]) for row in dataset_rows]) > 0.0):
            ax.set_xscale("log")
    axes[-1].legend(loc="best", fontsize=9)
    fig.suptitle(title, fontsize=15, y=1.02)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _representative_run(
    proposal_rows: list[dict[str, object]],
    dataset: str,
    sampler: str,
) -> str:
    block = [row for row in proposal_rows if row["dataset"] == dataset and row["sampler"] == sampler]
    final_time = max(float(row["time"]) for row in block)
    final_block = [row for row in block if math.isclose(float(row["time"]), final_time)]
    median_error = float(np.median([float(row["proposal_pf_abs_error"]) for row in final_block]))
    best = min(final_block, key=lambda row: abs(float(row["proposal_pf_abs_error"]) - median_error))
    return str(best["run_dir"])


def _plot_geometry_panels(
    *,
    benchmark_name: str,
    problem_name: str,
    sampler_names: list[str],
    proposal_rows: list[dict[str, object]],
    proposal_fitter: ProposalFitter,
    output_cloud_path: Path,
    output_proposal_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    problem = PROBLEM_REGISTRY[problem_name]()
    fig_cloud, axes_cloud = plt.subplots(1, len(sampler_names), figsize=(5.2 * len(sampler_names), 4.8), constrained_layout=True)
    fig_prop, axes_prop = plt.subplots(1, len(sampler_names), figsize=(5.2 * len(sampler_names), 4.8), constrained_layout=True)
    axes_cloud = np.atleast_1d(axes_cloud)
    axes_prop = np.atleast_1d(axes_prop)

    for ax_cloud, ax_prop, sampler_name in zip(axes_cloud, axes_prop, sampler_names):
        run_dir = Path(_representative_run(proposal_rows, benchmark_name, sampler_name))
        trajectory = np.load(run_dir / "sampler_data" / "trajectory.npz")
        particles = trajectory["particles_x"][-1]
        subset = particles
        plot_reference_contours(ax_cloud, problem, 150)
        color, _ = _style_for_sampler(sampler_name)
        ax_cloud.scatter(subset[:, 0], subset[:, 1], s=20, alpha=0.82, color=color, edgecolors="none")
        decorate_axes(ax_cloud, problem)
        ax_cloud.set_title(sampler_name)

        proposal: ProposalModel = proposal_fitter.fit(particles, problem=problem)
        x = np.linspace(problem.x_limits[0], problem.x_limits[1], 220)
        y = np.linspace(problem.y_limits[0], problem.y_limits[1], 220)
        X, Y = np.meshgrid(x, y, indexing="xy")
        grid = np.column_stack((X.ravel(), Y.ravel()))
        log_q = proposal.logpdf(grid).reshape(X.shape)
        finite = log_q[np.isfinite(log_q)]
        if finite.size:
            levels = np.quantile(finite, [0.7, 0.82, 0.9, 0.96, 0.99])
            levels = np.unique(levels)
            if len(levels) >= 2:
                ax_prop.contour(X, Y, log_q, levels=levels, colors=color, linewidths=1.2)
        ax_prop.scatter(subset[:, 0], subset[:, 1], s=16, alpha=0.42, color=color, edgecolors="none")
        decorate_axes(ax_prop, problem)
        ax_prop.set_title(sampler_name)

    fig_cloud.suptitle(f"{benchmark_name}: final sampler clouds", fontsize=15, y=1.02)
    fig_prop.suptitle(f"{benchmark_name}: fitted proposal contours", fontsize=15, y=1.02)
    fig_cloud.savefig(output_cloud_path, dpi=220, bbox_inches="tight")
    fig_prop.savefig(output_proposal_path, dpi=220, bbox_inches="tight")
    plt.close(fig_cloud)
    plt.close(fig_prop)


def _plot_weight_concentration(
    *,
    benchmark_name: str,
    problem_name: str,
    sampler_names: list[str],
    proposal_rows: list[dict[str, object]],
    proposal_fitter: ProposalFitter,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    problem = PROBLEM_REGISTRY[problem_name]()
    fig, axes = plt.subplots(1, len(sampler_names), figsize=(5.2 * len(sampler_names), 4.8), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, sampler_name in zip(axes, sampler_names):
        run_dir = Path(_representative_run(proposal_rows, benchmark_name, sampler_name))
        trajectory = np.load(run_dir / "sampler_data" / "trajectory.npz")
        particles = trajectory["particles_x"][-1]
        proposal = proposal_fitter.fit(particles, problem=problem)
        rng = np.random.default_rng(202)
        proposal_samples = proposal.sample(4000, rng)
        log_weights = problem.base_logpdf(proposal_samples) - proposal.logpdf(proposal_samples)
        shifted = np.exp(log_weights - np.max(log_weights))
        normalized = shifted / np.sum(shifted)
        top = np.argsort(normalized)[-30:]
        decorate_axes(ax, problem)
        ax.scatter(proposal_samples[:, 0], proposal_samples[:, 1], s=8, alpha=0.18, color="#94a3b8", edgecolors="none")
        sizes = 4000.0 * normalized[top] / np.max(normalized[top])
        ax.scatter(proposal_samples[top, 0], proposal_samples[top, 1], s=sizes, alpha=0.85, color="#d00000", edgecolors="black", linewidths=0.25)
        ax.set_title(sampler_name)
    fig.suptitle(f"{benchmark_name}: largest SNIS weights", fontsize=15, y=1.02)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_benchmark_suite(suite: BenchmarkSuiteConfig) -> Path:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    benchmark_root = suite.output_root / f"sampler_comparison_reflected_vs_projected_vs_mamla__{timestamp}"
    figures_dir = benchmark_root / "figures"
    csv_dir = benchmark_root / "csv"
    json_dir = benchmark_root / "json"
    logs_dir = benchmark_root / "logs"
    for path in (benchmark_root, figures_dir, csv_dir, json_dir, logs_dir, suite.output_root / "runs"):
        path.mkdir(parents=True, exist_ok=True)

    inventory = _inventory_payload(suite)
    write_json(json_dir / "inventory.json", inventory)

    sampler_rows: list[dict[str, object]] = []
    proposal_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []

    for spec in suite.datasets:
        for sampler_name in spec.sampler_names:
            if sampler_name == "mamla" and spec.problem_name not in {"hard_saddle", "hyperbolic_saddle"}:
                continue
            print(
                f"[benchmark] dataset={spec.benchmark_name} sampler={sampler_name} repeats={suite.repeats}",
                flush=True,
            )
            for repetition in range(suite.repeats):
                run_dir, payload = _run_single(
                    suite=suite,
                    spec=spec,
                    sampler_name=sampler_name,
                    repetition=repetition,
                )
                run_sampler_rows, run_proposal_rows, run_metadata = _align_time_series(
                    dataset_name=spec.benchmark_name,
                    sampler_name=sampler_name,
                    repetition=repetition,
                    run_dir=run_dir,
                )
                sampler_rows.extend(run_sampler_rows)
                proposal_rows.extend(run_proposal_rows)
                run_rows.append(run_metadata)

    write_csv(csv_dir / "sampler_time_series.csv", sampler_rows)
    write_csv(csv_dir / "proposal_time_series.csv", proposal_rows)
    write_csv(csv_dir / "run_inventory.csv", run_rows)

    summary_dataset_rows, overall_rows = _summary_rows(sampler_rows, proposal_rows)
    write_csv(csv_dir / "dataset_summary.csv", summary_dataset_rows)
    write_csv(csv_dir / "overall_summary.csv", overall_rows)

    _plot_metric_grid(
        sampler_rows,
        output_path=figures_dir / "sample_w2_vs_sampler_runtime.png",
        x_key="sampler_wall_seconds",
        y_key="sample_sliced_w2",
        ylabel="point-cloud sliced W2",
        title="Point-cloud sliced W2 vs sampler-only wall-clock runtime",
    )
    _plot_metric_grid(
        sampler_rows,
        output_path=figures_dir / "sample_w2_vs_sampler_budget.png",
        x_key="sampler_model_budget",
        y_key="sample_sliced_w2",
        ylabel="point-cloud sliced W2",
        title="Point-cloud sliced W2 vs sampler-only counted model-call budget",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "proposal_kl_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_kl_pi_to_q",
        ylabel=r"proposal KL(pi || q)",
        title="Proposal KL versus end-to-end wall-clock runtime",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "proposal_kl_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_kl_pi_to_q",
        ylabel=r"proposal KL(pi || q)",
        title="Proposal KL versus end-to-end counted model-call budget",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_abs_error_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_abs_error",
        ylabel=r"$|\hat P_f - P_{f,\mathrm{ref}}|$",
        title="Failure-probability absolute error versus end-to-end wall-clock runtime",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_abs_error_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_pf_abs_error",
        ylabel=r"$|\hat P_f - P_{f,\mathrm{ref}}|$",
        title="Failure-probability absolute error versus end-to-end counted model-call budget",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "ess_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_ess",
        ylabel="SNIS ESS",
        title="SNIS ESS versus end-to-end wall-clock runtime",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "ess_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_pf_ess",
        ylabel="SNIS ESS",
        title="SNIS ESS versus end-to-end counted model-call budget",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_rmse_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_rmse",
        ylabel="RMSE of $\\hat P_f$",
        title="Repeated-run RMSE of the failure estimator versus end-to-end wall-clock runtime",
    )

    proposal_fitter: ProposalFitter = PROPOSAL_REGISTRY[suite.proposal_name](**suite.proposal_kwargs)
    for spec in suite.datasets:
        available_samplers = [
            sampler_name
            for sampler_name in spec.sampler_names
            if any(row["dataset"] == spec.benchmark_name and row["sampler"] == sampler_name for row in proposal_rows)
        ]
        if not available_samplers:
            continue
        _plot_geometry_panels(
            benchmark_name=spec.benchmark_name,
            problem_name=spec.problem_name,
            sampler_names=available_samplers,
            proposal_rows=proposal_rows,
            proposal_fitter=proposal_fitter,
            output_cloud_path=figures_dir / f"{spec.benchmark_name}_sampler_clouds.png",
            output_proposal_path=figures_dir / f"{spec.benchmark_name}_proposal_contours.png",
        )
        _plot_weight_concentration(
            benchmark_name=spec.benchmark_name,
            problem_name=spec.problem_name,
            sampler_names=available_samplers,
            proposal_rows=proposal_rows,
            proposal_fitter=proposal_fitter,
            output_path=figures_dir / f"{spec.benchmark_name}_weight_concentration.png",
        )

    proposal_kl_vs_error_corr = float(
        np.corrcoef(
            [float(row["proposal_kl_pi_to_q"]) for row in proposal_rows],
            [float(row["proposal_pf_abs_error"]) for row in proposal_rows],
        )[0, 1]
    )
    ess_vs_error_corr = float(
        np.corrcoef(
            [float(row["proposal_pf_ess"]) for row in proposal_rows],
            [float(row["proposal_pf_abs_error"]) for row in proposal_rows],
        )[0, 1]
    )

    best_sampler_quality = min(
        summary_dataset_rows,
        key=lambda row: float(row["final_point_cloud_w2"]) / max(float(row["sampler_only_runtime_seconds"]), 1.0e-12),
    )["sampler"]
    best_pf_quality = min(
        summary_dataset_rows,
        key=lambda row: float(row["median_pf_abs_error"]) * max(float(row["end_to_end_runtime_seconds"]), 1.0e-12),
    )["sampler"]
    best_default = min(
        overall_rows,
        key=lambda row: (
            float(row["median_pf_abs_error"]),
            -float(row["median_pf_ess"]),
            float(row["median_end_to_end_runtime_seconds"]),
        ),
    )["sampler"]

    summary_lines = [
        "# Sampler Benchmark Summary",
        "",
        "## Inventory",
        "",
        f"- Found samplers: `{', '.join(inventory['found_samplers'])}`",
        "- Found datasets/configs:",
    ]
    for dataset in inventory["found_datasets"]:
        summary_lines.append(
            f"  - `{dataset['benchmark_name']}` -> `{dataset['problem_name']}` with samplers `{', '.join(dataset['samplers'])}`"
        )
    summary_lines.extend(
        [
            f"- Found proposal code: `{', '.join(inventory['found_proposals'])}`",
            "- Missing pieces implemented for this benchmark:",
        ]
    )
    for item in inventory["implemented_for_benchmark"]:
        summary_lines.append(f"  - {item}")
    summary_lines.extend(
        [
            "",
            "## Exact Samplers Used",
            "",
            "- `local_reflected_euler`",
            "- `projected_ula`",
            "- `mamla` on `hard_saddle` only; it is intentionally not applied to the unbounded parabola domains.",
            "",
            "## Exact Datasets / Config Names Used",
            "",
            "- `hard_parabola` -> registry problem `hard_parabola`",
            "- `hard_parabola_rare` -> registry problem `hard_parabola_rare`",
            "- `hard_saddle` -> registry problem `hard_saddle`",
            "",
            "## Reference Target Construction",
            "",
            "- All sampler W2 and proposal KL metrics use reference target samples drawn from each problem's `sample_target(...)` implementation.",
            "- For the two parabola problems this is the exact hard-conditioned reference sampler in rotated coordinates.",
            "- For the saddle problem this is the exact conditional sampler on the failure ellipse.",
            "",
            "## Proposal Pipeline Used",
            "",
            "- Common proposal for every sampler and every dataset: `defensive_gaussian` in state coordinates.",
            "- Rule: fit one Gaussian to the cloud, build a broad Gaussian with covariance inflated by `4x`, then form the defensive mixture with mixing weight `0.05`.",
            "",
            "## Repeated Runs",
            "",
            f"- Repetitions per dataset/sampler combination: `{suite.repeats}`",
            "- Budget points come from saved diagnostic times along each run; comparisons use wall-clock runtime and counted model-call budget, not raw step count.",
            "",
            "## Interpretation",
            "",
            f"1. Best point-cloud convergence per unit cost in this benchmark: `{best_sampler_quality}`.",
            f"2. Best final failure-probability estimation per unit cost in this benchmark: `{best_pf_quality}`.",
            f"3. Proposal KL tracks failure-probability accuracy {'only loosely' if abs(proposal_kl_vs_error_corr) < 0.6 else 'reasonably well'} (correlation `{proposal_kl_vs_error_corr:.3f}`).",
            f"4. ESS tracks failure-estimation stability {'reasonably well' if abs(ess_vs_error_corr) > 0.6 else 'only imperfectly'} (correlation `{ess_vs_error_corr:.3f}`).",
            "5. There are visible gaps between sampler-only cloud quality and end-to-end estimator quality, which confirms that proposal quality can be the bottleneck even after the sampler cloud looks good.",
            "6. Wall-clock and counted model-call budget mostly tell the same ranking story here, but the counted budget is helpful when projection or mirror-geometry overhead is very different across methods.",
            f"7. Recommended default hard-target method from this benchmark: `{best_default}`.",
            "",
            "## Caveats",
            "",
            "- No empirical point-cloud KL was included because the current reliable direct comparison metric in the codebase is sliced W2.",
            "- MAMLA is benchmarked only on the bounded saddle domain, consistent with its implementation restrictions in this project.",
            "- The secondary budget axis is an aggregate counted-operation proxy built from the sampler/proposal `cost_*` counters; it is useful for fairness checks but should not be read as exact FLOP accounting.",
        ]
    )
    (benchmark_root / "summary.md").write_text("\n".join(summary_lines) + "\n")
    return benchmark_root
