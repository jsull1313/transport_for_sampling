from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from transport_sampling.config import ExperimentConfig
from transport_sampling.pipeline import build_run_dir, evaluate_proposals_on_saved_run, run_sampler_stage
from transport_sampling.proposals.base import ProposalFitter, ProposalModel
from transport_sampling.registry import PROBLEM_REGISTRY, PROPOSAL_REGISTRY, SAMPLER_REGISTRY
from transport_sampling.storage import write_csv, write_json


@dataclass(frozen=True)
class SamplerBudgetSpec:
    sampler_name: str
    num_particles: int
    step_size: float
    final_time: float
    save_time: float
    proposal_fit_time: float
    point_times: tuple[float, ...]
    sampler_kwargs: dict[str, object]
    proposal_coordinate_system: str = "state"
    target_reference_samples: int = 10000
    target_reference_seeds: tuple[int, ...] = (2026, 2027, 2028)
    main_reference_seed: int = 2026
    proposal_metric_samples: int = 5000
    sample_w2_reference_samples: int = 3000
    sample_w2_num_angles: int = 24
    proposal_w2_num_angles: int = 24
    scatter_points: int = 800
    grid_bins: int = 150


@dataclass(frozen=True)
class SoftDatasetBenchmarkSpec:
    benchmark_name: str
    problem_name: str
    sampler_specs: tuple[SamplerBudgetSpec, ...]


@dataclass(frozen=True)
class SoftBenchmarkSuiteConfig:
    repeats: int
    base_seed: int
    output_root: Path
    proposal_name: str
    proposal_kwargs: dict[str, object]
    datasets: tuple[SoftDatasetBenchmarkSpec, ...]


METHOD_ORDER = ("penalized_langevin", "aldi", "aldi_gradient_free")
METHOD_STYLE = {
    "penalized_langevin": ("#355070", "s"),
    "aldi": ("#14746f", "o"),
    "aldi_gradient_free": ("#9b2226", "^"),
}


DEFAULT_SOFT_DATASETS: tuple[SoftDatasetBenchmarkSpec, ...] = (
    SoftDatasetBenchmarkSpec(
        benchmark_name="hard_parabola",
        problem_name="hard_parabola",
        sampler_specs=(
            SamplerBudgetSpec(
                sampler_name="penalized_langevin",
                num_particles=128,
                step_size=1.0e-4,
                final_time=1.0,
                save_time=0.1,
                proposal_fit_time=0.1,
                point_times=(0.0, 0.1, 0.2, 0.4, 0.7, 1.0),
                sampler_kwargs={"penalty_lambda": 0.005, "projection_mode": "analytic"},
            ),
            SamplerBudgetSpec(
                sampler_name="aldi",
                num_particles=128,
                step_size=1.0e-3,
                final_time=1.0,
                save_time=0.1,
                proposal_fit_time=0.1,
                point_times=(0.0, 0.1, 0.2, 0.4, 0.7, 1.0),
                sampler_kwargs={
                    "smoothing_scale": 0.05,
                    "initialization": "projected_origin_jitter",
                    "initial_jitter": 0.5,
                },
            ),
            SamplerBudgetSpec(
                sampler_name="aldi_gradient_free",
                num_particles=128,
                step_size=1.0e-3,
                final_time=1.0,
                save_time=0.1,
                proposal_fit_time=0.1,
                point_times=(0.0, 0.1, 0.2, 0.4, 0.7, 1.0),
                sampler_kwargs={
                    "smoothing_scale": 0.05,
                    "initialization": "projected_origin_jitter",
                    "initial_jitter": 0.5,
                },
            ),
        ),
    ),
    SoftDatasetBenchmarkSpec(
        benchmark_name="hard_parabola_rare",
        problem_name="hard_parabola_rare",
        sampler_specs=(
            SamplerBudgetSpec(
                sampler_name="penalized_langevin",
                num_particles=128,
                step_size=1.0e-4,
                final_time=1.0,
                save_time=0.1,
                proposal_fit_time=0.1,
                point_times=(0.0, 0.1, 0.2, 0.4, 0.7, 1.0),
                sampler_kwargs={"penalty_lambda": 0.005, "projection_mode": "analytic"},
            ),
            SamplerBudgetSpec(
                sampler_name="aldi",
                num_particles=128,
                step_size=1.0e-3,
                final_time=1.0,
                save_time=0.1,
                proposal_fit_time=0.1,
                point_times=(0.0, 0.1, 0.2, 0.4, 0.7, 1.0),
                sampler_kwargs={
                    "smoothing_scale": 0.05,
                    "initialization": "projected_origin_jitter",
                    "initial_jitter": 0.5,
                },
            ),
            SamplerBudgetSpec(
                sampler_name="aldi_gradient_free",
                num_particles=128,
                step_size=1.0e-3,
                final_time=1.0,
                save_time=0.1,
                proposal_fit_time=0.1,
                point_times=(0.0, 0.1, 0.2, 0.4, 0.7, 1.0),
                sampler_kwargs={
                    "smoothing_scale": 0.05,
                    "initialization": "projected_origin_jitter",
                    "initial_jitter": 0.5,
                },
            ),
        ),
    ),
    SoftDatasetBenchmarkSpec(
        benchmark_name="hard_saddle",
        problem_name="hard_saddle",
        sampler_specs=(
            SamplerBudgetSpec(
                sampler_name="penalized_langevin",
                num_particles=96,
                step_size=2.0e-4,
                final_time=0.8,
                save_time=0.05,
                proposal_fit_time=0.05,
                point_times=(0.0, 0.05, 0.1, 0.2, 0.4, 0.8),
                sampler_kwargs={"penalty_lambda": 0.01, "projection_mode": "analytic"},
                target_reference_samples=12000,
                proposal_metric_samples=4000,
                sample_w2_reference_samples=2500,
                scatter_points=700,
            ),
            SamplerBudgetSpec(
                sampler_name="aldi",
                num_particles=96,
                step_size=1.0e-3,
                final_time=0.8,
                save_time=0.05,
                proposal_fit_time=0.05,
                point_times=(0.0, 0.05, 0.1, 0.2, 0.4, 0.8),
                sampler_kwargs={
                    "smoothing_scale": 0.05,
                    "initialization": "projected_origin_jitter",
                    "initial_jitter": 0.25,
                },
                target_reference_samples=12000,
                proposal_metric_samples=4000,
                sample_w2_reference_samples=2500,
                scatter_points=700,
            ),
            SamplerBudgetSpec(
                sampler_name="aldi_gradient_free",
                num_particles=96,
                step_size=1.0e-3,
                final_time=0.8,
                save_time=0.05,
                proposal_fit_time=0.05,
                point_times=(0.0, 0.05, 0.1, 0.2, 0.4, 0.8),
                sampler_kwargs={
                    "smoothing_scale": 0.05,
                    "initialization": "projected_origin_jitter",
                    "initial_jitter": 0.25,
                },
                target_reference_samples=12000,
                proposal_metric_samples=4000,
                sample_w2_reference_samples=2500,
                scatter_points=700,
            ),
        ),
    ),
)


def default_soft_benchmark_suite(output_root: Path, repeats: int = 8, base_seed: int = 2718) -> SoftBenchmarkSuiteConfig:
    return SoftBenchmarkSuiteConfig(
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
        datasets=DEFAULT_SOFT_DATASETS,
    )


def _inventory_payload(config: SoftBenchmarkSuiteConfig) -> dict[str, object]:
    return {
        "found_samplers": [name for name in METHOD_ORDER if name in SAMPLER_REGISTRY],
        "found_datasets": [
            {
                "benchmark_name": spec.benchmark_name,
                "problem_name": spec.problem_name,
                "samplers": [item.sampler_name for item in spec.sampler_specs],
            }
            for spec in config.datasets
        ],
        "found_proposals": sorted(PROPOSAL_REGISTRY),
        "benchmark_focus": "proposal metrics only; sampler cloud metrics are intentionally not used as headline metrics for softened samplers",
    }


def _extract_arrays(npz_path: Path) -> dict[str, np.ndarray]:
    data = np.load(npz_path)
    return {key: data[key] for key in data.files}


def _arrays_to_rows(arrays: dict[str, np.ndarray]) -> list[dict[str, float]]:
    if not arrays:
        return []
    size = len(next(iter(arrays.values())))
    rows = []
    for idx in range(size):
        rows.append({key: float(np.asarray(value)[idx]) for key, value in arrays.items()})
    return rows


def _cost_total(row: dict[str, object]) -> float:
    return float(sum(float(value) for key, value in row.items() if key.startswith("cost_")))


def _prepare_config(
    *,
    suite: SoftBenchmarkSuiteConfig,
    dataset_spec: SoftDatasetBenchmarkSpec,
    sampler_spec: SamplerBudgetSpec,
    repetition: int,
) -> ExperimentConfig:
    config = ExperimentConfig(
        output_root=suite.output_root / "runs",
        run_name=f"{dataset_spec.benchmark_name}__{sampler_spec.sampler_name}__rep{repetition:02d}",
    )
    config.sampler.num_particles = sampler_spec.num_particles
    config.sampler.step_size = sampler_spec.step_size
    config.sampler.final_time = sampler_spec.final_time
    config.sampler.save_time = sampler_spec.save_time
    config.sampler.seed = suite.base_seed + 1000 * repetition + 37 * sum(
        ord(ch) for ch in (dataset_spec.benchmark_name + sampler_spec.sampler_name)
    )
    config.sampler.progress = False
    config.sampler.progress_steps = 1000000
    config.plotting.point_times = list(sampler_spec.point_times)
    config.plotting.scatter_points = sampler_spec.scatter_points
    config.plotting.grid_bins = sampler_spec.grid_bins
    config.proposal_eval.proposal_fit_time = sampler_spec.proposal_fit_time
    config.proposal_eval.proposal_coordinate_system = sampler_spec.proposal_coordinate_system
    config.proposal_eval.target_reference_samples = sampler_spec.target_reference_samples
    config.proposal_eval.target_reference_seeds = list(sampler_spec.target_reference_seeds)
    config.proposal_eval.main_reference_seed = sampler_spec.main_reference_seed
    config.proposal_eval.proposal_metric_samples = sampler_spec.proposal_metric_samples
    config.proposal_eval.sample_w2_reference_samples = sampler_spec.sample_w2_reference_samples
    config.proposal_eval.sample_w2_num_angles = sampler_spec.sample_w2_num_angles
    config.proposal_eval.proposal_w2_num_angles = sampler_spec.proposal_w2_num_angles
    config.proposal_eval.proposal_metric_seed = suite.base_seed + 50000 + repetition * 101
    return config


def _align_time_series(
    *,
    dataset_name: str,
    sampler_name: str,
    repetition: int,
    run_dir: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    sample_arrays = _extract_arrays(run_dir / "sampler_data" / "sample_metrics.npz")
    proposal_arrays = _extract_arrays(run_dir / "proposal_evaluations" / "defensive_gaussian" / "proposal_metrics.npz")
    sampler_rows = _arrays_to_rows(sample_arrays)
    proposal_rows = _arrays_to_rows(proposal_arrays)
    sample_by_step = {int(row["step"]): row for row in sampler_rows}

    sampler_time_rows: list[dict[str, object]] = []
    for row in sampler_rows:
        sampler_time_rows.append(
            {
                "dataset": dataset_name,
                "sampler": sampler_name,
                "repetition": repetition,
                "run_dir": str(run_dir),
                "step": int(row["step"]),
                "time": float(row["time"]),
                "event_fraction": float(row.get("event_fraction", float("nan"))),
                "sampler_wall_seconds": float(row.get("elapsed_sampler_seconds", float("nan"))),
                "sampler_model_budget": _cost_total(row),
                "cost_G_evals": float(row.get("cost_G_evals", 0.0)),
                "cost_gradient_evals": float(row.get("cost_gradient_evals", 0.0)),
            }
        )

    proposal_time_rows: list[dict[str, object]] = []
    for row in proposal_rows:
        step = int(row["step"])
        sampler_row = sample_by_step[step]
        sampler_budget = _cost_total(sampler_row)
        proposal_budget = _cost_total(row)
        total_wall = float(sampler_row.get("elapsed_sampler_seconds", 0.0)) + float(
            row.get("elapsed_proposal_stage_seconds", 0.0)
        )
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
                "sampler_model_budget": sampler_budget,
                "proposal_model_budget": proposal_budget,
                "end_to_end_model_budget": sampler_budget + proposal_budget,
                "event_fraction": float(sampler_row.get("event_fraction", float("nan"))),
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
        "num_saved_snapshots": int(len(sampler_rows)),
        "num_proposal_fit_times": int(len(proposal_rows)),
    }
    return sampler_time_rows, proposal_time_rows, run_metadata


def _group_by_keys(rows: list[dict[str, object]], keys: tuple[str, ...]) -> dict[tuple[object, ...], list[dict[str, object]]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(tuple(row[key] for key in keys), []).append(row)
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
    proposal_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    proposal_by_time = _group_by_keys(proposal_rows, ("dataset", "sampler", "time"))
    for _, block in proposal_by_time.items():
        abs_errors = np.array([float(row["proposal_pf_abs_error"]) for row in block], dtype=float)
        rmse = float(np.sqrt(np.mean(abs_errors**2)))
        variance = float(np.var([float(row["proposal_pf_estimate"]) for row in block]))
        max_weight_proxy = float(np.max([1.0 / max(float(row["proposal_pf_ess"]), 1.0e-12) for row in block]))
        for row in block:
            row["proposal_pf_rmse"] = rmse
            row["proposal_pf_variance"] = variance
            row["proposal_weight_concentration_proxy"] = max_weight_proxy

    summary_dataset_rows: list[dict[str, object]] = []
    for (dataset, sampler), block in _group_by_keys(proposal_rows, ("dataset", "sampler")).items():
        times = sorted({float(row["time"]) for row in block})
        best_time = min(
            times,
            key=lambda time_value: np.median(
                [float(row["proposal_pf_abs_error"]) for row in block if float(row["time"]) == time_value]
            ),
        )
        best_block = [row for row in block if math.isclose(float(row["time"]), best_time)]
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
                "final_proposal_w2": float(np.median([float(row["proposal_sliced_w2"]) for row in best_block])),
                "median_event_fraction": float(np.median([float(row["event_fraction"]) for row in best_block])),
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
    for (sampler,), block in _group_by_keys(summary_dataset_rows, ("sampler",)).items():
        overall_rows.append(
            {
                "sampler": sampler,
                "datasets_covered": ",".join(sorted({str(row["dataset"]) for row in block})),
                "median_pf_abs_error": float(np.median([float(row["median_pf_abs_error"]) for row in block])),
                "median_pf_rel_error": float(np.median([float(row["median_pf_rel_error"]) for row in block])),
                "median_pf_ess": float(np.median([float(row["median_pf_ess"]) for row in block])),
                "median_pf_rmse": float(np.median([float(row["pf_rmse"]) for row in block])),
                "median_proposal_kl": float(np.median([float(row["final_proposal_kl"]) for row in block])),
                "median_proposal_w2": float(np.median([float(row["final_proposal_w2"]) for row in block])),
                "median_event_fraction": float(np.median([float(row["median_event_fraction"]) for row in block])),
                "median_sampler_runtime_seconds": float(np.median([float(row["sampler_only_runtime_seconds"]) for row in block])),
                "median_end_to_end_runtime_seconds": float(np.median([float(row["end_to_end_runtime_seconds"]) for row in block])),
                "median_G_evaluation_count": float(np.median([float(row["G_evaluation_count"]) for row in block])),
                "median_gradient_evaluation_count": float(np.median([float(row["gradient_evaluation_count"]) for row in block])),
                "notes": "",
            }
        )
    return summary_dataset_rows, overall_rows


def _style_for_sampler(name: str) -> tuple[str, str]:
    return METHOD_STYLE.get(name, ("#222222", "o"))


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
        for sampler in METHOD_ORDER:
            sampler_rows = [row for row in dataset_rows if str(row["sampler"]) == sampler]
            if not sampler_rows:
                continue
            color, marker = _style_for_sampler(sampler)
            x, median, q25, q75 = _median_curve(sampler_rows, x_key=x_key, y_key=y_key)
            ax.plot(x, median, color=color, marker=marker, linewidth=2.1, label=sampler)
            ax.fill_between(x, q25, q75, color=color, alpha=0.16)
        ax.set_title(dataset.replace("_", " "))
        ax.set_xlabel(x_key.replace("_", " "))
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.22)
        y_values = np.array([float(row[y_key]) for row in dataset_rows], dtype=float)
        x_values = np.array([float(row[x_key]) for row in dataset_rows], dtype=float)
        if np.all(y_values > 0.0):
            ax.set_yscale("log")
        if np.all(x_values > 0.0):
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
    chosen = min(final_block, key=lambda row: abs(float(row["proposal_pf_abs_error"]) - median_error))
    return str(chosen["run_dir"])


def _plot_geometry_panels(
    *,
    benchmark_name: str,
    problem_name: str,
    proposal_rows: list[dict[str, object]],
    proposal_fitter: ProposalFitter,
    output_cloud_path: Path,
    output_proposal_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    problem = PROBLEM_REGISTRY[problem_name]()
    fig_cloud, axes_cloud = plt.subplots(1, len(METHOD_ORDER), figsize=(5.1 * len(METHOD_ORDER), 4.8), constrained_layout=True)
    fig_prop, axes_prop = plt.subplots(1, len(METHOD_ORDER), figsize=(5.1 * len(METHOD_ORDER), 4.8), constrained_layout=True)
    axes_cloud = np.atleast_1d(axes_cloud)
    axes_prop = np.atleast_1d(axes_prop)

    boundary = problem.domain_curve()
    x_min, x_max = problem.x_limits
    y_min, y_max = problem.y_limits

    for ax_cloud, ax_prop, sampler_name in zip(axes_cloud, axes_prop, METHOD_ORDER):
        run_dir = Path(_representative_run(proposal_rows, benchmark_name, sampler_name))
        trajectory = np.load(run_dir / "sampler_data" / "trajectory.npz")
        particles = trajectory["particles_x"][-1]
        subset = particles

        color, _ = _style_for_sampler(sampler_name)
        ax_cloud.plot(boundary[:, 0], boundary[:, 1], color="#111827", linewidth=2.0)
        ax_cloud.scatter(subset[:, 0], subset[:, 1], s=20, alpha=0.82, color=color, edgecolors="none")
        ax_cloud.set_xlim(x_min, x_max)
        ax_cloud.set_ylim(y_min, y_max)
        ax_cloud.set_aspect("equal")
        ax_cloud.set_title(sampler_name)
        ax_cloud.set_xlabel("x1")
        ax_cloud.set_ylabel("x2")

        proposal: ProposalModel = proposal_fitter.fit(particles, problem=problem)
        x = np.linspace(x_min, x_max, 220)
        y = np.linspace(y_min, y_max, 220)
        X, Y = np.meshgrid(x, y, indexing="xy")
        grid = np.column_stack((X.ravel(), Y.ravel()))
        log_q = proposal.logpdf(grid).reshape(X.shape)
        finite = log_q[np.isfinite(log_q)]
        ax_prop.plot(boundary[:, 0], boundary[:, 1], color="#111827", linewidth=2.0)
        if finite.size:
            levels = np.quantile(finite, [0.7, 0.82, 0.9, 0.96, 0.99])
            levels = np.unique(levels)
            if len(levels) >= 2:
                ax_prop.contour(X, Y, log_q, levels=levels, colors=color, linewidths=1.25)
        ax_prop.scatter(subset[:, 0], subset[:, 1], s=16, alpha=0.42, color=color, edgecolors="none")
        ax_prop.set_xlim(x_min, x_max)
        ax_prop.set_ylim(y_min, y_max)
        ax_prop.set_aspect("equal")
        ax_prop.set_title(sampler_name)
        ax_prop.set_xlabel("x1")
        ax_prop.set_ylabel("x2")

    fig_cloud.suptitle(f"{benchmark_name}: softened sampler clouds", fontsize=15, y=1.02)
    fig_prop.suptitle(f"{benchmark_name}: fitted proposal contours", fontsize=15, y=1.02)
    fig_cloud.savefig(output_cloud_path, dpi=220, bbox_inches="tight")
    fig_prop.savefig(output_proposal_path, dpi=220, bbox_inches="tight")
    plt.close(fig_cloud)
    plt.close(fig_prop)


def run_soft_benchmark_suite(suite: SoftBenchmarkSuiteConfig) -> Path:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    benchmark_root = suite.output_root / f"soft_sampler_comparison__{timestamp}"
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

    for dataset_spec in suite.datasets:
        for sampler_spec in dataset_spec.sampler_specs:
            print(
                f"[soft-benchmark] dataset={dataset_spec.benchmark_name} sampler={sampler_spec.sampler_name} repeats={suite.repeats}",
                flush=True,
            )
            for repetition in range(suite.repeats):
                problem = PROBLEM_REGISTRY[dataset_spec.problem_name]()
                sampler = SAMPLER_REGISTRY[sampler_spec.sampler_name](**sampler_spec.sampler_kwargs)
                proposal_fitter: ProposalFitter = PROPOSAL_REGISTRY[suite.proposal_name](**suite.proposal_kwargs)
                config = _prepare_config(
                    suite=suite,
                    dataset_spec=dataset_spec,
                    sampler_spec=sampler_spec,
                    repetition=repetition,
                )
                run_dir = build_run_dir(config.output_root, config.run_name)
                run_sampler_stage(problem=problem, sampler=sampler, config=config, run_dir=run_dir)
                evaluate_proposals_on_saved_run(
                    problem=problem,
                    proposal_fitter=proposal_fitter,
                    config=config,
                    run_dir=run_dir,
                )
                aligned_sampler_rows, aligned_proposal_rows, run_metadata = _align_time_series(
                    dataset_name=dataset_spec.benchmark_name,
                    sampler_name=sampler_spec.sampler_name,
                    repetition=repetition,
                    run_dir=run_dir,
                )
                sampler_rows.extend(aligned_sampler_rows)
                proposal_rows.extend(aligned_proposal_rows)
                run_rows.append(run_metadata)

    write_csv(csv_dir / "sampler_time_series.csv", sampler_rows)
    write_csv(csv_dir / "proposal_time_series.csv", proposal_rows)
    write_csv(csv_dir / "run_inventory.csv", run_rows)

    summary_dataset_rows, overall_rows = _summary_rows(proposal_rows)
    write_csv(csv_dir / "dataset_summary.csv", summary_dataset_rows)
    write_csv(csv_dir / "overall_summary.csv", overall_rows)

    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "proposal_kl_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_kl_pi_to_q",
        ylabel=r"proposal KL(pi || q)",
        title="Soft samplers: proposal KL versus end-to-end wall-clock runtime",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "proposal_kl_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_kl_pi_to_q",
        ylabel=r"proposal KL(pi || q)",
        title="Soft samplers: proposal KL versus end-to-end counted model-call budget",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_abs_error_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_abs_error",
        ylabel=r"$|\hat P_f - P_{f,\mathrm{ref}}|$",
        title="Soft samplers: failure-probability error versus end-to-end wall-clock runtime",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_abs_error_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_pf_abs_error",
        ylabel=r"$|\hat P_f - P_{f,\mathrm{ref}}|$",
        title="Soft samplers: failure-probability error versus end-to-end counted model-call budget",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "ess_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_ess",
        ylabel="SNIS ESS",
        title="Soft samplers: SNIS ESS versus end-to-end wall-clock runtime",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "ess_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_pf_ess",
        ylabel="SNIS ESS",
        title="Soft samplers: SNIS ESS versus end-to-end counted model-call budget",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_rmse_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_rmse",
        ylabel="RMSE of $\\hat P_f$",
        title="Soft samplers: repeated-run RMSE versus end-to-end wall-clock runtime",
    )
    _plot_metric_grid(
        proposal_rows,
        output_path=figures_dir / "event_fraction_vs_sampler_runtime.png",
        x_key="sampler_wall_seconds",
        y_key="event_fraction",
        ylabel="fraction inside failure set",
        title="Soft samplers: inside-failure fraction versus sampler wall-clock runtime",
    )

    proposal_fitter = PROPOSAL_REGISTRY[suite.proposal_name](**suite.proposal_kwargs)
    for dataset_spec in suite.datasets:
        _plot_geometry_panels(
            benchmark_name=dataset_spec.benchmark_name,
            problem_name=dataset_spec.problem_name,
            proposal_rows=proposal_rows,
            proposal_fitter=proposal_fitter,
            output_cloud_path=figures_dir / f"{dataset_spec.benchmark_name}_sampler_clouds.png",
            output_proposal_path=figures_dir / f"{dataset_spec.benchmark_name}_proposal_contours.png",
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
    best_default = min(
        overall_rows,
        key=lambda row: (
            float(row["median_pf_abs_error"]),
            -float(row["median_pf_ess"]),
            float(row["median_end_to_end_runtime_seconds"]),
        ),
    )["sampler"]

    summary_lines = [
        "# Soft Sampler Benchmark Summary",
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
            f"- Benchmark focus: {inventory['benchmark_focus']}",
            "",
            "## Proposal Pipeline",
            "",
            "- Common proposal for every method and every dataset: `defensive_gaussian` in state coordinates.",
            "- Rule: fit one Gaussian to the soft-sampler cloud, inflate covariance by `4x` for the broad defense component, and mix with weight `0.05`.",
            "",
            "## Repeated Runs",
            "",
            f"- Repetitions per dataset/sampler combination: `{suite.repeats}`",
            "- Budget points come from saved diagnostic times along each run; comparisons use end-to-end runtime and counted model-call budget.",
            "",
            "## Interpretation",
            "",
            f"1. Best default soft sampler from this benchmark: `{best_default}`.",
            f"2. Proposal KL tracks failure-probability accuracy {'only loosely' if abs(proposal_kl_vs_error_corr) < 0.6 else 'reasonably well'} (correlation `{proposal_kl_vs_error_corr:.3f}`).",
            f"3. ESS tracks failure-estimation quality {'reasonably well' if abs(ess_vs_error_corr) > 0.6 else 'only imperfectly'} (correlation `{ess_vs_error_corr:.3f}`).",
            "4. The main comparisons here are proposal quality and rare-event estimation quality; empirical point-cloud W2 is intentionally not treated as a headline metric because the softened samplers do not target the same distribution.",
            "",
            "## Caveats",
            "",
            "- The sampler stage still records cloud-based diagnostics internally, but this benchmark intentionally emphasizes downstream proposal metrics.",
            "- Method-specific step sizes and sampler parameters were chosen by a small validation sweep before the full repeated-run suite.",
        ]
    )
    (benchmark_root / "summary.md").write_text("\n".join(summary_lines) + "\n")
    return benchmark_root
