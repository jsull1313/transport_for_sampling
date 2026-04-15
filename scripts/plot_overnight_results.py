#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from transport_sampling.overnight_utils import (
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_LINESTYLES,
    METHOD_MARKERS,
    aggregate_on_grid,
    compute_soft_target_gap,
    compute_weight_diagnostics,
    ensure_fixed_directions,
    ensure_hard_reference,
    ensure_soft_reference,
    geometric_grid,
    hard_reference_path,
    load_proposal_model,
    load_suite_config,
    make_problem,
    method_sort_key,
    proposal_model_budget_from_row,
    sampler_model_budget_from_row,
    soft_reference_path,
    suite_root_from_config,
)
from transport_sampling.reference_tools import sliced_w2_with_directions


HARD_METHODS = ["local_reflected_euler", "projected_ula", "mamla"]
SOFT_METHODS = ["penalized_langevin", "aldi", "aldi_gradient_free"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Postprocess the overnight sweep into figures.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "overnight_sweep.json",
    )
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "figure.titlesize": 16,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def ensure_dirs(suite_root: Path) -> dict[str, Path]:
    dirs = {
        "raw": suite_root / "raw",
        "processed": suite_root / "processed",
        "figures": suite_root / "figures",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def save_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def save_figure(fig: plt.Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=240, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def read_completed_runs(suite_root: Path) -> list[Path]:
    return sorted((suite_root / "raw" / "runs").glob("**/run_complete.json"))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def representative_run(rows: list[dict[str, object]], benchmark: str, method: str) -> Path:
    filtered = [row for row in rows if row["benchmark_name"] == benchmark and row["method_name"] == method]
    if not filtered:
        raise ValueError(f"No rows for benchmark={benchmark}, method={method}")
    final_runtime = max(float(row["runtime_total_sec"]) for row in filtered)
    final_rows = [row for row in filtered if math.isclose(float(row["runtime_total_sec"]), final_runtime, rel_tol=1e-9, abs_tol=1e-9)]
    median_error = float(np.median([float(row["pf_abs_error"]) for row in final_rows]))
    chosen = min(final_rows, key=lambda row: abs(float(row["pf_abs_error"]) - median_error))
    return Path(str(chosen["run_dir"]))


def decorate_axes(ax: plt.Axes, problem_name: str) -> None:
    problem = make_problem(problem_name)
    boundary = problem.domain_curve()
    ax.plot(boundary[:, 0], boundary[:, 1], color="#0f172a", linewidth=2.0)
    ax.set_xlim(*problem.x_limits)
    ax.set_ylim(*problem.y_limits)
    ax.set_aspect("equal")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")


def plot_curve_panel(
    *,
    rows: list[dict[str, object]],
    dataset: str,
    methods: list[str],
    x_key: str,
    y_key: str,
    xlabel: str,
    ylabel: str,
    title: str,
    output_base: Path,
    y_log: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 5.0), constrained_layout=True)
    x_positive: list[float] = []
    y_positive: list[float] = []
    for method in methods:
        method_rows = [
            row for row in rows if row["benchmark_name"] == dataset and row["method_name"] == method and int(row.get("num_repeats", 0)) > 0
        ]
        if not method_rows:
            continue
        method_rows = sorted(method_rows, key=lambda row: float(row[x_key]))
        x = np.array([float(row[x_key]) for row in method_rows], dtype=float)
        y = np.array([float(row[f"{y_key}_median"]) for row in method_rows], dtype=float)
        q25 = np.array([float(row[f"{y_key}_q25"]) for row in method_rows], dtype=float)
        q75 = np.array([float(row[f"{y_key}_q75"]) for row in method_rows], dtype=float)
        ax.plot(
            x,
            y,
            color=METHOD_COLORS[method],
            linestyle=METHOD_LINESTYLES[method],
            marker=METHOD_MARKERS[method],
            linewidth=2.2,
            label=METHOD_LABELS[method],
        )
        ax.fill_between(x, q25, q75, color=METHOD_COLORS[method], alpha=0.15)
        x_positive.extend([value for value in x if value > 0.0])
        y_positive.extend([value for value in y if value > 0.0])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    if x_positive and max(x_positive) / min(x_positive) >= 20.0:
        ax.set_xscale("log")
    if y_log:
        if y_positive:
            ax.set_yscale("log")
    elif y_positive and max(y_positive) / min(y_positive) >= 20.0:
        ax.set_yscale("log")
    ax.legend(loc="best")
    save_figure(fig, output_base)


def plot_multirow_runtime(
    *,
    aggregated: list[dict[str, object]],
    datasets: list[str],
    methods: list[str],
    x_key: str,
    y_key: str,
    xlabel: str,
    ylabel: str,
    output_base: Path,
    y_log: bool = False,
) -> None:
    fig, axes = plt.subplots(len(datasets), 1, figsize=(7.5, 4.0 * len(datasets)), constrained_layout=True, sharex=False)
    if len(datasets) == 1:
        axes = np.array([axes])
    handles = []
    labels = []
    for ax, dataset in zip(axes, datasets):
        for method in methods:
            method_rows = [
                row for row in aggregated if row["benchmark_name"] == dataset and row["method_name"] == method and int(row.get("num_repeats", 0)) > 0
            ]
            if not method_rows:
                continue
            method_rows = sorted(method_rows, key=lambda row: float(row[x_key]))
            x = np.array([float(row[x_key]) for row in method_rows], dtype=float)
            y = np.array([float(row[f"{y_key}_median"]) for row in method_rows], dtype=float)
            q25 = np.array([float(row[f"{y_key}_q25"]) for row in method_rows], dtype=float)
            q75 = np.array([float(row[f"{y_key}_q75"]) for row in method_rows], dtype=float)
            line, = ax.plot(
                x,
                y,
                color=METHOD_COLORS[method],
                linestyle=METHOD_LINESTYLES[method],
                marker=METHOD_MARKERS[method],
                linewidth=2.1,
                label=METHOD_LABELS[method],
            )
            ax.fill_between(x, q25, q75, color=METHOD_COLORS[method], alpha=0.14)
            if METHOD_LABELS[method] not in labels:
                handles.append(line)
                labels.append(METHOD_LABELS[method])
        ax.set_title(dataset)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        positive_x = [float(row[x_key]) for row in aggregated if row["benchmark_name"] == dataset and float(row[x_key]) > 0.0]
        positive_y = [float(row[f"{y_key}_median"]) for row in aggregated if row["benchmark_name"] == dataset and float(row.get(f"{y_key}_median", np.nan)) > 0.0]
        if positive_x and max(positive_x) / min(positive_x) >= 20.0:
            ax.set_xscale("log")
        if y_log and positive_y:
            ax.set_yscale("log")
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=max(1, len(handles)))
    save_figure(fig, output_base)


def plot_soft_decomposition(
    *,
    sample_to_soft_rows: list[dict[str, object]],
    soft_gap_rows: list[dict[str, object]],
    rmse_rows: list[dict[str, object]],
    datasets: list[str],
    methods: list[str],
    output_base: Path,
) -> None:
    fig, axes = plt.subplots(len(datasets), 3, figsize=(16.0, 4.1 * len(datasets)), constrained_layout=True)
    if len(datasets) == 1:
        axes = np.array([axes])
    legend_handles = []
    legend_labels = []
    for row_index, dataset in enumerate(datasets):
        panels = [
            (sample_to_soft_rows, "sampler_model_budget", "sliced_w2_sample_to_soft_target", "Sample -> soft target"),
            (soft_gap_rows, "sampler_model_budget", "metric_soft_target_to_hard_target", "Soft target -> hard target"),
            (rmse_rows, "runtime_total_sec", "pf_rmse", "RMSE"),
        ]
        for col_index, (source_rows, x_key, metric, title) in enumerate(panels):
            ax = axes[row_index, col_index]
            for method in methods:
                rows = [
                    row
                    for row in source_rows
                    if row["benchmark_name"] == dataset and row["method_name"] == method and int(row.get("num_repeats", 0)) > 0
                ]
                if not rows:
                    continue
                rows = sorted(rows, key=lambda row: float(row[x_key]))
                x = np.array([float(row[x_key]) for row in rows], dtype=float)
                y = np.array([float(row[f"{metric}_median"]) for row in rows], dtype=float)
                q25 = np.array([float(row[f"{metric}_q25"]) for row in rows], dtype=float)
                q75 = np.array([float(row[f"{metric}_q75"]) for row in rows], dtype=float)
                line, = ax.plot(
                    x,
                    y,
                    color=METHOD_COLORS[method],
                    linestyle=METHOD_LINESTYLES[method],
                    marker=METHOD_MARKERS[method],
                    linewidth=2.0,
                    label=METHOD_LABELS[method],
                )
                ax.fill_between(x, q25, q75, color=METHOD_COLORS[method], alpha=0.14)
                if METHOD_LABELS[method] not in legend_labels:
                    legend_handles.append(line)
                    legend_labels.append(METHOD_LABELS[method])
            ax.set_title(f"{dataset} | {title}")
            ax.set_xlabel("Budget" if col_index < 2 else "Runtime (s)")
            ax.set_ylabel(title)
            ax.grid(alpha=0.25)
            if title == "RMSE":
                positive = [
                    float(row[f"{metric}_median"])
                    for row in source_rows
                    if row["benchmark_name"] == dataset
                    and float(row.get(f"{metric}_median", np.nan)) > 0.0
                ]
                if positive:
                    ax.set_yscale("log")
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="upper center", ncol=max(1, len(legend_handles)))
    save_figure(fig, output_base)


def aggregate_rmse_on_grid(
    rows: list[dict[str, object]],
    *,
    methods: list[str],
    datasets: list[str],
    x_key: str,
    grid_levels: int,
) -> list[dict[str, object]]:
    aggregated: list[dict[str, object]] = []
    for dataset in datasets:
        dataset_rows = [row for row in rows if row["benchmark_name"] == dataset and row["method_name"] in methods]
        if not dataset_rows:
            continue
        grid = geometric_grid(np.array([float(row[x_key]) for row in dataset_rows], dtype=float), grid_levels)
        for method in methods:
            method_rows = [row for row in dataset_rows if row["method_name"] == method]
            if not method_rows:
                continue
            seed_map: dict[int, list[dict[str, object]]] = {}
            for row in method_rows:
                seed_map.setdefault(int(row["seed"]), []).append(row)
            per_grid_sq_errors: dict[float, list[float]] = {float(g): [] for g in grid}
            per_grid_estimates: dict[float, list[float]] = {float(g): [] for g in grid}
            for seed_rows in seed_map.values():
                seed_rows = sorted(seed_rows, key=lambda row: float(row[x_key]))
                x = np.array([float(row[x_key]) for row in seed_rows], dtype=float)
                sq = np.array([float(row["pf_squared_error"]) for row in seed_rows], dtype=float)
                est = np.array([float(row["pf_estimate"]) for row in seed_rows], dtype=float)
                valid = np.isfinite(x) & (x > 0.0) & np.isfinite(sq)
                if np.sum(valid) < 2:
                    continue
                x = x[valid]
                sq = sq[valid]
                est = est[valid]
                sq_interp = np.interp(grid, x, sq, left=np.nan, right=np.nan)
                est_interp = np.interp(grid, x, est, left=np.nan, right=np.nan)
                for g, sq_val, est_val in zip(grid, sq_interp, est_interp):
                    if np.isfinite(sq_val):
                        per_grid_sq_errors[float(g)].append(float(sq_val))
                    if np.isfinite(est_val):
                        per_grid_estimates[float(g)].append(float(est_val))
            for g in grid:
                sq_values = np.asarray(per_grid_sq_errors[float(g)], dtype=float)
                est_values = np.asarray(per_grid_estimates[float(g)], dtype=float)
                if sq_values.size == 0:
                    continue
                aggregated.append(
                    {
                        "benchmark_name": dataset,
                        "method_name": method,
                        x_key: float(g),
                        "pf_rmse_median": float(np.sqrt(np.median(sq_values))),
                        "pf_rmse_q25": float(np.sqrt(np.quantile(sq_values, 0.25))),
                        "pf_rmse_q75": float(np.sqrt(np.quantile(sq_values, 0.75))),
                        "pf_variance_median": float(np.var(est_values)) if est_values.size else float("nan"),
                        "num_repeats": int(sq_values.size),
                    }
                )
    return aggregated


def build_time_series(
    suite_root: Path,
    config: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str]]:
    references_cfg = config["references"]
    directions = ensure_fixed_directions(
        suite_root,
        num_directions=int(references_cfg["fixed_projection_count"]),
        seed=int(references_cfg["fixed_projection_seed"]),
    )

    sampler_rows: list[dict[str, object]] = []
    proposal_rows: list[dict[str, object]] = []
    skipped: list[str] = []
    completed_paths = read_completed_runs(suite_root)

    for run_complete_path in completed_paths:
        run_dir = run_complete_path.parent
        spec = json.loads((run_dir / "sweep_run_spec.json").read_text())
        benchmark_name = spec["benchmark_name"]
        problem_name = spec["problem_name"]
        method_name = spec["method_name"]
        category = spec["category"]
        soft_target_kind = spec.get("soft_target_kind")
        soft_target_params = spec.get("soft_target_params") or {}
        problem = make_problem(problem_name)

        hard_reference = ensure_hard_reference(
            suite_root,
            benchmark_name=benchmark_name,
            problem_name=problem_name,
            num_samples=int(references_cfg["hard_target_samples"]),
            seed=91001,
            directions=directions,
        )
        hard_ref_small = hard_reference[: int(references_cfg["w2_reference_subsample"])]

        soft_reference = None
        soft_target_gap = float("nan")
        if category in {"soft", "smoothing"} and soft_target_kind is not None:
            soft_reference = ensure_soft_reference(
                suite_root,
                benchmark_name=benchmark_name,
                problem_name=problem_name,
                method_name=method_name,
                soft_target_kind=soft_target_kind,
                params=soft_target_params,
                num_samples=int(references_cfg["soft_target_samples"]),
                bins=int(references_cfg["soft_target_grid_bins"]),
                seed=91041,
                directions=directions,
            )
            soft_target_gap = compute_soft_target_gap(
                suite_root=suite_root,
                benchmark_name=benchmark_name,
                problem_name=problem_name,
                method_name=method_name,
                soft_target_kind=soft_target_kind,
                params=soft_target_params,
                references_cfg=references_cfg,
                directions=directions,
            )

        sample_metrics_npz = run_dir / "sampler_data" / "sample_metrics.npz"
        trajectory_npz = run_dir / "sampler_data" / "trajectory.npz"
        proposal_metrics_csv = run_dir / "proposal_evaluations" / config["proposal"]["name"] / "proposal_metrics.csv"
        proposal_records_path = run_dir / "proposal_evaluations" / config["proposal"]["name"] / "proposal_records.npz"
        if not (sample_metrics_npz.exists() and trajectory_npz.exists() and proposal_metrics_csv.exists() and proposal_records_path.exists()):
            skipped.append(str(run_dir))
            continue

        sample_metrics = np.load(sample_metrics_npz)
        trajectory = np.load(trajectory_npz)
        proposal_metric_rows = read_csv_rows(proposal_metrics_csv)
        particles_x = trajectory["particles_x"]
        times = trajectory["times"]
        steps = trajectory["steps"]
        sample_time_lookup: dict[float, dict[str, object]] = {}

        for idx, (time_value, step_value, particles) in enumerate(zip(times, steps, particles_x)):
            row = {
                "benchmark_name": benchmark_name,
                "problem_name": problem_name,
                "method_name": method_name,
                "category": category,
                "seed": int(spec["seed"]),
                "run_dir": str(run_dir),
                "time": float(time_value),
                "step": int(step_value),
                "budget_sampler": float(sample_metrics["particle_steps_completed"][idx]),
                "runtime_sampler_sec": float(sample_metrics["elapsed_sampler_seconds"][idx]),
                "sampler_model_budget": sampler_model_budget_from_row({key: sample_metrics[key][idx] for key in sample_metrics.files}),
                "number_model_calls": sampler_model_budget_from_row({key: sample_metrics[key][idx] for key in sample_metrics.files}),
                "number_gradient_calls": float(sample_metrics["cost_gradient_evals"][idx]) if "cost_gradient_evals" in sample_metrics.files else 0.0,
                "number_projection_calls": float(sample_metrics["cost_projections"][idx]) if "cost_projections" in sample_metrics.files else 0.0,
                "number_g_calls": float(sample_metrics["cost_G_evals"][idx]) if "cost_G_evals" in sample_metrics.files else 0.0,
                "inside_failure_fraction": float(sample_metrics["event_fraction"][idx]) if "event_fraction" in sample_metrics.files else float("nan"),
                "sliced_w2_sample_to_hard_target": float(
                    np.nan
                    if len(particles) == 0
                    else sliced_w2_with_directions(
                        particles,
                        hard_ref_small,
                        directions=directions,
                    )
                ),
                "sliced_w2_sample_to_soft_target": float("nan"),
                "soft_target_to_hard_target_w2": soft_target_gap,
                "metric_sample_to_target": float("nan"),
                "metric_sample_to_soft_target": float("nan"),
                "metric_soft_target_to_hard_target": soft_target_gap,
            }
            if soft_reference is not None:
                soft_ref_small = soft_reference[: int(references_cfg["w2_reference_subsample"])]
                row["sliced_w2_sample_to_soft_target"] = float(
                    sliced_w2_with_directions(
                        particles,
                        soft_ref_small,
                        directions=directions,
                    )
                )
                row["metric_sample_to_soft_target"] = row["sliced_w2_sample_to_soft_target"]
                row["metric_sample_to_target"] = row["sliced_w2_sample_to_soft_target"]
            else:
                row["metric_sample_to_target"] = row["sliced_w2_sample_to_hard_target"]
            sample_time_lookup[round(float(time_value), 12)] = row
            sampler_rows.append(row)

        proposal_reference = hard_reference[: int(references_cfg["proposal_reference_samples"])]
        for idx, proposal_metric_row in enumerate(proposal_metric_rows):
            time_value = float(proposal_metric_row["time"])
            sample_row = sample_time_lookup.get(round(time_value, 12))
            if sample_row is None:
                continue
            proposal = load_proposal_model(
                problem_name=problem_name,
                proposal_name=config["proposal"]["name"],
                proposal_records_path=proposal_records_path,
                index=idx,
            )
            extra = compute_weight_diagnostics(
                proposal=proposal,
                problem=problem,
                num_samples=int(references_cfg["proposal_reference_samples"]),
                seed=12000 + idx + int(spec["seed"]),
            )
            proposal_kl = float(proposal_metric_row["proposal_kl_pi_to_q"])
            row = {
                "benchmark_name": benchmark_name,
                "problem_name": problem_name,
                "method_name": method_name,
                "category": category,
                "seed": int(spec["seed"]),
                "run_dir": str(run_dir),
                "time": time_value,
                "step": int(float(proposal_metric_row["step"])),
                "budget_sampler": float(sample_row["budget_sampler"]),
                "runtime_sampler_sec": float(sample_row["runtime_sampler_sec"]),
                "runtime_total_sec": float(sample_row["runtime_sampler_sec"]) + float(proposal_metric_row["elapsed_proposal_stage_seconds"]),
                "sampler_model_budget": float(sample_row["sampler_model_budget"]),
                "proposal_model_budget": proposal_model_budget_from_row(proposal_metric_row),
                "number_model_calls": float(sample_row["sampler_model_budget"]) + proposal_model_budget_from_row(proposal_metric_row),
                "number_gradient_calls": float(sample_row["number_gradient_calls"]),
                "number_projection_calls": float(sample_row["number_projection_calls"]),
                "smoothing_params": json.dumps(soft_target_params) if soft_target_params else "",
                "proposal_family": config["proposal"]["name"],
                "fitted_proposal_params_path": str(proposal_records_path),
                "metric_sample_to_target": float(sample_row["metric_sample_to_target"]),
                "metric_sample_to_soft_target": float(sample_row["metric_sample_to_soft_target"]),
                "metric_soft_target_to_hard_target": float(sample_row["metric_soft_target_to_hard_target"]),
                "proposal_kl_to_hard_target": proposal_kl,
                "proposal_reverse_kl": float("nan"),
                "proposal_mean_logq_on_hard_target": float(np.mean(proposal.logpdf(proposal_reference))),
                "sliced_w2_sample_to_hard_target": float(sample_row["sliced_w2_sample_to_hard_target"]),
                "sliced_w2_sample_to_soft_target": float(sample_row["sliced_w2_sample_to_soft_target"]),
                "proposal_sliced_w2": float(proposal_metric_row["proposal_sliced_w2"]),
                "inside_failure_fraction": float(sample_row["inside_failure_fraction"]),
                "pf_estimate": extra["pf_estimate"],
                "pf_abs_error": extra["pf_abs_error"],
                "pf_rel_error": extra["pf_rel_error"],
                "pf_squared_error": extra["pf_squared_error"],
                "ess_snis": extra["ess_snis"],
                "normalized_weight_cv": extra["normalized_weight_cv"],
                "top_1pct_weight_mass": extra["top_1pct_weight_mass"],
                "top_5pct_weight_mass": extra["top_5pct_weight_mass"],
                "max_normalized_weight": extra["max_normalized_weight"],
                "success": True,
                "error_message": "",
            }
            proposal_rows.append(row)

    return sampler_rows, proposal_rows, skipped


def plot_summary_panel(
    *,
    datasets: list[str],
    methods: list[str],
    sampler_rows: list[dict[str, object]],
    sampler_metric: str,
    rmse_rows: list[dict[str, object]],
    ess_rows: list[dict[str, object]],
    output_base: Path,
) -> None:
    fig, axes = plt.subplots(len(datasets), 3, figsize=(16.5, 4.0 * len(datasets)), constrained_layout=True)
    if len(datasets) == 1:
        axes = np.array([axes])
    legend_handles = []
    legend_labels = []
    for row_index, dataset in enumerate(datasets):
        panels = [
            (sampler_rows, "runtime_sampler_sec", sampler_metric, "Sampler W2"),
            (rmse_rows, "runtime_total_sec", "pf_rmse", "RMSE"),
            (ess_rows, "runtime_total_sec", "ess_snis", "ESS"),
        ]
        for col_index, (source_rows, x_key, metric, ylabel) in enumerate(panels):
            ax = axes[row_index, col_index]
            for method in methods:
                rows = [
                    row
                    for row in source_rows
                    if row["benchmark_name"] == dataset and row["method_name"] == method and int(row.get("num_repeats", 0)) > 0
                ]
                if not rows:
                    continue
                rows = sorted(rows, key=lambda row: float(row[x_key]))
                x = np.array([float(row[x_key]) for row in rows], dtype=float)
                y = np.array([float(row[f"{metric}_median"]) for row in rows], dtype=float)
                q25 = np.array([float(row[f"{metric}_q25"]) for row in rows], dtype=float)
                q75 = np.array([float(row[f"{metric}_q75"]) for row in rows], dtype=float)
                line, = ax.plot(
                    x,
                    y,
                    color=METHOD_COLORS[method],
                    linestyle=METHOD_LINESTYLES[method],
                    marker=METHOD_MARKERS[method],
                    linewidth=2.0,
                    label=METHOD_LABELS[method],
                )
                ax.fill_between(x, q25, q75, color=METHOD_COLORS[method], alpha=0.15)
                if METHOD_LABELS[method] not in legend_labels:
                    legend_handles.append(line)
                    legend_labels.append(METHOD_LABELS[method])
            ax.set_title(f"{dataset} | {ylabel}")
            ax.set_xlabel("Runtime (s)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            if ylabel in {"RMSE"}:
                ax.set_yscale("log")
            positive_x = [float(row[x_key]) for row in source_rows if row["benchmark_name"] == dataset and float(row[x_key]) > 0.0]
            if positive_x and max(positive_x) / min(positive_x) >= 20.0:
                ax.set_xscale("log")
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="upper center", ncol=max(1, len(legend_handles)))
    save_figure(fig, output_base)


def plot_scatter_facets(
    *,
    rows: list[dict[str, object]],
    datasets: list[str],
    methods: list[str],
    x_key: str,
    y_key: str,
    xlabel: str,
    ylabel: str,
    output_base: Path,
    y_log: bool = False,
) -> None:
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 4.8), constrained_layout=True, sharey=False)
    if len(datasets) == 1:
        axes = np.array([axes])
    for ax, dataset in zip(axes, datasets):
        for method in methods:
            subset = [row for row in rows if row["benchmark_name"] == dataset and row["method_name"] == method]
            if not subset:
                continue
            x = np.array([float(row[x_key]) for row in subset], dtype=float)
            y = np.array([float(row[y_key]) for row in subset], dtype=float)
            runtime = np.array([float(row["runtime_total_sec"]) for row in subset], dtype=float)
            ax.scatter(
                x,
                y,
                s=28 + 8 * np.log1p(runtime),
                alpha=0.35,
                color=METHOD_COLORS[method],
                edgecolors="none",
                label=METHOD_LABELS[method],
            )
        ax.set_title(dataset)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        if y_log:
            positive = [float(row[y_key]) for row in rows if row["benchmark_name"] == dataset and float(row[y_key]) > 0.0]
            if positive:
                ax.set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=max(1, len(handles)))
    save_figure(fig, output_base)


def plot_weight_degeneracy(
    *,
    rows: list[dict[str, object]],
    benchmark: str,
    methods: list[str],
    output_base: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
    for method in methods:
        subset = [row for row in rows if row["benchmark_name"] == benchmark and row["method_name"] == method]
        if not subset:
            continue
        final_runtime = max(float(row["runtime_total_sec"]) for row in subset)
        final_rows = [row for row in subset if math.isclose(float(row["runtime_total_sec"]), final_runtime, rel_tol=1e-9, abs_tol=1e-9)]
        median_t1 = float(np.median([float(row["top_1pct_weight_mass"]) for row in final_rows]))
        median_t5 = float(np.median([float(row["top_5pct_weight_mass"]) for row in final_rows]))
        x = np.array([0.0, 1.0, 5.0, 100.0], dtype=float)
        y = np.array([0.0, median_t1, median_t5, 1.0], dtype=float)
        ax.plot(
            x,
            y,
            color=METHOD_COLORS[method],
            linestyle=METHOD_LINESTYLES[method],
            marker=METHOD_MARKERS[method],
            linewidth=2.2,
            label=METHOD_LABELS[method],
        )
    ax.set_xlabel("Top-k% of proposal samples")
    ax.set_ylabel("Cumulative normalized weight mass")
    ax.set_title(f"Weight concentration on {benchmark}")
    ax.set_xticks([1, 5, 100], labels=["1%", "5%", "100%"])
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="best")
    save_figure(fig, output_base)


def plot_geometry_comparison(
    *,
    rows: list[dict[str, object]],
    benchmark: str,
    problem_name: str,
    methods: list[str],
    proposal_name: str,
    output_base: Path,
) -> None:
    used_methods = [method for method in methods if any(row["benchmark_name"] == benchmark and row["method_name"] == method for row in rows)]
    if not used_methods:
        return
    fig, axes = plt.subplots(2, len(used_methods), figsize=(5.2 * len(used_methods), 8.4), constrained_layout=True)
    axes = np.atleast_2d(axes)
    problem = make_problem(problem_name)
    for col, method in enumerate(used_methods):
        run_dir = representative_run(rows, benchmark, method)
        trajectory = np.load(run_dir / "sampler_data" / "trajectory.npz")
        particles = trajectory["particles_x"][-1]
        proposal = load_proposal_model(
            problem_name=problem_name,
            proposal_name=proposal_name,
            proposal_records_path=run_dir / "proposal_evaluations" / proposal_name / "proposal_records.npz",
            index=-1,
        )
        ax_top = axes[0, col]
        ax_top.scatter(particles[:, 0], particles[:, 1], s=22, alpha=0.82, color=METHOD_COLORS[method], edgecolors="none")
        decorate_axes(ax_top, problem_name)
        ax_top.set_title(METHOD_LABELS[method])

        x = np.linspace(problem.x_limits[0], problem.x_limits[1], 220)
        y = np.linspace(problem.y_limits[0], problem.y_limits[1], 220)
        X, Y = np.meshgrid(x, y, indexing="xy")
        grid = np.column_stack((X.ravel(), Y.ravel()))
        log_q = proposal.logpdf(grid).reshape(X.shape)
        finite = log_q[np.isfinite(log_q)]
        ax_bottom = axes[1, col]
        if finite.size:
            levels = np.quantile(finite, [0.70, 0.82, 0.90, 0.96, 0.99])
            levels = np.unique(levels)
            if len(levels) >= 2:
                ax_bottom.contour(X, Y, log_q, levels=levels, colors=METHOD_COLORS[method], linewidths=1.5)
        ax_bottom.scatter(particles[:, 0], particles[:, 1], s=18, alpha=0.35, color=METHOD_COLORS[method], edgecolors="none")
        decorate_axes(ax_bottom, problem_name)
    axes[0, 0].set_ylabel("x2\n\nsampler cloud")
    axes[1, 0].set_ylabel("x2\n\nproposal contours")
    save_figure(fig, output_base)


def main(args: argparse.Namespace) -> int:
    configure_matplotlib()
    config = load_suite_config(args.config)
    suite_root = args.suite_root or suite_root_from_config(ROOT, config)
    dirs = ensure_dirs(suite_root)

    sampler_rows, proposal_rows, skipped = build_time_series(suite_root, config)
    save_csv(dirs["processed"] / "sampler_time_series.csv", sampler_rows)
    save_csv(dirs["processed"] / "proposal_time_series.csv", proposal_rows)
    save_json(
        dirs["processed"] / "postprocess_manifest.json",
        {
            "suite_root": str(suite_root),
            "num_sampler_rows": len(sampler_rows),
            "num_proposal_rows": len(proposal_rows),
            "skipped_runs": skipped,
        },
    )

    hard_datasets = sorted({row["benchmark_name"] for row in sampler_rows if row["category"] == "hard"})
    soft_datasets = sorted({row["benchmark_name"] for row in sampler_rows if row["category"] in {"soft", "smoothing"}})
    agg_cfg = config["aggregation"]
    budget_levels = int(agg_cfg["budget_grid_levels"])
    runtime_levels = int(agg_cfg["runtime_grid_levels"])

    hard_sampler_grid_rows: list[dict[str, object]] = []
    hard_runtime_rows: list[dict[str, object]] = []
    for dataset in hard_datasets:
        rows = [row for row in sampler_rows if row["benchmark_name"] == dataset and row["method_name"] in HARD_METHODS]
        if not rows:
            continue
        budget_grid = geometric_grid(np.array([float(row["sampler_model_budget"]) for row in rows], dtype=float), budget_levels)
        runtime_grid = geometric_grid(np.array([float(row["runtime_sampler_sec"]) for row in rows], dtype=float), runtime_levels)
        hard_sampler_grid_rows.extend(
            aggregate_on_grid(
                rows,
                group_keys=("benchmark_name", "method_name"),
                x_key="sampler_model_budget",
                y_keys=("sliced_w2_sample_to_hard_target",),
                grid=budget_grid,
            )
        )
        hard_runtime_rows.extend(
            aggregate_on_grid(
                rows,
                group_keys=("benchmark_name", "method_name"),
                x_key="runtime_sampler_sec",
                y_keys=("sliced_w2_sample_to_hard_target",),
                grid=runtime_grid,
            )
        )

    soft_sampler_to_soft_rows: list[dict[str, object]] = []
    soft_sampler_to_hard_rows: list[dict[str, object]] = []
    soft_inside_rows: list[dict[str, object]] = []
    soft_gap_rows: list[dict[str, object]] = []
    for dataset in soft_datasets:
        rows = [row for row in sampler_rows if row["benchmark_name"] == dataset and row["method_name"] in SOFT_METHODS and row["category"] != "smoothing"]
        if not rows:
            continue
        budget_grid = geometric_grid(np.array([float(row["sampler_model_budget"]) for row in rows], dtype=float), budget_levels)
        runtime_grid = geometric_grid(np.array([float(row["runtime_sampler_sec"]) for row in rows], dtype=float), runtime_levels)
        soft_sampler_to_soft_rows.extend(
            aggregate_on_grid(
                rows,
                group_keys=("benchmark_name", "method_name"),
                x_key="sampler_model_budget",
                y_keys=("sliced_w2_sample_to_soft_target",),
                grid=budget_grid,
            )
        )
        soft_sampler_to_hard_rows.extend(
            aggregate_on_grid(
                rows,
                group_keys=("benchmark_name", "method_name"),
                x_key="sampler_model_budget",
                y_keys=("sliced_w2_sample_to_hard_target",),
                grid=budget_grid,
            )
        )
        soft_inside_rows.extend(
            aggregate_on_grid(
                rows,
                group_keys=("benchmark_name", "method_name"),
                x_key="runtime_sampler_sec",
                y_keys=("inside_failure_fraction",),
                grid=runtime_grid,
            )
        )
        soft_gap_rows.extend(
            aggregate_on_grid(
                rows,
                group_keys=("benchmark_name", "method_name"),
                x_key="sampler_model_budget",
                y_keys=("metric_soft_target_to_hard_target",),
                grid=budget_grid,
            )
        )

    hard_proposal_rows: list[dict[str, object]] = []
    soft_proposal_rows: list[dict[str, object]] = []
    hard_ess_rows: list[dict[str, object]] = []
    soft_ess_rows: list[dict[str, object]] = []
    hard_rmse_rows: list[dict[str, object]] = []
    soft_rmse_rows: list[dict[str, object]] = []
    hard_rel_rows: list[dict[str, object]] = []
    soft_rel_rows: list[dict[str, object]] = []

    for dataset in sorted({row["benchmark_name"] for row in proposal_rows}):
        hard_rows = [row for row in proposal_rows if row["benchmark_name"] == dataset and row["method_name"] in HARD_METHODS]
        if hard_rows:
            runtime_grid = geometric_grid(np.array([float(row["runtime_total_sec"]) for row in hard_rows], dtype=float), runtime_levels)
            hard_proposal_rows.extend(
                aggregate_on_grid(
                    hard_rows,
                    group_keys=("benchmark_name", "method_name"),
                    x_key="runtime_total_sec",
                    y_keys=("proposal_kl_to_hard_target",),
                    grid=runtime_grid,
                )
            )
            hard_ess_rows.extend(
                aggregate_on_grid(
                    hard_rows,
                    group_keys=("benchmark_name", "method_name"),
                    x_key="runtime_total_sec",
                    y_keys=("ess_snis",),
                    grid=runtime_grid,
                )
            )
            hard_rel_rows.extend(
                aggregate_on_grid(
                    hard_rows,
                    group_keys=("benchmark_name", "method_name"),
                    x_key="runtime_total_sec",
                    y_keys=("pf_rel_error",),
                    grid=runtime_grid,
                )
            )
            hard_rmse_rows.extend(
                aggregate_rmse_on_grid(
                    hard_rows,
                    methods=HARD_METHODS,
                    datasets=[dataset],
                    x_key="runtime_total_sec",
                    grid_levels=runtime_levels,
                )
            )
        soft_rows = [row for row in proposal_rows if row["benchmark_name"] == dataset and row["method_name"] in SOFT_METHODS and row["category"] != "smoothing"]
        if soft_rows:
            runtime_grid = geometric_grid(np.array([float(row["runtime_total_sec"]) for row in soft_rows], dtype=float), runtime_levels)
            soft_proposal_rows.extend(
                aggregate_on_grid(
                    soft_rows,
                    group_keys=("benchmark_name", "method_name"),
                    x_key="runtime_total_sec",
                    y_keys=("proposal_kl_to_hard_target",),
                    grid=runtime_grid,
                )
            )
            soft_ess_rows.extend(
                aggregate_on_grid(
                    soft_rows,
                    group_keys=("benchmark_name", "method_name"),
                    x_key="runtime_total_sec",
                    y_keys=("ess_snis",),
                    grid=runtime_grid,
                )
            )
            soft_rel_rows.extend(
                aggregate_on_grid(
                    soft_rows,
                    group_keys=("benchmark_name", "method_name"),
                    x_key="runtime_total_sec",
                    y_keys=("pf_rel_error",),
                    grid=runtime_grid,
                )
            )
            soft_rmse_rows.extend(
                aggregate_rmse_on_grid(
                    soft_rows,
                    methods=SOFT_METHODS,
                    datasets=[dataset],
                    x_key="runtime_total_sec",
                    grid_levels=runtime_levels,
                )
            )

    smoothing_rows = [row for row in proposal_rows if row["category"] == "smoothing"]
    smoothing_summary: list[dict[str, object]] = []
    if smoothing_rows:
        for value in sorted({float(json.loads(row["smoothing_params"]).get("smoothing_scale", 0.0)) for row in smoothing_rows}):
            subset = [
                row
                for row in smoothing_rows
                if math.isclose(float(json.loads(row["smoothing_params"]).get("smoothing_scale", 0.0)), value, rel_tol=1e-12)
            ]
            if not subset:
                continue
            final_runtime = max(float(row["runtime_total_sec"]) for row in subset)
            final_rows = [row for row in subset if math.isclose(float(row["runtime_total_sec"]), final_runtime, rel_tol=1e-9, abs_tol=1e-9)]
            smoothing_summary.append(
                {
                    "benchmark_name": subset[0]["benchmark_name"],
                    "method_name": subset[0]["method_name"],
                    "smoothing_scale": value,
                    "inside_failure_fraction_median": float(np.median([float(row["inside_failure_fraction"]) for row in final_rows])),
                    "ess_snis_median": float(np.median([float(row["ess_snis"]) for row in final_rows])),
                    "pf_rmse_median": float(np.sqrt(np.mean([float(row["pf_squared_error"]) for row in final_rows]))),
                    "soft_target_to_hard_target_median": float(np.median([float(row["metric_soft_target_to_hard_target"]) for row in final_rows])),
                }
            )

    save_csv(dirs["processed"] / "hard_sampler_w2_budget.csv", hard_sampler_grid_rows)
    save_csv(dirs["processed"] / "hard_sampler_w2_runtime.csv", hard_runtime_rows)
    save_csv(dirs["processed"] / "soft_sampler_w2_to_soft_budget.csv", soft_sampler_to_soft_rows)
    save_csv(dirs["processed"] / "soft_sampler_w2_to_hard_budget.csv", soft_sampler_to_hard_rows)
    save_csv(dirs["processed"] / "soft_inside_failure_runtime.csv", soft_inside_rows)
    save_csv(dirs["processed"] / "soft_target_gap_budget.csv", soft_gap_rows)
    save_csv(dirs["processed"] / "hard_proposal_runtime.csv", hard_proposal_rows)
    save_csv(dirs["processed"] / "soft_proposal_runtime.csv", soft_proposal_rows)
    save_csv(dirs["processed"] / "hard_ess_runtime.csv", hard_ess_rows)
    save_csv(dirs["processed"] / "soft_ess_runtime.csv", soft_ess_rows)
    save_csv(dirs["processed"] / "hard_rmse_runtime.csv", hard_rmse_rows)
    save_csv(dirs["processed"] / "soft_rmse_runtime.csv", soft_rmse_rows)
    save_csv(dirs["processed"] / "hard_rel_error_runtime.csv", hard_rel_rows)
    save_csv(dirs["processed"] / "soft_rel_error_runtime.csv", soft_rel_rows)
    save_csv(dirs["processed"] / "smoothing_tradeoff.csv", smoothing_summary)

    plot_multirow_runtime(
        aggregated=hard_sampler_grid_rows,
        datasets=hard_datasets,
        methods=HARD_METHODS,
        x_key="sampler_model_budget",
        y_key="sliced_w2_sample_to_hard_target",
        xlabel="Sampler model-call budget",
        ylabel="Sliced W2(sample, p_F)",
        output_base=dirs["figures"] / "group1_hard_sampler_w2_vs_budget",
    )
    plot_multirow_runtime(
        aggregated=hard_runtime_rows,
        datasets=hard_datasets,
        methods=HARD_METHODS,
        x_key="runtime_sampler_sec",
        y_key="sliced_w2_sample_to_hard_target",
        xlabel="Sampler runtime (s)",
        ylabel="Sliced W2(sample, p_F)",
        output_base=dirs["figures"] / "group1_hard_sampler_w2_vs_runtime",
    )
    plot_multirow_runtime(
        aggregated=soft_sampler_to_soft_rows,
        datasets=soft_datasets,
        methods=SOFT_METHODS,
        x_key="sampler_model_budget",
        y_key="sliced_w2_sample_to_soft_target",
        xlabel="Sampler model-call budget",
        ylabel="Sliced W2(sample, soft target)",
        output_base=dirs["figures"] / "group1_soft_sampler_w2_to_soft_vs_budget",
    )
    plot_multirow_runtime(
        aggregated=soft_sampler_to_hard_rows,
        datasets=soft_datasets,
        methods=SOFT_METHODS,
        x_key="sampler_model_budget",
        y_key="sliced_w2_sample_to_hard_target",
        xlabel="Sampler model-call budget",
        ylabel="Sliced W2(sample, p_F)",
        output_base=dirs["figures"] / "group1_soft_sampler_w2_to_hard_vs_budget",
    )
    plot_soft_decomposition(
        sample_to_soft_rows=soft_sampler_to_soft_rows,
        soft_gap_rows=soft_gap_rows,
        rmse_rows=soft_rmse_rows,
        datasets=soft_datasets,
        methods=SOFT_METHODS,
        output_base=dirs["figures"] / "group1_soft_decomposition",
    )
    plot_multirow_runtime(
        aggregated=soft_inside_rows,
        datasets=soft_datasets,
        methods=SOFT_METHODS,
        x_key="runtime_sampler_sec",
        y_key="inside_failure_fraction",
        xlabel="Sampler runtime (s)",
        ylabel="Inside-failure fraction",
        output_base=dirs["figures"] / "group5_inside_failure_fraction_vs_runtime",
    )
    plot_multirow_runtime(
        aggregated=hard_proposal_rows,
        datasets=hard_datasets,
        methods=HARD_METHODS,
        x_key="runtime_total_sec",
        y_key="proposal_kl_to_hard_target",
        xlabel="End-to-end runtime (s)",
        ylabel="Proposal KL(p_F || q)",
        output_base=dirs["figures"] / "group2_hard_proposal_kl_vs_runtime",
    )
    plot_multirow_runtime(
        aggregated=soft_proposal_rows,
        datasets=soft_datasets,
        methods=SOFT_METHODS,
        x_key="runtime_total_sec",
        y_key="proposal_kl_to_hard_target",
        xlabel="End-to-end runtime (s)",
        ylabel="Proposal KL(p_F || q)",
        output_base=dirs["figures"] / "group2_soft_proposal_kl_vs_runtime",
    )
    plot_multirow_runtime(
        aggregated=hard_ess_rows,
        datasets=hard_datasets,
        methods=HARD_METHODS,
        x_key="runtime_total_sec",
        y_key="ess_snis",
        xlabel="End-to-end runtime (s)",
        ylabel="ESS",
        output_base=dirs["figures"] / "group3_hard_ess_vs_runtime",
    )
    plot_multirow_runtime(
        aggregated=soft_ess_rows,
        datasets=soft_datasets,
        methods=SOFT_METHODS,
        x_key="runtime_total_sec",
        y_key="ess_snis",
        xlabel="End-to-end runtime (s)",
        ylabel="ESS",
        output_base=dirs["figures"] / "group3_soft_ess_vs_runtime",
    )
    plot_multirow_runtime(
        aggregated=hard_rmse_rows,
        datasets=hard_datasets,
        methods=HARD_METHODS,
        x_key="runtime_total_sec",
        y_key="pf_rmse",
        xlabel="End-to-end runtime (s)",
        ylabel="RMSE",
        output_base=dirs["figures"] / "group4_hard_rmse_vs_runtime",
        y_log=True,
    )
    plot_multirow_runtime(
        aggregated=soft_rmse_rows,
        datasets=soft_datasets,
        methods=SOFT_METHODS,
        x_key="runtime_total_sec",
        y_key="pf_rmse",
        xlabel="End-to-end runtime (s)",
        ylabel="RMSE",
        output_base=dirs["figures"] / "group4_soft_rmse_vs_runtime",
        y_log=True,
    )
    plot_multirow_runtime(
        aggregated=hard_rel_rows,
        datasets=hard_datasets,
        methods=HARD_METHODS,
        x_key="runtime_total_sec",
        y_key="pf_rel_error",
        xlabel="End-to-end runtime (s)",
        ylabel="Relative error",
        output_base=dirs["figures"] / "group4_hard_relative_error_vs_runtime",
        y_log=True,
    )
    plot_multirow_runtime(
        aggregated=soft_rel_rows,
        datasets=soft_datasets,
        methods=SOFT_METHODS,
        x_key="runtime_total_sec",
        y_key="pf_rel_error",
        xlabel="End-to-end runtime (s)",
        ylabel="Relative error",
        output_base=dirs["figures"] / "group4_soft_relative_error_vs_runtime",
        y_log=True,
    )
    plot_scatter_facets(
        rows=[row for row in proposal_rows if row["category"] == "hard"],
        datasets=hard_datasets,
        methods=HARD_METHODS,
        x_key="sliced_w2_sample_to_hard_target",
        y_key="proposal_kl_to_hard_target",
        xlabel="Sliced W2(sample, p_F)",
        ylabel="Proposal KL(p_F || q)",
        output_base=dirs["figures"] / "group2_scatter_sample_vs_proposal_quality__hard",
    )
    plot_scatter_facets(
        rows=[row for row in proposal_rows if row["category"] != "hard" and row["category"] != "smoothing"],
        datasets=soft_datasets,
        methods=SOFT_METHODS,
        x_key="sliced_w2_sample_to_soft_target",
        y_key="proposal_kl_to_hard_target",
        xlabel="Sliced W2(sample, soft target)",
        ylabel="Proposal KL(p_F || q)",
        output_base=dirs["figures"] / "group2_scatter_sample_vs_proposal_quality__soft",
    )
    plot_scatter_facets(
        rows=[row for row in proposal_rows if row["category"] == "hard"],
        datasets=hard_datasets,
        methods=HARD_METHODS,
        x_key="proposal_kl_to_hard_target",
        y_key="pf_abs_error",
        xlabel="Proposal KL(p_F || q)",
        ylabel="|Pf_hat - Pf_ref|",
        output_base=dirs["figures"] / "group3_scatter_proposal_vs_estimator_quality__hard",
        y_log=True,
    )
    plot_scatter_facets(
        rows=[row for row in proposal_rows if row["category"] != "hard" and row["category"] != "smoothing"],
        datasets=soft_datasets,
        methods=SOFT_METHODS,
        x_key="proposal_kl_to_hard_target",
        y_key="pf_abs_error",
        xlabel="Proposal KL(p_F || q)",
        ylabel="|Pf_hat - Pf_ref|",
        output_base=dirs["figures"] / "group3_scatter_proposal_vs_estimator_quality__soft",
        y_log=True,
    )

    if hard_datasets:
        plot_summary_panel(
            datasets=hard_datasets,
            methods=HARD_METHODS,
            sampler_rows=hard_runtime_rows,
            sampler_metric="sliced_w2_sample_to_hard_target",
            rmse_rows=hard_rmse_rows,
            ess_rows=hard_ess_rows,
            output_base=dirs["figures"] / "group4_hard_summary_panel",
        )
    if soft_datasets:
        plot_summary_panel(
            datasets=soft_datasets,
            methods=SOFT_METHODS,
            sampler_rows=aggregate_on_grid(
                [row for row in sampler_rows if row["category"] != "hard" and row["category"] != "smoothing"],
                group_keys=("benchmark_name", "method_name"),
                x_key="runtime_sampler_sec",
                y_keys=("sliced_w2_sample_to_soft_target",),
                grid=geometric_grid(
                    np.array(
                        [
                            float(row["runtime_sampler_sec"])
                            for row in sampler_rows
                            if row["category"] != "hard" and row["category"] != "smoothing"
                        ],
                        dtype=float,
                    ),
                    runtime_levels,
                ),
            ),
            sampler_metric="sliced_w2_sample_to_soft_target",
            rmse_rows=soft_rmse_rows,
            ess_rows=soft_ess_rows,
            output_base=dirs["figures"] / "group4_soft_summary_panel",
        )

    hard_weight_benchmark = config["figure_settings"]["hard_weight_benchmark"]
    soft_weight_benchmark = config["figure_settings"]["soft_weight_benchmark"]
    plot_weight_degeneracy(
        rows=[row for row in proposal_rows if row["category"] == "hard"],
        benchmark=hard_weight_benchmark,
        methods=HARD_METHODS,
        output_base=dirs["figures"] / f"group3_weight_degeneracy__hard__{hard_weight_benchmark}",
    )
    plot_weight_degeneracy(
        rows=[row for row in proposal_rows if row["category"] != "hard" and row["category"] != "smoothing"],
        benchmark=soft_weight_benchmark,
        methods=SOFT_METHODS,
        output_base=dirs["figures"] / f"group3_weight_degeneracy__soft__{soft_weight_benchmark}",
    )

    if smoothing_summary:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
        panels = [
            ("soft_target_to_hard_target_median", "Soft-target gap"),
            ("inside_failure_fraction_median", "Inside-failure fraction"),
            ("ess_snis_median", "ESS"),
            ("pf_rmse_median", "RMSE"),
        ]
        x = np.array([row["smoothing_scale"] for row in smoothing_summary], dtype=float)
        for ax, (metric, ylabel) in zip(axes.flat, panels):
            y = np.array([row[metric] for row in smoothing_summary], dtype=float)
            ax.plot(x, y, color=METHOD_COLORS["aldi_gradient_free"], marker="o", linewidth=2.2)
            ax.set_xlabel("Smoothing scale")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            if ylabel in {"RMSE"}:
                positive = [value for value in y if value > 0.0]
                if positive:
                    ax.set_yscale("log")
        save_figure(fig, dirs["figures"] / "group5_smoothing_tradeoff")

    soft_geom = config["figure_settings"]["soft_geometry_benchmark"]
    hard_geom = config["figure_settings"]["hard_geometry_benchmark"]
    benchmark_to_problem = {}
    for row in sampler_rows:
        benchmark_to_problem.setdefault(row["benchmark_name"], row["problem_name"])
    if soft_geom in benchmark_to_problem:
        plot_geometry_comparison(
            rows=[row for row in proposal_rows if row["category"] != "hard" and row["category"] != "smoothing"],
            benchmark=soft_geom,
            problem_name=benchmark_to_problem[soft_geom],
            methods=SOFT_METHODS,
            proposal_name=config["proposal"]["name"],
            output_base=dirs["figures"] / f"group6_soft_geometry__{soft_geom}",
        )
    if hard_geom in benchmark_to_problem:
        plot_geometry_comparison(
            rows=[row for row in proposal_rows if row["category"] == "hard"],
            benchmark=hard_geom,
            problem_name=benchmark_to_problem[hard_geom],
            methods=HARD_METHODS,
            proposal_name=config["proposal"]["name"],
            output_base=dirs["figures"] / f"group6_hard_geometry__{hard_geom}",
        )

    fairness_note = "\n".join(
        [
            "# Fairness Audit",
            "",
            "- Proposal fitting is held fixed across methods via the shared defensive Gaussian pipeline.",
            "- Hard-target figures use a shared hard-reference sample and a shared fixed projection set per benchmark.",
            "- Soft-target sampler figures use the same hard reference plus method-specific soft references defined by each method's existing target law.",
            "- Runtime curves are aggregated on common geometric runtime grids with per-seed interpolation.",
            "- Budget curves use sampler model-call budgets derived from saved cost counters.",
            "- No sampler algorithms or metric definitions were changed in this sweep harness.",
        ]
    )
    (dirs["processed"] / "fairness_audit.md").write_text(fairness_note + "\n")

    summary_lines = [
        "# Overnight Sweep Summary",
        "",
        f"- Suite root: `{suite_root}`",
        f"- Hard datasets: {', '.join(hard_datasets) if hard_datasets else 'none'}",
        f"- Soft datasets: {', '.join(soft_datasets) if soft_datasets else 'none'}",
        f"- Processed sampler rows: {len(sampler_rows)}",
        f"- Processed proposal rows: {len(proposal_rows)}",
        f"- Skipped incomplete runs: {len(skipped)}",
        "",
        "Recommended report figures:",
        "- `group1_hard_sampler_w2_vs_budget`",
        "- `group1_soft_sampler_w2_to_hard_vs_budget`",
        "- `group2_soft_proposal_kl_vs_runtime`",
        "- `group3_weight_degeneracy__soft__...`",
        "- `group4_hard_summary_panel` and `group4_soft_summary_panel`",
        "- `group5_smoothing_tradeoff`",
    ]
    (dirs["figures"] / "summary.md").write_text("\n".join(summary_lines) + "\n")

    print(f"[done] suite_root={suite_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
