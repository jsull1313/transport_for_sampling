#!/usr/bin/env python3

from __future__ import annotations

import csv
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

from transport_sampling.proposals.defensive_gaussian import DefensiveGaussianProposalModel
from transport_sampling.proposals.gaussian import GaussianProposalModel
from transport_sampling.registry import PROBLEM_REGISTRY


METHOD_ORDER = ["local_reflected_euler", "projected_ula", "mamla"]
METHOD_LABELS = {
    "local_reflected_euler": "Local reflected Euler",
    "projected_ula": "Projected ULA",
    "mamla": "MAMLA",
}
METHOD_COLORS = {
    "local_reflected_euler": "#14746f",
    "projected_ula": "#355070",
    "mamla": "#9b2226",
}
METHOD_MARKERS = {
    "local_reflected_euler": "o",
    "projected_ula": "s",
    "mamla": "^",
}


def latest_benchmark_dir() -> Path:
    roots = list(Path("results/benchmarks").glob("sampler_comparison_reflected_vs_projected_vs_mamla__*"))
    if not roots:
        raise FileNotFoundError("No completed benchmark directory found.")
    return max(roots, key=lambda path: path.stat().st_mtime)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_csv(path: Path, rows: list[dict[str, object]]) -> None:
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


def method_sort_key(name: str) -> tuple[int, str]:
    return (METHOD_ORDER.index(name), name) if name in METHOD_ORDER else (999, name)


def aggregate_rows(
    rows: list[dict[str, str]],
    *,
    dataset: str,
    method: str,
    x_key: str,
    y_key: str,
    extra_metrics: tuple[str, ...] = (),
) -> list[dict[str, float | str]]:
    filtered = [row for row in rows if row["dataset"] == dataset and row["sampler"] == method]
    grouped: dict[float, list[dict[str, str]]] = {}
    for row in filtered:
        grouped.setdefault(float(row["time"]), []).append(row)

    aggregated: list[dict[str, float | str]] = []
    for time_value in sorted(grouped):
        block = grouped[time_value]
        x_values = np.array([float(row[x_key]) for row in block], dtype=float)
        y_values = np.array([float(row[y_key]) for row in block], dtype=float)
        out: dict[str, float | str] = {
            "dataset": dataset,
            "sampler": method,
            "time": time_value,
            x_key: float(np.median(x_values)),
            f"{y_key}_median": float(np.median(y_values)),
            f"{y_key}_q25": float(np.quantile(y_values, 0.25)),
            f"{y_key}_q75": float(np.quantile(y_values, 0.75)),
            "num_repeats": float(len(block)),
        }
        for metric in extra_metrics:
            values = np.array([float(row[metric]) for row in block], dtype=float)
            out[f"{metric}_median"] = float(np.median(values))
            out[f"{metric}_q25"] = float(np.quantile(values, 0.25))
            out[f"{metric}_q75"] = float(np.quantile(values, 0.75))
        aggregated.append(out)
    return aggregated


def aggregate_rmse(rows: list[dict[str, str]], *, dataset: str, method: str) -> list[dict[str, float | str]]:
    filtered = [row for row in rows if row["dataset"] == dataset and row["sampler"] == method]
    grouped: dict[float, list[dict[str, str]]] = {}
    for row in filtered:
        grouped.setdefault(float(row["time"]), []).append(row)
    aggregated: list[dict[str, float | str]] = []
    for time_value in sorted(grouped):
        block = grouped[time_value]
        estimates = np.array([float(row["proposal_pf_estimate"]) for row in block], dtype=float)
        errors = np.array([float(row["proposal_pf_abs_error"]) for row in block], dtype=float)
        runtime = np.median([float(row["end_to_end_wall_seconds"]) for row in block])
        rmse = float(np.sqrt(np.mean(errors**2)))
        variance = float(np.var(estimates))
        aggregated.append(
            {
                "dataset": dataset,
                "sampler": method,
                "time": time_value,
                "end_to_end_wall_seconds": float(runtime),
                "pf_rmse": rmse,
                "pf_variance": variance,
                "num_repeats": float(len(block)),
            }
        )
    return aggregated


def save_figure(fig: plt.Figure, output_base: Path) -> None:
    fig.savefig(output_base.with_suffix(".png"), dpi=240, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def maybe_log_axis(ax: plt.Axes, values: list[float], axis: str) -> None:
    positive = [value for value in values if np.isfinite(value) and value > 0.0]
    if not positive:
        return
    if max(positive) / min(positive) >= 20.0:
        if axis == "x":
            ax.set_xscale("log")
        elif axis == "y":
            ax.set_yscale("log")


def plot_single_metric(
    *,
    aggregated_map: dict[str, list[dict[str, float | str]]],
    dataset: str,
    x_key: str,
    y_key: str,
    xlabel: str,
    ylabel: str,
    title: str,
    output_base: Path,
    y_log: bool = False,
) -> list[dict[str, object]]:
    fig, ax = plt.subplots(figsize=(7.0, 5.0), constrained_layout=True)
    plotted_rows: list[dict[str, object]] = []
    x_all: list[float] = []
    y_all: list[float] = []
    for method in METHOD_ORDER:
        rows = aggregated_map.get(method, [])
        if not rows:
            continue
        x = np.array([float(row[x_key]) for row in rows], dtype=float)
        y = np.array([float(row[f"{y_key}_median"]) for row in rows], dtype=float)
        y25 = np.array([float(row[f"{y_key}_q25"]) for row in rows], dtype=float)
        y75 = np.array([float(row[f"{y_key}_q75"]) for row in rows], dtype=float)
        ax.plot(
            x,
            y,
            color=METHOD_COLORS[method],
            marker=METHOD_MARKERS[method],
            linewidth=2.2,
            label=METHOD_LABELS[method],
        )
        ax.fill_between(x, y25, y75, color=METHOD_COLORS[method], alpha=0.16)
        x_all.extend(x.tolist())
        y_all.extend(y.tolist())
        for row in rows:
            plotted_rows.append(row)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.22)
    ax.legend(loc="best")
    maybe_log_axis(ax, x_all, "x")
    if y_log:
        positive = [value for value in y_all if value > 0.0]
        if positive:
            ax.set_yscale("log")
    else:
        maybe_log_axis(ax, y_all, "y")
    save_figure(fig, output_base)
    return plotted_rows


def load_defensive_proposal(problem_name: str, proposal_records_path: Path, index: int = -1) -> DefensiveGaussianProposalModel:
    problem = PROBLEM_REGISTRY[problem_name]()
    records = np.load(proposal_records_path)
    primary = GaussianProposalModel(
        problem=problem,
        coordinate_system="state",
        mean=records["primary_mean"][index],
        covariance=records["primary_covariance"][index],
        regularization=float(records["primary_regularization"][index]),
    )
    broad = GaussianProposalModel(
        problem=problem,
        coordinate_system="state",
        mean=records["broad_mean"][index],
        covariance=records["broad_covariance"][index],
        regularization=float(records["broad_regularization"][index]),
    )
    return DefensiveGaussianProposalModel(
        problem=problem,
        coordinate_system="state",
        primary=primary,
        broad=broad,
        mixing_weight=float(records["mixing_weight"][index]),
    )


def representative_run(proposal_rows: list[dict[str, str]], dataset: str, method: str) -> Path:
    filtered = [row for row in proposal_rows if row["dataset"] == dataset and row["sampler"] == method]
    if not filtered:
        raise ValueError(f"No proposal rows for dataset={dataset}, method={method}")
    final_time = max(float(row["time"]) for row in filtered)
    final_rows = [row for row in filtered if math.isclose(float(row["time"]), final_time)]
    median_error = float(np.median([float(row["proposal_pf_abs_error"]) for row in final_rows]))
    chosen = min(final_rows, key=lambda row: abs(float(row["proposal_pf_abs_error"]) - median_error))
    return Path(chosen["run_dir"])


def decorate_axes(ax: plt.Axes, problem_name: str) -> None:
    problem = PROBLEM_REGISTRY[problem_name]()
    boundary = problem.domain_curve()
    ax.plot(boundary[:, 0], boundary[:, 1], linewidth=2.0, color="#0f172a")
    ax.set_xlim(*problem.x_limits)
    ax.set_ylim(*problem.y_limits)
    ax.set_aspect("equal")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")


def plot_geometry(dataset: str, problem_name: str, proposal_rows: list[dict[str, str]], output_base: Path) -> None:
    methods = [method for method in METHOD_ORDER if any(row["dataset"] == dataset and row["sampler"] == method for row in proposal_rows)]
    problem = PROBLEM_REGISTRY[problem_name]()
    fig, axes = plt.subplots(2, len(methods), figsize=(5.2 * len(methods), 8.8), constrained_layout=True)
    axes = np.atleast_2d(axes)

    for col, method in enumerate(methods):
        run_dir = representative_run(proposal_rows, dataset, method)
        trajectory = np.load(run_dir / "sampler_data" / "trajectory.npz")
        particles = trajectory["particles_x"][-1]
        subset = particles

        ax_top = axes[0, col]
        ax_top.scatter(
            subset[:, 0],
            subset[:, 1],
            s=20,
            alpha=0.82,
            color=METHOD_COLORS[method],
            edgecolors="none",
        )
        decorate_axes(ax_top, problem_name)
        ax_top.set_title(METHOD_LABELS[method])

        proposal = load_defensive_proposal(
            problem_name,
            run_dir / "proposal_evaluations" / "defensive_gaussian" / "proposal_records.npz",
            index=-1,
        )
        x = np.linspace(problem.x_limits[0], problem.x_limits[1], 220)
        y = np.linspace(problem.y_limits[0], problem.y_limits[1], 220)
        X, Y = np.meshgrid(x, y, indexing="xy")
        grid = np.column_stack((X.ravel(), Y.ravel()))
        log_q = proposal.logpdf(grid).reshape(X.shape)
        finite = log_q[np.isfinite(log_q)]
        if finite.size:
            levels = np.quantile(finite, [0.70, 0.82, 0.90, 0.96, 0.99])
            levels = np.unique(levels)
            if len(levels) >= 2:
                axes[1, col].contour(X, Y, log_q, levels=levels, colors=METHOD_COLORS[method], linewidths=1.3)
        axes[1, col].scatter(
            subset[:, 0],
            subset[:, 1],
            s=16,
            alpha=0.42,
            color=METHOD_COLORS[method],
            edgecolors="none",
        )
        decorate_axes(axes[1, col], problem_name)

    axes[0, 0].set_ylabel("x2\n\nsampler cloud")
    axes[1, 0].set_ylabel("x2\n\nproposal contours")
    fig.suptitle(f"{dataset}: geometry comparison", y=1.02)
    save_figure(fig, output_base)


def plot_summary_panel(
    *,
    datasets: list[str],
    problem_names: dict[str, str],
    sampler_w2: dict[str, dict[str, list[dict[str, float | str]]]],
    pf_error: dict[str, dict[str, list[dict[str, float | str]]]],
    ess: dict[str, dict[str, list[dict[str, float | str]]]],
    output_base: Path,
) -> None:
    fig, axes = plt.subplots(len(datasets), 3, figsize=(18, 5.0 * len(datasets)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for row_index, dataset in enumerate(datasets):
        panels = [
            (sampler_w2[dataset], "sampler_wall_seconds", "sample_sliced_w2", "Sampler runtime (s)", "point-cloud sliced W2", False),
            (pf_error[dataset], "end_to_end_wall_seconds", "proposal_pf_abs_error", "Total runtime (s)", r"$|\hat P_f - P_{f,\mathrm{ref}}|$", True),
            (ess[dataset], "end_to_end_wall_seconds", "proposal_pf_ess", "Total runtime (s)", "ESS", False),
        ]
        for col_index, (aggregated_map, x_key, y_key, xlabel, ylabel, ylog) in enumerate(panels):
            ax = axes[row_index, col_index]
            x_all: list[float] = []
            y_all: list[float] = []
            for method in METHOD_ORDER:
                rows = aggregated_map.get(method, [])
                if not rows:
                    continue
                x = np.array([float(row[x_key]) for row in rows], dtype=float)
                y = np.array([float(row[f"{y_key}_median"]) for row in rows], dtype=float)
                y25 = np.array([float(row[f"{y_key}_q25"]) for row in rows], dtype=float)
                y75 = np.array([float(row[f"{y_key}_q75"]) for row in rows], dtype=float)
                ax.plot(x, y, color=METHOD_COLORS[method], marker=METHOD_MARKERS[method], linewidth=2.0, label=METHOD_LABELS[method])
                ax.fill_between(x, y25, y75, color=METHOD_COLORS[method], alpha=0.15)
                x_all.extend(x.tolist())
                y_all.extend(y.tolist())
            ax.grid(alpha=0.22)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            if row_index == 0:
                ax.set_title(["Sampler W2", "Pf absolute error", "ESS"][col_index])
            if col_index == 0:
                ax.text(-0.32, 0.5, dataset, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=14)
            maybe_log_axis(ax, x_all, "x")
            if ylog:
                positive = [value for value in y_all if value > 0.0]
                if positive:
                    ax.set_yscale("log")
            else:
                maybe_log_axis(ax, y_all, "y")
    axes[0, -1].legend(loc="best")
    fig.suptitle("Core benchmark summary", y=1.01)
    save_figure(fig, output_base)


def write_notes(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    configure_matplotlib()
    benchmark_dir = latest_benchmark_dir()
    figures_dir = benchmark_dir / "figures_core"
    plotted_dir = figures_dir / "plotted_data"
    ensure_dir(figures_dir)
    ensure_dir(plotted_dir)

    sampler_rows = read_csv_rows(benchmark_dir / "csv" / "sampler_time_series.csv")
    proposal_rows = read_csv_rows(benchmark_dir / "csv" / "proposal_time_series.csv")

    datasets = sorted(set(row["dataset"] for row in sampler_rows))
    problem_name_map = {
        "hard_parabola": "hard_parabola",
        "hard_parabola_rare": "hard_parabola_rare",
        "hard_saddle": "hard_saddle",
    }
    found_methods = sorted(set(row["sampler"] for row in sampler_rows), key=method_sort_key)

    sampler_metric_available = "sample_sliced_w2" in sampler_rows[0]
    proposal_kl_available = "proposal_kl_pi_to_q" in proposal_rows[0]
    pf_error_available = "proposal_pf_abs_error" in proposal_rows[0]
    ess_available = "proposal_pf_ess" in proposal_rows[0]
    rmse_available = "proposal_pf_estimate" in proposal_rows[0]

    skipped: list[str] = []
    notes: list[str] = [
        f"- Benchmark directory: `{benchmark_dir}`",
        f"- Datasets: `{', '.join(datasets)}`",
        f"- Methods (ordered): `{', '.join(found_methods)}`",
        f"- Available metrics: point-cloud sliced W2={sampler_metric_available}, proposal KL={proposal_kl_available}, Pf abs error={pf_error_available}, ESS={ess_available}, repeated-run RMSE/variance={rmse_available}",
        "- Cost columns used: sampler-only runtime=`sampler_wall_seconds`, total runtime=`end_to_end_wall_seconds`, budgets=`sampler_model_budget`, `proposal_model_budget`, `end_to_end_model_budget`",
        "",
        "## Figure inventory",
    ]

    sampler_w2_agg: dict[str, dict[str, list[dict[str, float | str]]]] = {}
    proposal_kl_agg: dict[str, dict[str, list[dict[str, float | str]]]] = {}
    pf_error_agg: dict[str, dict[str, list[dict[str, float | str]]]] = {}
    ess_agg: dict[str, dict[str, list[dict[str, float | str]]]] = {}
    rmse_agg: dict[str, dict[str, list[dict[str, float | str]]]] = {}

    for dataset in datasets:
        sampler_w2_agg[dataset] = {}
        proposal_kl_agg[dataset] = {}
        pf_error_agg[dataset] = {}
        ess_agg[dataset] = {}
        rmse_agg[dataset] = {}
        methods_here = [method for method in METHOD_ORDER if any(row["dataset"] == dataset and row["sampler"] == method for row in sampler_rows)]
        for method in methods_here:
            if sampler_metric_available:
                sampler_w2_agg[dataset][method] = aggregate_rows(
                    sampler_rows,
                    dataset=dataset,
                    method=method,
                    x_key="sampler_wall_seconds",
                    y_key="sample_sliced_w2",
                )
            if proposal_kl_available:
                proposal_kl_agg[dataset][method] = aggregate_rows(
                    proposal_rows,
                    dataset=dataset,
                    method=method,
                    x_key="end_to_end_wall_seconds",
                    y_key="proposal_kl_pi_to_q",
                )
            if pf_error_available:
                pf_error_agg[dataset][method] = aggregate_rows(
                    proposal_rows,
                    dataset=dataset,
                    method=method,
                    x_key="end_to_end_wall_seconds",
                    y_key="proposal_pf_abs_error",
                )
            if ess_available:
                ess_agg[dataset][method] = aggregate_rows(
                    proposal_rows,
                    dataset=dataset,
                    method=method,
                    x_key="end_to_end_wall_seconds",
                    y_key="proposal_pf_ess",
                )
            if rmse_available:
                rmse_agg[dataset][method] = aggregate_rmse(proposal_rows, dataset=dataset, method=method)

        if sampler_metric_available:
            rows = plot_single_metric(
                aggregated_map=sampler_w2_agg[dataset],
                dataset=dataset,
                x_key="sampler_wall_seconds",
                y_key="sample_sliced_w2",
                xlabel="Sampler-only runtime (s)",
                ylabel="point-cloud sliced W2",
                title=f"{dataset}: point-cloud sliced W2 vs runtime",
                output_base=figures_dir / f"core_sampler_w2_vs_runtime__{dataset}",
            )
            save_csv(plotted_dir / f"core_sampler_w2_vs_runtime__{dataset}.csv", rows)
            notes.append(f"- `core_sampler_w2_vs_runtime__{dataset}`: median and IQR of point-cloud sliced W2 versus sampler-only runtime.")
        else:
            skipped.append(f"core_sampler_w2_vs_runtime__{dataset}: missing sample_sliced_w2")

        if proposal_kl_available:
            rows = plot_single_metric(
                aggregated_map=proposal_kl_agg[dataset],
                dataset=dataset,
                x_key="end_to_end_wall_seconds",
                y_key="proposal_kl_pi_to_q",
                xlabel="End-to-end runtime (s)",
                ylabel=r"proposal KL$(\pi \,\|\, q)$",
                title=f"{dataset}: proposal KL vs runtime",
                output_base=figures_dir / f"core_proposal_kl_vs_runtime__{dataset}",
            )
            save_csv(plotted_dir / f"core_proposal_kl_vs_runtime__{dataset}.csv", rows)
            notes.append(f"- `core_proposal_kl_vs_runtime__{dataset}`: median and IQR of proposal KL versus total runtime.")
        else:
            skipped.append(f"core_proposal_kl_vs_runtime__{dataset}: missing proposal_kl_pi_to_q")

        if pf_error_available:
            rows = plot_single_metric(
                aggregated_map=pf_error_agg[dataset],
                dataset=dataset,
                x_key="end_to_end_wall_seconds",
                y_key="proposal_pf_abs_error",
                xlabel="End-to-end runtime (s)",
                ylabel=r"$|\hat P_f - P_{f,\mathrm{ref}}|$",
                title=f"{dataset}: Pf absolute error vs runtime",
                output_base=figures_dir / f"core_pf_error_vs_runtime__{dataset}",
                y_log=True,
            )
            save_csv(plotted_dir / f"core_pf_error_vs_runtime__{dataset}.csv", rows)
            notes.append(f"- `core_pf_error_vs_runtime__{dataset}`: median and IQR of absolute Pf error versus total runtime.")
        else:
            skipped.append(f"core_pf_error_vs_runtime__{dataset}: missing proposal_pf_abs_error")

        if ess_available:
            rows = plot_single_metric(
                aggregated_map=ess_agg[dataset],
                dataset=dataset,
                x_key="end_to_end_wall_seconds",
                y_key="proposal_pf_ess",
                xlabel="End-to-end runtime (s)",
                ylabel="ESS",
                title=f"{dataset}: ESS vs runtime",
                output_base=figures_dir / f"core_ess_vs_runtime__{dataset}",
            )
            save_csv(plotted_dir / f"core_ess_vs_runtime__{dataset}.csv", rows)
            notes.append(f"- `core_ess_vs_runtime__{dataset}`: median and IQR of SNIS ESS versus total runtime.")
        else:
            skipped.append(f"core_ess_vs_runtime__{dataset}: missing proposal_pf_ess")

        if rmse_available:
            fig, ax = plt.subplots(figsize=(7.0, 5.0), constrained_layout=True)
            rmse_rows_out: list[dict[str, object]] = []
            x_all: list[float] = []
            y_all: list[float] = []
            for method in METHOD_ORDER:
                rows = rmse_agg[dataset].get(method, [])
                if not rows:
                    continue
                x = np.array([float(row["end_to_end_wall_seconds"]) for row in rows], dtype=float)
                y = np.array([float(row["pf_rmse"]) for row in rows], dtype=float)
                ax.plot(x, y, color=METHOD_COLORS[method], marker=METHOD_MARKERS[method], linewidth=2.2, label=METHOD_LABELS[method])
                x_all.extend(x.tolist())
                y_all.extend(y.tolist())
                rmse_rows_out.extend(rows)
            ax.set_title(f"{dataset}: Pf RMSE vs runtime")
            ax.set_xlabel("End-to-end runtime (s)")
            ax.set_ylabel(r"RMSE$(\hat P_f)$")
            ax.grid(alpha=0.22)
            ax.legend(loc="best")
            maybe_log_axis(ax, x_all, "x")
            positive = [value for value in y_all if value > 0.0]
            if positive:
                ax.set_yscale("log")
            save_figure(fig, figures_dir / f"core_pf_variance_vs_runtime__{dataset}")
            save_csv(plotted_dir / f"core_pf_variance_vs_runtime__{dataset}.csv", rmse_rows_out)
            notes.append(f"- `core_pf_variance_vs_runtime__{dataset}`: repeated-run RMSE of the Pf estimator versus total runtime.")
        else:
            skipped.append(f"core_pf_variance_vs_runtime__{dataset}: repeated-run RMSE could not be aggregated from saved proposal rows")

        plot_geometry(
            dataset,
            problem_name_map[dataset],
            proposal_rows,
            figures_dir / f"core_geometry_comparison__{dataset}",
        )
        notes.append(f"- `core_geometry_comparison__{dataset}`: top row shows representative sampler clouds, bottom row shows the matched defensive-proposal contours.")

    plot_summary_panel(
        datasets=datasets,
        problem_names=problem_name_map,
        sampler_w2=sampler_w2_agg,
        pf_error=pf_error_agg,
        ess=ess_agg,
        output_base=figures_dir / "core_summary_panel",
    )
    notes.append("- `core_summary_panel`: the main headline figure with rows=datasets and columns for sampler W2, Pf absolute error, and ESS versus runtime.")

    write_notes(figures_dir / "figure_notes.md", notes)

    summary_lines = [
        "# Core Benchmark Figure Summary",
        "",
        f"- Benchmark directory: `{benchmark_dir}`",
        f"- figures_core directory: `{figures_dir}`",
        f"- Datasets: `{', '.join(datasets)}`",
        f"- Methods: `{', '.join(found_methods)}`",
        "",
        "## Interpretation",
    ]

    dataset_summary_rows = read_csv_rows(benchmark_dir / "csv" / "dataset_summary.csv")
    overall_rows = read_csv_rows(benchmark_dir / "csv" / "overall_summary.csv")

    best_w2 = min(
        [row for row in overall_rows if row["sampler"] in {"local_reflected_euler", "projected_ula"}],
        key=lambda row: float(row["median_point_cloud_w2"]) / max(float(row["median_sampler_runtime_seconds"]), 1.0e-12),
    )["sampler"]
    best_pf = min(
        [row for row in overall_rows if row["sampler"] in {"local_reflected_euler", "projected_ula", "mamla"}],
        key=lambda row: float(row["median_pf_abs_error"]) * max(float(row["median_end_to_end_runtime_seconds"]), 1.0e-12),
    )["sampler"]
    kl_error_pairs = [
        (float(row["proposal_kl_pi_to_q"]), float(row["proposal_pf_abs_error"]))
        for row in proposal_rows
        if row.get("proposal_kl_pi_to_q") and row.get("proposal_pf_abs_error")
    ]
    ess_error_pairs = [
        (float(row["proposal_pf_ess"]), float(row["proposal_pf_abs_error"]))
        for row in proposal_rows
        if row.get("proposal_pf_ess") and row.get("proposal_pf_abs_error")
    ]
    kl_corr = float(np.corrcoef([a for a, _ in kl_error_pairs], [b for _, b in kl_error_pairs])[0, 1]) if len(kl_error_pairs) >= 2 else float("nan")
    ess_corr = float(np.corrcoef([a for a, _ in ess_error_pairs], [b for _, b in ess_error_pairs])[0, 1]) if len(ess_error_pairs) >= 2 else float("nan")
    summary_lines.extend(
        [
            f"1. Best point-cloud W2 per unit runtime: `{best_w2}`.",
            f"2. Best Pf error per unit runtime: `{best_pf}`.",
            f"3. Proposal KL {'tracks Pf accuracy only loosely' if abs(kl_corr) < 0.6 else 'tracks Pf accuracy reasonably well'} (correlation `{kl_corr:.3f}`).",
            f"4. ESS {'tracks final estimator quality only imperfectly' if abs(ess_corr) < 0.6 else 'tracks final estimator quality reasonably well'} (correlation `{ess_corr:.3f}`).",
            "5. The figure to treat as the main figure in the report is `core_summary_panel`.",
            "",
        ]
    )
    if skipped:
        summary_lines.extend(["## Skipped figures", ""])
        for item in skipped:
            summary_lines.append(f"- {item}")
    else:
        summary_lines.extend(["## Skipped figures", "", "- None"])
    write_notes(figures_dir / "summary.md", summary_lines)

    print(f"benchmark_dir={benchmark_dir}")
    print(f"datasets={datasets}")
    print(f"methods={found_methods}")
    print(
        "available_metrics="
        f"point-cloud sliced W2={sampler_metric_available}, "
        f"proposal KL={proposal_kl_available}, "
        f"Pf absolute error={pf_error_available}, "
        f"ESS={ess_available}, "
        f"repeated-run variance/RMSE={rmse_available}"
    )
    print(
        "available_cost_columns="
        "sampler-only runtime=sampler_wall_seconds, "
        "total runtime=end_to_end_wall_seconds, "
        "model-call budget=sampler_model_budget|proposal_model_budget|end_to_end_model_budget"
    )
    print(f"figures_core={figures_dir}")


if __name__ == "__main__":
    main()
