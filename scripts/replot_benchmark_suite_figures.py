#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transport_sampling.benchmarking import (
    _plot_geometry_panels as plot_hard_geometry,
    _plot_metric_grid as plot_hard_metric_grid,
    _plot_weight_concentration,
)
from transport_sampling.proposals.base import ProposalFitter
from transport_sampling.registry import PROPOSAL_REGISTRY
from transport_sampling.soft_benchmarking import (
    METHOD_ORDER as SOFT_METHOD_ORDER,
    _plot_geometry_panels as plot_soft_geometry,
    _plot_metric_grid as plot_soft_metric_grid,
)


def read_csv_rows(path: Path) -> list[dict[str, object]]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def replot_hard(benchmark_dir: Path) -> None:
    figures_dir = benchmark_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    sampler_rows = read_csv_rows(benchmark_dir / "csv" / "sampler_time_series.csv")
    proposal_rows = read_csv_rows(benchmark_dir / "csv" / "proposal_time_series.csv")

    plot_hard_metric_grid(
        sampler_rows,
        output_path=figures_dir / "sample_w2_vs_sampler_runtime.png",
        x_key="sampler_wall_seconds",
        y_key="sample_sliced_w2",
        ylabel="point-cloud sliced W2",
        title="Point-cloud sliced W2 vs sampler-only wall-clock runtime",
    )
    plot_hard_metric_grid(
        sampler_rows,
        output_path=figures_dir / "sample_w2_vs_sampler_budget.png",
        x_key="sampler_model_budget",
        y_key="sample_sliced_w2",
        ylabel="point-cloud sliced W2",
        title="Point-cloud sliced W2 vs sampler-only counted model-call budget",
    )
    plot_hard_metric_grid(
        proposal_rows,
        output_path=figures_dir / "proposal_kl_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_kl_pi_to_q",
        ylabel=r"proposal KL(pi || q)",
        title="Proposal KL versus end-to-end wall-clock runtime",
    )
    plot_hard_metric_grid(
        proposal_rows,
        output_path=figures_dir / "proposal_kl_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_kl_pi_to_q",
        ylabel=r"proposal KL(pi || q)",
        title="Proposal KL versus end-to-end counted model-call budget",
    )
    plot_hard_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_abs_error_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_abs_error",
        ylabel=r"$|\hat P_f - P_{f,\mathrm{ref}}|$",
        title="Failure-probability absolute error versus end-to-end wall-clock runtime",
    )
    plot_hard_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_abs_error_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_pf_abs_error",
        ylabel=r"$|\hat P_f - P_{f,\mathrm{ref}}|$",
        title="Failure-probability absolute error versus end-to-end counted model-call budget",
    )
    plot_hard_metric_grid(
        proposal_rows,
        output_path=figures_dir / "ess_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_ess",
        ylabel="SNIS ESS",
        title="SNIS ESS versus end-to-end wall-clock runtime",
    )
    plot_hard_metric_grid(
        proposal_rows,
        output_path=figures_dir / "ess_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_pf_ess",
        ylabel="SNIS ESS",
        title="SNIS ESS versus end-to-end counted model-call budget",
    )
    plot_hard_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_rmse_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_rmse",
        ylabel="RMSE of $\\hat P_f$",
        title="Repeated-run RMSE of the failure estimator versus end-to-end wall-clock runtime",
    )

    proposal_fitter: ProposalFitter = PROPOSAL_REGISTRY["defensive_gaussian"](
        coordinate_system="state",
        regularization=1.0e-6,
        broad_inflation=4.0,
        mixing_weight=0.05,
    )
    dataset_specs = [
        ("hard_parabola", "hard_parabola", ["local_reflected_euler", "projected_ula"]),
        ("hard_parabola_rare", "hard_parabola_rare", ["local_reflected_euler", "projected_ula"]),
        ("hard_saddle", "hard_saddle", ["local_reflected_euler", "projected_ula", "mamla"]),
    ]
    for benchmark_name, problem_name, sampler_names in dataset_specs:
        available = [
            sampler_name
            for sampler_name in sampler_names
            if any(row["dataset"] == benchmark_name and row["sampler"] == sampler_name for row in proposal_rows)
        ]
        if not available:
            continue
        plot_hard_geometry(
            benchmark_name=benchmark_name,
            problem_name=problem_name,
            sampler_names=available,
            proposal_rows=proposal_rows,
            proposal_fitter=proposal_fitter,
            output_cloud_path=figures_dir / f"{benchmark_name}_sampler_clouds.png",
            output_proposal_path=figures_dir / f"{benchmark_name}_proposal_contours.png",
        )
        _plot_weight_concentration(
            benchmark_name=benchmark_name,
            problem_name=problem_name,
            sampler_names=available,
            proposal_rows=proposal_rows,
            proposal_fitter=proposal_fitter,
            output_path=figures_dir / f"{benchmark_name}_weight_concentration.png",
        )


def replot_soft(benchmark_dir: Path) -> None:
    figures_dir = benchmark_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    proposal_rows = read_csv_rows(benchmark_dir / "csv" / "proposal_time_series.csv")
    sampler_rows = read_csv_rows(benchmark_dir / "csv" / "sampler_time_series.csv")

    grouped: dict[tuple[str, str, float], list[dict[str, object]]] = {}
    for row in proposal_rows:
        key = (str(row["dataset"]), str(row["sampler"]), float(row["time"]))
        grouped.setdefault(key, []).append(row)
    for block in grouped.values():
        abs_errors = [float(row["proposal_pf_abs_error"]) for row in block]
        estimates = [float(row["proposal_pf_estimate"]) for row in block]
        rmse = (sum(value * value for value in abs_errors) / len(abs_errors)) ** 0.5
        variance = float(np.var(estimates))
        for row in block:
            row["proposal_pf_rmse"] = rmse
            row["proposal_pf_variance"] = variance

    plot_soft_metric_grid(
        proposal_rows,
        output_path=figures_dir / "proposal_kl_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_kl_pi_to_q",
        ylabel=r"proposal KL(pi || q)",
        title="Soft samplers: proposal KL versus end-to-end wall-clock runtime",
    )
    plot_soft_metric_grid(
        proposal_rows,
        output_path=figures_dir / "proposal_kl_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_kl_pi_to_q",
        ylabel=r"proposal KL(pi || q)",
        title="Soft samplers: proposal KL versus end-to-end counted model-call budget",
    )
    plot_soft_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_abs_error_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_abs_error",
        ylabel=r"$|\hat P_f - P_{f,\mathrm{ref}}|$",
        title="Soft samplers: failure-probability error versus end-to-end wall-clock runtime",
    )
    plot_soft_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_abs_error_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_pf_abs_error",
        ylabel=r"$|\hat P_f - P_{f,\mathrm{ref}}|$",
        title="Soft samplers: failure-probability error versus end-to-end counted model-call budget",
    )
    plot_soft_metric_grid(
        proposal_rows,
        output_path=figures_dir / "ess_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_ess",
        ylabel="SNIS ESS",
        title="Soft samplers: SNIS ESS versus end-to-end wall-clock runtime",
    )
    plot_soft_metric_grid(
        proposal_rows,
        output_path=figures_dir / "ess_vs_total_budget.png",
        x_key="end_to_end_model_budget",
        y_key="proposal_pf_ess",
        ylabel="SNIS ESS",
        title="Soft samplers: SNIS ESS versus end-to-end counted model-call budget",
    )
    plot_soft_metric_grid(
        proposal_rows,
        output_path=figures_dir / "pf_rmse_vs_total_runtime.png",
        x_key="end_to_end_wall_seconds",
        y_key="proposal_pf_rmse",
        ylabel="RMSE of $\\hat P_f$",
        title="Soft samplers: repeated-run RMSE versus end-to-end wall-clock runtime",
    )
    plot_soft_metric_grid(
        proposal_rows,
        output_path=figures_dir / "event_fraction_vs_sampler_runtime.png",
        x_key="sampler_wall_seconds",
        y_key="event_fraction",
        ylabel="fraction inside failure set",
        title="Soft samplers: inside-failure fraction versus sampler wall-clock runtime",
    )

    proposal_fitter: ProposalFitter = PROPOSAL_REGISTRY["defensive_gaussian"](
        coordinate_system="state",
        regularization=1.0e-6,
        broad_inflation=4.0,
        mixing_weight=0.05,
    )
    for benchmark_name, problem_name in [
        ("hard_parabola", "hard_parabola"),
        ("hard_parabola_rare", "hard_parabola_rare"),
        ("hard_saddle", "hard_saddle"),
    ]:
        if not any(row["dataset"] == benchmark_name for row in proposal_rows):
            continue
        plot_soft_geometry(
            benchmark_name=benchmark_name,
            problem_name=problem_name,
            proposal_rows=proposal_rows,
            proposal_fitter=proposal_fitter,
            output_cloud_path=figures_dir / f"{benchmark_name}_sampler_clouds.png",
            output_proposal_path=figures_dir / f"{benchmark_name}_proposal_contours.png",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate benchmark figures from saved outputs only.")
    parser.add_argument("benchmark_dir", type=Path)
    parser.add_argument("--kind", choices=["hard", "soft"], required=True)
    args = parser.parse_args()

    if args.kind == "hard":
        replot_hard(args.benchmark_dir)
    else:
        replot_soft(args.benchmark_dir)

    print(f"replotted={args.benchmark_dir}")


if __name__ == "__main__":
    main()
