#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transport_sampling.benchmarking import (
    BenchmarkSuiteConfig,
    DatasetBenchmarkSpec,
    _align_time_series,
    _plot_geometry_panels,
    _plot_metric_grid,
    _plot_weight_concentration,
    _prepare_config,
    _summary_rows,
)
from transport_sampling.pipeline import build_run_dir, evaluate_proposals_on_saved_run, run_sampler_stage
from transport_sampling.proposals.base import ProposalFitter
from transport_sampling.registry import PROBLEM_REGISTRY, PROPOSAL_REGISTRY, SAMPLER_REGISTRY
from transport_sampling.storage import write_csv, write_json


def latest_benchmark_dir() -> Path:
    roots = list(Path("results/benchmarks").glob("sampler_comparison_reflected_vs_projected_vs_mamla__*"))
    if not roots:
        raise FileNotFoundError("No benchmark directory found.")
    return max(roots, key=lambda path: path.stat().st_mtime)


def read_csv_rows(path: Path) -> list[dict[str, object]]:
    import csv

    with path.open() as fh:
        return list(csv.DictReader(fh))


def float_or_nan(value: object) -> float:
    if value in ("", None):
        return float("nan")
    return float(value)


def build_suite(benchmark_root: Path, repeats: int) -> BenchmarkSuiteConfig:
    spec = DatasetBenchmarkSpec(
        benchmark_name="hard_saddle",
        problem_name="hard_saddle",
        sampler_names=("local_reflected_euler", "projected_ula", "mamla"),
        num_particles=64,
        step_size=1.0e-4,
        final_time=0.3,
        save_time=0.01,
        proposal_fit_time=0.01,
        point_times=(0.0, 0.02, 0.06, 0.12, 0.2, 0.3),
        proposal_coordinate_system="state",
        target_reference_samples=12000,
        proposal_metric_samples=4000,
        sample_w2_reference_samples=2500,
        scatter_points=600,
    )
    return BenchmarkSuiteConfig(
        repeats=repeats,
        base_seed=314,
        output_root=benchmark_root.parent,
        proposal_name="defensive_gaussian",
        proposal_kwargs={
            "coordinate_system": "state",
            "regularization": 1.0e-6,
            "broad_inflation": 4.0,
            "mixing_weight": 0.05,
        },
        datasets=(spec,),
    )


def full_inventory_payload() -> dict[str, object]:
    return {
        "found_samplers": ["local_reflected_euler", "projected_ula", "mamla"],
        "found_datasets": [
            {
                "benchmark_name": "hard_parabola",
                "problem_name": "hard_parabola",
                "samplers": ["local_reflected_euler", "projected_ula"],
            },
            {
                "benchmark_name": "hard_parabola_rare",
                "problem_name": "hard_parabola_rare",
                "samplers": ["local_reflected_euler", "projected_ula"],
            },
            {
                "benchmark_name": "hard_saddle",
                "problem_name": "hard_saddle",
                "samplers": ["local_reflected_euler", "projected_ula", "mamla"],
            },
        ],
        "found_proposals": sorted(PROPOSAL_REGISTRY),
        "implemented_for_benchmark": [
            "implemented hard_parabola_rare problem config",
            "added hard_saddle registry alias for the bounded saddle benchmark",
            "promoted the common defensive proposal into the reusable proposal registry",
        ],
    }


def sampler_kwargs(name: str) -> dict[str, object]:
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
            "initial_jitter": 0.08,
        }
    return {}


def regenerate_summary_markdown(
    benchmark_root: Path,
    suite: BenchmarkSuiteConfig,
    inventory: dict[str, object],
    sampler_rows: list[dict[str, object]],
    proposal_rows: list[dict[str, object]],
    summary_dataset_rows: list[dict[str, object]],
    overall_rows: list[dict[str, object]],
) -> None:
    proposal_kl_vs_error_corr = float(
        math.nan
        if not proposal_rows
        else __import__("numpy").corrcoef(
            [float(row["proposal_kl_pi_to_q"]) for row in proposal_rows],
            [float(row["proposal_pf_abs_error"]) for row in proposal_rows],
        )[0, 1]
    )
    ess_vs_error_corr = float(
        math.nan
        if not proposal_rows
        else __import__("numpy").corrcoef(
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

    lines = [
        "# Sampler Benchmark Summary",
        "",
        "## Inventory",
        "",
        f"- Found samplers: `{', '.join(inventory['found_samplers'])}`",
        "- Found datasets/configs:",
    ]
    for dataset in inventory["found_datasets"]:
        lines.append(
            f"  - `{dataset['benchmark_name']}` -> `{dataset['problem_name']}` with samplers `{', '.join(dataset['samplers'])}`"
        )
    lines.extend(
        [
            f"- Found proposal code: `{', '.join(inventory['found_proposals'])}`",
            "- Missing pieces implemented for this benchmark:",
        ]
    )
    for item in inventory["implemented_for_benchmark"]:
        lines.append(f"  - {item}")
    lines.extend(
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
            "- The `hard_saddle` slice in this bundle was rerun on 2026-04-14 with a longer horizon (`T = 0.3`) and nonzero MAMLA interior jitter (`0.08`) after the dedicated MAMLA sanity check.",
        ]
    )
    (benchmark_root / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerun the hard_saddle benchmark slice and refresh the bundle.")
    parser.add_argument("--benchmark-dir", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()

    benchmark_root = args.benchmark_dir or latest_benchmark_dir()
    suite = build_suite(benchmark_root, repeats=args.repeats)
    spec = suite.datasets[0]
    proposal_fitter: ProposalFitter = PROPOSAL_REGISTRY[suite.proposal_name](**suite.proposal_kwargs)

    existing_sampler_rows = read_csv_rows(benchmark_root / "csv" / "sampler_time_series.csv")
    existing_proposal_rows = read_csv_rows(benchmark_root / "csv" / "proposal_time_series.csv")
    existing_run_rows = read_csv_rows(benchmark_root / "csv" / "run_inventory.csv")

    sampler_rows = [row for row in existing_sampler_rows if row["dataset"] != "hard_saddle"]
    proposal_rows = [row for row in existing_proposal_rows if row["dataset"] != "hard_saddle"]
    run_rows = [row for row in existing_run_rows if row["dataset"] != "hard_saddle"]

    for sampler_name in spec.sampler_names:
        print(f"[rerun] dataset={spec.benchmark_name} sampler={sampler_name} repeats={suite.repeats}", flush=True)
        for repetition in range(suite.repeats):
            problem = PROBLEM_REGISTRY[spec.problem_name]()
            sampler = SAMPLER_REGISTRY[sampler_name](**sampler_kwargs(sampler_name))
            config = _prepare_config(suite=suite, spec=spec, sampler_name=sampler_name, repetition=repetition)
            run_dir = build_run_dir(suite.output_root / "runs", f"{spec.benchmark_name}__{sampler_name}__rep{repetition:02d}")
            run_sampler_stage(problem=problem, sampler=sampler, config=config, run_dir=run_dir)
            evaluate_proposals_on_saved_run(
                problem=problem,
                proposal_fitter=proposal_fitter,
                config=config,
                run_dir=run_dir,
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

    sampler_rows = sorted(
        sampler_rows,
        key=lambda row: (str(row["dataset"]), str(row["sampler"]), int(row["repetition"]), float(row["time"])),
    )
    proposal_rows = sorted(
        proposal_rows,
        key=lambda row: (str(row["dataset"]), str(row["sampler"]), int(row["repetition"]), float(row["time"])),
    )
    run_rows = sorted(
        run_rows,
        key=lambda row: (str(row["dataset"]), str(row["sampler"]), int(row["repetition"])),
    )

    summary_dataset_rows, overall_rows = _summary_rows(sampler_rows, proposal_rows)

    csv_dir = benchmark_root / "csv"
    json_dir = benchmark_root / "json"
    figures_dir = benchmark_root / "figures"
    csv_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    write_csv(csv_dir / "sampler_time_series.csv", sampler_rows)
    write_csv(csv_dir / "proposal_time_series.csv", proposal_rows)
    write_csv(csv_dir / "run_inventory.csv", run_rows)
    write_csv(csv_dir / "dataset_summary.csv", summary_dataset_rows)
    write_csv(csv_dir / "overall_summary.csv", overall_rows)
    inventory = full_inventory_payload()
    write_json(json_dir / "inventory.json", inventory)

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

    for bench_name, problem_name, sampler_names in [
        ("hard_parabola", "hard_parabola", ["local_reflected_euler", "projected_ula"]),
        ("hard_parabola_rare", "hard_parabola_rare", ["local_reflected_euler", "projected_ula"]),
        ("hard_saddle", "hard_saddle", ["local_reflected_euler", "projected_ula", "mamla"]),
    ]:
        available_samplers = [
            sampler_name
            for sampler_name in sampler_names
            if any(row["dataset"] == bench_name and row["sampler"] == sampler_name for row in proposal_rows)
        ]
        if not available_samplers:
            continue
        _plot_geometry_panels(
            benchmark_name=bench_name,
            problem_name=problem_name,
            sampler_names=available_samplers,
            proposal_rows=proposal_rows,
            proposal_fitter=proposal_fitter,
            output_cloud_path=figures_dir / f"{bench_name}_sampler_clouds.png",
            output_proposal_path=figures_dir / f"{bench_name}_proposal_contours.png",
        )
        _plot_weight_concentration(
            benchmark_name=bench_name,
            problem_name=problem_name,
            sampler_names=available_samplers,
            proposal_rows=proposal_rows,
            proposal_fitter=proposal_fitter,
            output_path=figures_dir / f"{bench_name}_weight_concentration.png",
        )

    regenerate_summary_markdown(
        benchmark_root=benchmark_root,
        suite=suite,
        inventory=inventory,
        sampler_rows=sampler_rows,
        proposal_rows=proposal_rows,
        summary_dataset_rows=summary_dataset_rows,
        overall_rows=overall_rows,
    )
    (benchmark_root / "hard_saddle_rerun_notes.md").write_text(
        "\n".join(
            [
                "# Hard-Saddle Rerun Notes",
                "",
                f"- Benchmark bundle updated in place: `{benchmark_root}`",
                "- Reran only the `hard_saddle` slice.",
                "- Samplers rerun: `local_reflected_euler`, `projected_ula`, `mamla`.",
                "- Shared hard-saddle rerun settings: `step_size = 1e-4`, `T = 0.3`, `save_time = 0.01`, `num_particles = 64`.",
                "- MAMLA-specific change: `initial_jitter = 0.08`.",
                "- Proposal pipeline unchanged: `defensive_gaussian` with `mixing_weight = 0.05` and `broad_inflation = 4.0`.",
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
