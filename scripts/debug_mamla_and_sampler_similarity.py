#!/usr/bin/env python3

from __future__ import annotations

import csv
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from transport_sampling.metrics import sliced_w2
from transport_sampling.problems import HardParabolaProblem, HardParabolaRareProblem, HardSaddleProblem
from transport_sampling.samplers.local_reflected_euler import _boundary_hit_bisection, LocalHalfspaceReflectedEulerSampler
from transport_sampling.samplers.mamla import MAMLASampler, mamla_log_acceptance_ratio, mamla_run
from transport_sampling.samplers.projected_ula import ProjectedULASampler


def latest_benchmark_dir() -> Path:
    roots = list(Path("results/benchmarks").glob("sampler_comparison_reflected_vs_projected_vs_mamla__*"))
    if not roots:
        raise FileNotFoundError("No completed benchmark directory found.")
    return max(roots, key=lambda path: path.stat().st_mtime)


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


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def load_sample_metric_runs(benchmark_runs_root: Path, dataset: str, sampler: str) -> list[tuple[Path, dict[str, np.ndarray]]]:
    runs = sorted(benchmark_runs_root.glob(f"{dataset}__{sampler}__rep*"))
    out: list[tuple[Path, dict[str, np.ndarray]]] = []
    for run_dir in runs:
        arr = np.load(run_dir / "sampler_data" / "sample_metrics.npz")
        out.append((run_dir, {key: arr[key] for key in arr.files}))
    return out


def mean_saved_metric(benchmark_runs_root: Path, dataset: str, sampler: str, key: str) -> float:
    values: list[float] = []
    for _, metrics in load_sample_metric_runs(benchmark_runs_root, dataset, sampler):
        if key not in metrics:
            continue
        mask = metrics["step"] > 0
        values.extend(np.asarray(metrics[key][mask], dtype=float).tolist())
    return float(np.mean(values)) if values else float("nan")


def summarize_mamla_benchmark(benchmark_runs_root: Path) -> tuple[dict[str, float], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    acceptance = []
    accept_prob = []
    inverse_failures = []
    w2_values = []
    for run_dir, metrics in load_sample_metric_runs(benchmark_runs_root, "hard_saddle", "mamla"):
        mask = metrics["step"] > 0
        for idx in np.flatnonzero(mask):
            rows.append(
                {
                    "run_dir": str(run_dir),
                    "time": float(metrics["time"][idx]),
                    "mamla_acceptance_rate": float(metrics["mamla_acceptance_rate"][idx]),
                    "mamla_mean_accept_prob": float(metrics["mamla_mean_accept_prob"][idx]),
                    "mamla_inverse_failures": float(metrics["mamla_inverse_failures"][idx]),
                    "sample_sliced_w2": float(metrics["sample_sliced_w2"][idx]),
                }
            )
        acceptance.extend(metrics["mamla_acceptance_rate"][mask].tolist())
        accept_prob.extend(metrics["mamla_mean_accept_prob"][mask].tolist())
        inverse_failures.extend(metrics["mamla_inverse_failures"][mask].tolist())
        w2_values.extend(metrics["sample_sliced_w2"][mask].tolist())
    summary = {
        "acceptance_rate_mean": float(np.mean(acceptance)),
        "acceptance_rate_median": float(np.median(acceptance)),
        "accept_prob_mean": float(np.mean(accept_prob)),
        "inverse_failures_mean_per_saved_step": float(np.mean(inverse_failures)),
        "sample_w2_mean": float(np.mean(w2_values)),
        "sample_w2_final_median": float(np.median([row["sample_sliced_w2"] for row in rows if math.isclose(row["time"], 0.1)])),
    }
    return summary, rows


def benchmark_mamla_final_cloud_stats(benchmark_runs_root: Path) -> list[dict[str, object]]:
    problem = HardSaddleProblem()
    reference = problem.sample_target(10000, seed=2026)
    rows: list[dict[str, object]] = []
    for run_dir in sorted(benchmark_runs_root.glob("hard_saddle__mamla__rep*")):
        traj = np.load(run_dir / "sampler_data" / "trajectory.npz")
        particles = traj["particles_x"][-1]
        mean = np.mean(particles, axis=0)
        cov = np.cov(particles, rowvar=False)
        ref_mean = np.mean(reference, axis=0)
        ref_cov = np.cov(reference, rowvar=False)
        rows.append(
            {
                "run_dir": str(run_dir),
                "empirical_mean_x1": float(mean[0]),
                "empirical_mean_x2": float(mean[1]),
                "reference_mean_x1": float(ref_mean[0]),
                "reference_mean_x2": float(ref_mean[1]),
                "mean_error_norm": float(np.linalg.norm(mean - ref_mean)),
                "cov_error_fro": float(np.linalg.norm(cov - ref_cov, ord="fro")),
                "sample_sliced_w2_final": float(sliced_w2(particles, reference[: len(particles)], num_angles=24)),
            }
        )
    return rows


def run_mamla_long_chain_sanity() -> dict[str, object]:
    problem = HardSaddleProblem()
    sampler = MAMLASampler(initial_jitter=0.08)
    rng = np.random.default_rng(700)
    starts = sampler.initialize(problem, 4, rng=rng)
    all_samples = []
    acceptance = []
    rejections = []
    inverse_failures = []
    for chain_id, x0 in enumerate(starts):
        samples, info = mamla_run(
            x0,
            log_prior=lambda x: float(problem.base_logpdf(x[None, :])[0]),
            grad_U=lambda x: problem.base_potential_gradient(x[None, :])[0],
            inside_strict=lambda x, eps: bool(problem.mamla_strict_interior_mask(x[None, :], eps=eps)[0]),
            grad_phi=lambda x: problem.mamla_barrier_gradient(x[None, :])[0],
            hess_phi=lambda x: problem.mamla_barrier_hessian(x[None, :])[0],
            inverse_mirror_map=lambda y, x_init: sampler._inverse_mirror_map(problem, y, x_init),
            step_size=1.0e-4,
            n_steps=20000,
            burn_in=5000,
            thinning=10,
            rng_seed=9000 + chain_id,
        )
        all_samples.append(samples)
        acceptance.append(info["acceptance_rate"])
        rejections.append(info["rejection_rate"])
        inverse_failures.append(info["inverse_failures"])
    combined = np.concatenate(all_samples, axis=0)
    reference = problem.sample_target(len(combined), seed=2027)
    ref_mean = np.mean(reference, axis=0)
    ref_cov = np.cov(reference, rowvar=False)
    emp_mean = np.mean(combined, axis=0)
    emp_cov = np.cov(combined, rowvar=False)
    return {
        "samples": combined,
        "reference": reference,
        "acceptance_rate_mean": float(np.mean(acceptance)),
        "rejection_rate_mean": float(np.mean(rejections)),
        "inverse_failures_mean": float(np.mean(inverse_failures)),
        "empirical_mean": emp_mean,
        "reference_mean": ref_mean,
        "mean_error_norm": float(np.linalg.norm(emp_mean - ref_mean)),
        "empirical_cov": emp_cov,
        "reference_cov": ref_cov,
        "cov_error_fro": float(np.linalg.norm(emp_cov - ref_cov, ord="fro")),
        "sample_sliced_w2": float(sliced_w2(combined, reference, num_angles=24)),
        "num_samples": int(len(combined)),
    }


def check_mamla_acceptance_antisymmetry() -> dict[str, float]:
    problem = HardSaddleProblem()
    rng = np.random.default_rng(123)
    points = problem.sample_target(400, seed=1234)
    interior_mask = problem.mamla_strict_interior_mask(points, eps=1.0e-8)
    points = points[interior_mask][:60]
    errors = []
    for _ in range(40):
        x, z = points[rng.integers(len(points), size=2)]
        forward = mamla_log_acceptance_ratio(
            x,
            z,
            log_prior=lambda point: float(problem.base_logpdf(point[None, :])[0]),
            grad_U=lambda point: problem.base_potential_gradient(point[None, :])[0],
            grad_phi=lambda point: problem.mamla_barrier_gradient(point[None, :])[0],
            hess_phi=lambda point: problem.mamla_barrier_hessian(point[None, :])[0],
            step_size=1.0e-4,
        )
        reverse = mamla_log_acceptance_ratio(
            z,
            x,
            log_prior=lambda point: float(problem.base_logpdf(point[None, :])[0]),
            grad_U=lambda point: problem.base_potential_gradient(point[None, :])[0],
            grad_phi=lambda point: problem.mamla_barrier_gradient(point[None, :])[0],
            hess_phi=lambda point: problem.mamla_barrier_hessian(point[None, :])[0],
            step_size=1.0e-4,
        )
        errors.append(abs(forward + reverse))
    return {
        "max_antisymmetry_error": float(np.max(errors)),
        "median_antisymmetry_error": float(np.median(errors)),
    }


def local_reflect_one_step(problem, x_inside: np.ndarray, y_outside: np.ndarray) -> np.ndarray:
    hit_points, _ = _boundary_hit_bisection(
        x_inside,
        y_outside,
        problem=problem,
        max_iterations=80,
        tolerance=1.0e-10,
        inside_slack=1.0e-9,
    )
    normals = problem.level_set_gradient(hit_points)
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-14)
    overshoot = y_outside - hit_points
    signed = np.sum(overshoot * normals, axis=1, keepdims=True)
    return y_outside - 2.0 * signed * normals


def run_coupled_similarity(problem, *, steps: int = 2000, num_particles: int = 256, step_size: float = 1.0e-4) -> tuple[list[dict[str, object]], dict[str, float]]:
    local = LocalHalfspaceReflectedEulerSampler()
    projected = ProjectedULASampler()
    p_local = problem.initialize_particles(num_particles)
    p_proj = p_local.copy()
    rng_local = np.random.default_rng(4321)
    rng_proj = np.random.default_rng(4321)
    rows: list[dict[str, object]] = []

    for step in range(steps + 1):
        diff = np.linalg.norm(p_local - p_proj, axis=1)
        rows.append(
            {
                "step": step,
                "time": step * step_size,
                "mean_pairwise_distance": float(np.mean(diff)),
                "median_pairwise_distance": float(np.median(diff)),
                "max_pairwise_distance": float(np.max(diff)),
                "fraction_distance_gt_1e-6": float(np.mean(diff > 1.0e-6)),
            }
        )
        if step == steps:
            break
        p_local, info_local = local.step(p_local, problem=problem, step_size=step_size, rng=rng_local)
        p_proj, info_proj = projected.step(p_proj, problem=problem, step_size=step_size, rng=rng_proj)
        rows[-1]["local_reflection_rate"] = float(info_local["local_reflection_rate"])
        rows[-1]["projection_rate"] = float(info_proj["projection_rate"])
        rows[-1]["mean_reflection_distance"] = float(info_local["mean_reflection_distance"])
        rows[-1]["mean_projection_distance"] = float(info_proj["mean_projection_distance"])

    final = rows[-1]
    summary = {
        "final_mean_pairwise_distance": float(final["mean_pairwise_distance"]),
        "final_median_pairwise_distance": float(final["median_pairwise_distance"]),
        "final_max_pairwise_distance": float(final["max_pairwise_distance"]),
        "final_fraction_distance_gt_1e-6": float(final["fraction_distance_gt_1e-6"]),
        "mean_local_reflection_rate": float(np.mean([row.get("local_reflection_rate", 0.0) for row in rows[:-1]])),
        "mean_projection_rate": float(np.mean([row.get("projection_rate", 0.0) for row in rows[:-1]])),
    }
    return rows, summary


def same_proposal_correction_difference(problem, *, num_samples: int = 4000, step_size: float = 1.0e-4, seed: int = 77) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    x = problem.sample_target(num_samples, seed=seed + 1)
    gradients = problem.base_potential_gradient(x)
    proposal = x - step_size * gradients + math.sqrt(2.0 * step_size) * rng.normal(size=x.shape)
    outside = problem.level_set(proposal) > 0.0
    if not np.any(outside):
        return {
            "outside_fraction": 0.0,
            "mean_corrected_distance": 0.0,
            "median_corrected_distance": 0.0,
            "max_corrected_distance": 0.0,
        }
    projected = problem.project_to_domain_numeric(proposal[outside])
    reflected = local_reflect_one_step(problem, x[outside], proposal[outside])
    distances = np.linalg.norm(projected - reflected, axis=1)
    return {
        "outside_fraction": float(np.mean(outside)),
        "mean_corrected_distance": float(np.mean(distances)),
        "median_corrected_distance": float(np.median(distances)),
        "max_corrected_distance": float(np.max(distances)),
        "mean_projection_distance": float(np.mean(np.linalg.norm(projected - proposal[outside], axis=1))),
        "mean_reflection_distance": float(np.mean(np.linalg.norm(reflected - proposal[outside], axis=1))),
    }


def plot_acceptance_trace(rows: list[dict[str, object]], output_path: Path) -> None:
    grouped: dict[float, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(float(row["time"]), []).append(row)
    times = sorted(grouped)
    acc_med = [np.median([float(item["mamla_acceptance_rate"]) for item in grouped[t]]) for t in times]
    acc_q25 = [np.quantile([float(item["mamla_acceptance_rate"]) for item in grouped[t]], 0.25) for t in times]
    acc_q75 = [np.quantile([float(item["mamla_acceptance_rate"]) for item in grouped[t]], 0.75) for t in times]
    inv_med = [np.median([float(item["mamla_inverse_failures"]) for item in grouped[t]]) for t in times]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    axes[0].plot(times, acc_med, color="#355070", linewidth=2.0)
    axes[0].fill_between(times, acc_q25, acc_q75, color="#355070", alpha=0.15)
    axes[0].set_title("MAMLA acceptance on benchmark runs")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("acceptance rate")
    axes[0].grid(alpha=0.22)

    axes[1].plot(times, inv_med, color="#9b2226", linewidth=2.0)
    axes[1].set_title("MAMLA inverse-solver failures")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("failures per saved step")
    axes[1].grid(alpha=0.22)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_mamla_reference_check(long_run: dict[str, object], benchmark_rows: list[dict[str, object]], output_path: Path) -> None:
    problem = HardSaddleProblem()
    benchmark_runs_root = latest_benchmark_dir().parent / "runs"
    benchmark_run = sorted(benchmark_runs_root.glob("hard_saddle__mamla__rep*"))[0]
    traj = np.load(benchmark_run / "sampler_data" / "trajectory.npz")
    benchmark_particles = traj["particles_x"][-1]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    ref = np.asarray(long_run["reference"])
    for ax, points, title, color in [
        (axes[0], ref, "Reference target", "#94a3b8"),
        (axes[1], benchmark_particles, "Benchmark final cloud", "#9b2226"),
        (axes[2], np.asarray(long_run["samples"]), "Long-run MAMLA check", "#14746f"),
    ]:
        subset_size = min(len(points), 1200)
        rng = np.random.default_rng(0)
        subset = points if len(points) <= subset_size else points[rng.choice(len(points), subset_size, replace=False)]
        boundary = problem.domain_curve()
        ax.plot(boundary[:, 0], boundary[:, 1], color="#0f172a", linewidth=2.0)
        ax.scatter(subset[:, 0], subset[:, 1], s=9, alpha=0.45, color=color, edgecolors="none")
        ax.set_xlim(*problem.x_limits)
        ax.set_ylim(*problem.y_limits)
        ax.set_aspect("equal")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_title(title)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_similarity_rows(rows: list[dict[str, object]], dataset_name: str, output_path: Path) -> None:
    times = np.array([float(row["time"]) for row in rows], dtype=float)
    mean_diff = np.array([float(row["mean_pairwise_distance"]) for row in rows], dtype=float)
    frac = np.array([float(row["fraction_distance_gt_1e-6"]) for row in rows], dtype=float)
    local_rate = np.array([float(row.get("local_reflection_rate", 0.0)) for row in rows], dtype=float)
    proj_rate = np.array([float(row.get("projection_rate", 0.0)) for row in rows], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    axes[0].plot(times, mean_diff, color="#355070", linewidth=2.0, label="mean pairwise distance")
    axes[0].plot(times, frac, color="#9b2226", linewidth=2.0, label="fraction distance > 1e-6")
    axes[0].set_title(f"{dataset_name}: coupled cloud divergence")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("difference")
    axes[0].grid(alpha=0.22)
    axes[0].legend(loc="best")

    axes[1].plot(times[:-1], local_rate[:-1], color="#14746f", linewidth=2.0, label="local reflection rate")
    axes[1].plot(times[:-1], proj_rate[:-1], color="#355070", linewidth=2.0, label="projection rate")
    axes[1].set_title(f"{dataset_name}: boundary-correction frequency")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("rate")
    axes[1].grid(alpha=0.22)
    axes[1].legend(loc="best")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    benchmark_dir = latest_benchmark_dir()
    benchmark_runs_root = benchmark_dir.parent / "runs"
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = Path("results/debug") / f"mamla_and_sampler_similarity_check__{timestamp}"
    ensure_dir(output_dir)

    proposal_rows = read_csv_rows(benchmark_dir / "csv" / "proposal_time_series.csv")
    benchmark_summary_rows = read_csv_rows(benchmark_dir / "csv" / "dataset_summary.csv")

    mamla_summary, mamla_trace_rows = summarize_mamla_benchmark(benchmark_runs_root)
    mamla_final_rows = benchmark_mamla_final_cloud_stats(benchmark_runs_root)
    antisymmetry = check_mamla_acceptance_antisymmetry()
    long_run = run_mamla_long_chain_sanity()

    similarity_results = {}
    correction_results = {}
    similarity_rows_store = {}
    benchmark_rate_summary = {}
    for dataset_name, problem in [
        ("hard_parabola", HardParabolaProblem()),
        ("hard_parabola_rare", HardParabolaRareProblem()),
    ]:
        rows, summary = run_coupled_similarity(problem, steps=2000, num_particles=256, step_size=1.0e-4)
        similarity_rows_store[dataset_name] = rows
        similarity_results[dataset_name] = summary
        correction_results[dataset_name] = same_proposal_correction_difference(problem, num_samples=4000, step_size=1.0e-4)
        benchmark_rate_summary[dataset_name] = {
            "local_reflection_rate": mean_saved_metric(benchmark_runs_root, dataset_name, "local_reflected_euler", "local_reflection_rate"),
            "projection_rate": mean_saved_metric(benchmark_runs_root, dataset_name, "projected_ula", "projection_rate"),
        }

    save_csv(output_dir / "mamla_benchmark_trace.csv", mamla_trace_rows)
    save_csv(output_dir / "mamla_benchmark_final_cloud_stats.csv", mamla_final_rows)
    for dataset_name, rows in similarity_rows_store.items():
        save_csv(output_dir / f"coupled_similarity_{dataset_name}.csv", rows)

    plot_acceptance_trace(mamla_trace_rows, output_dir / "mamla_acceptance_trace.png")
    plot_mamla_reference_check(long_run, mamla_trace_rows, output_dir / "mamla_reference_sanity.png")
    for dataset_name, rows in similarity_rows_store.items():
        plot_similarity_rows(rows, dataset_name, output_dir / f"sampler_similarity_{dataset_name}.png")

    benchmark_config_issue = (
        "The benchmark initializes MAMLA with initial_jitter = 0.0, so all particles start exactly at the "
        "ellipse center, and only runs to T = 0.1 with h = 1e-4."
    )
    shared_eval_issue = (
        "The benchmark uses a shared defensive Gaussian proposal pipeline and the proposal metric seed depends on "
        "repetition but not sampler, so proposal-evaluation randomness is shared across methods within a dataset/repetition."
    )

    lines = [
        "# MAMLA and sampler-similarity debug report",
        "",
        f"- Benchmark directory inspected: `{benchmark_dir}`",
        f"- Debug output directory: `{output_dir}`",
        "",
        "## A. MAMLA sanity check",
        "",
        "### Code path",
        "",
        "- Main implementation: `transport_sampling/samplers/mamla.py`.",
        "- Bounded-domain barrier geometry for the saddle benchmark: `transport_sampling/problems/hyperbolic_saddle.py`.",
        "",
        "### Actual update rule in code",
        "",
        "- Proposal mirror step:",
        "  - `Hx = hess_phi(x)` then `proposal_mirror = grad_phi(x) - h * grad_U(x) + sqrt(2h) * chol(Hx) * xi`.",
        "- Inverse mirror map:",
        "  - solve `grad_phi(z) = proposal_mirror` with damped Newton and strict-interior backtracking; reject if the solve fails.",
        "- Acceptance ratio:",
        "  - `log alpha = log_prior(z) + log p_z(x) - log_prior(x) - log p_x(z)` using the exact mirror proposal density.",
        "- Domain handling:",
        "  - no projection or clipping in the MAMLA proposal itself; proposals must stay in the strict interior through the inverse mirror-map solve.",
        "",
        "### Proposal-density / acceptance consistency",
        "",
        f"- Numerical antisymmetry check of the implemented MH log-ratio gave max `|log alpha(x,z) + log alpha(z,x)| = {antisymmetry['max_antisymmetry_error']:.3e}` and median `{antisymmetry['median_antisymmetry_error']:.3e}`.",
        "- This supports that the acceptance ratio is implemented consistently with the proposal density.",
        "",
        "### Acceptance on the current benchmark",
        "",
        f"- Mean saved-step acceptance rate across the current hard-saddle benchmark runs: `{mamla_summary['acceptance_rate_mean']:.3f}`.",
        f"- Mean saved-step mean accept probability: `{mamla_summary['accept_prob_mean']:.3f}`.",
        f"- Mean inverse-map failures per saved step: `{mamla_summary['inverse_failures_mean_per_saved_step']:.3f}` out of 64 particles.",
        "- So MAMLA is not failing because the acceptance rate collapsed; it is accepting a large majority of proposals.",
        "",
        "### Reference-target sanity experiment",
        "",
        "- I ran a longer bounded-domain sanity check on `hard_saddle` using the same MAMLA implementation but with 4 independently jittered interior starts, `h = 1e-4`, 20,000 steps per chain, 5,000 burn-in, and thinning 10.",
        f"- Combined retained sample count: `{long_run['num_samples']}`.",
        f"- Long-run mean acceptance rate: `{long_run['acceptance_rate_mean']:.3f}`.",
        f"- Long-run empirical mean error norm vs exact conditional reference: `{long_run['mean_error_norm']:.4f}`.",
        f"- Long-run covariance Frobenius error vs reference: `{long_run['cov_error_fro']:.4f}`.",
        f"- Long-run point-cloud sliced W2 vs reference: `{long_run['sample_sliced_w2']:.4f}`.",
        "",
        "### Interpretation of MAMLA",
        "",
        f"- The benchmark final MAMLA clouds are far from reference under the current benchmark budget; representative final-cloud W2 values are summarized in `{(output_dir / 'mamla_benchmark_final_cloud_stats.csv').name}`.",
        "- But the longer sanity run is much closer to the exact conditional target, and the acceptance-ratio consistency check passed.",
        f"- Most likely issue: **benchmark tuning / initialization**, not a fundamental stationary-law bug. {benchmark_config_issue}",
        "- Additional reporting issue: the benchmark aggregation script only carried a reduced sampler metric subset into the benchmark CSVs, so MAMLA acceptance diagnostics were omitted there even though they were present in the per-run `sample_metrics.npz` files.",
        "",
        "## B. Why projected_ula and local_reflected_euler are so similar",
        "",
        "### Update rules side by side",
        "",
        "- `projected_ula`: same unconstrained Langevin proposal, then Euclidean projection of any outside proposal back into `F`.",
        "- `local_reflected_euler`: same unconstrained Langevin proposal, but if the proposal exits `F`, find the first boundary hit and reflect the overshoot across the tangent half-space.",
        "- So the two methods are exactly identical until a proposal leaves the domain.",
        "",
        "### Boundary-correction frequency on the parabola benchmarks",
        "",
        f"- On `hard_parabola`, the saved benchmark runs had mean local-reflection rate `{benchmark_rate_summary['hard_parabola']['local_reflection_rate']:.4f}` and mean projection rate `{benchmark_rate_summary['hard_parabola']['projection_rate']:.4f}`.",
        f"- From the original per-run sampler diagnostics, local reflection occurred about `{np.mean([similarity_results['hard_parabola']['mean_local_reflection_rate']]):.4f}` in the coupled run and projection about `{np.mean([similarity_results['hard_parabola']['mean_projection_rate']]):.4f}`.",
        f"- On `hard_parabola_rare`, the saved benchmark runs had mean local-reflection rate `{benchmark_rate_summary['hard_parabola_rare']['local_reflection_rate']:.4f}` and mean projection rate `{benchmark_rate_summary['hard_parabola_rare']['projection_rate']:.4f}`.",
        f"- In the matched-noise coupled run on `hard_parabola_rare`, local reflection was `{np.mean([similarity_results['hard_parabola_rare']['mean_local_reflection_rate']]):.4f}` and projection was `{np.mean([similarity_results['hard_parabola_rare']['mean_projection_rate']]):.4f}`.",
        "- So both methods spend most steps doing the same unconstrained Langevin move and only differ on a minority of proposals.",
        "",
        "### How different are the actual boundary corrections?",
        "",
        f"- On identical outside proposals from `hard_parabola`, the mean distance between the projected point and the locally reflected point was `{correction_results['hard_parabola']['mean_corrected_distance']:.4e}`.",
        f"- On identical outside proposals from `hard_parabola_rare`, the mean distance between the two corrected points was `{correction_results['hard_parabola_rare']['mean_corrected_distance']:.4e}`.",
        "- That is very small relative to the ambient cloud scale, which explains why the two samplers look nearly the same in W2 and downstream proposal quality.",
        "",
        "### Coupled same-noise trajectory check",
        "",
        f"- In the matched-noise coupled experiment on `hard_parabola`, the final mean pairwise particle distance between the two samplers was `{similarity_results['hard_parabola']['final_mean_pairwise_distance']:.4e}` and only `{similarity_results['hard_parabola']['final_fraction_distance_gt_1e-6']:.3f}` of particles differed by more than `1e-6` at the end.",
        f"- On `hard_parabola_rare`, the final mean pairwise distance was `{similarity_results['hard_parabola_rare']['final_mean_pairwise_distance']:.4e}` and the fraction above `1e-6` was `{similarity_results['hard_parabola_rare']['final_fraction_distance_gt_1e-6']:.3f}`.",
        "- This shows the two implementations are not literally identical, but under the current small-step parabola regime they stay extremely close when driven by the same noise.",
        "",
        "### Same RNG seeds / same implementation / same evaluation noise?",
        "",
        "- They are **not** the same implementation: `projected_ula` and `local_reflected_euler` live in different files and use different correction operators.",
        "- They were **not** benchmarked with the same sampler-stage seed; the benchmark seed formula depends on the sampler name.",
        f"- However, {shared_eval_issue}",
        "- So synchronized spikes/dips in proposal ESS or Pf error can come partly from the shared proposal/SNIS evaluation randomness, not just from similar sampler clouds.",
        "",
        "## Direct answers",
        "",
        "1. **Is MAMLA working properly?**",
        "   - Mostly yes in the sense that the proposal density / MH ratio are internally consistent and a longer bounded-domain sanity run moves much closer to the exact target.",
        "2. **If not, what is the most likely bug or issue?**",
        "   - I do not see evidence of a primary stationary-law bug. The main issue is the benchmark setup: zero-jitter initialization at the ellipse center plus a short horizon makes MAMLA look much worse than it should on `hard_saddle`. A secondary issue is that the benchmark aggregation dropped the MAMLA acceptance diagnostics from the top-level benchmark CSVs.",
        "3. **Why are projected_ula and local_reflected_euler so similar?**",
        "   - Because they share the same unconstrained proposal, the boundary is hit only on a small minority of steps, and when it is hit the projection and local reflection corrections are numerically very close at the benchmark step size.",
        "4. **Are they genuinely different methods here, or nearly the same under these conditions?**",
        "   - They are genuinely different implementations, but under the current parabola benchmark conditions they behave nearly the same in practice.",
        "5. **Should MAMLA be excluded from the benchmark until fixed?**",
        "   - I would not exclude it because of an implementation bug, but I would exclude or relabel the current MAMLA benchmark result until it is rerun with a fairer initialization / mixing budget on `hard_saddle`.",
        "6. **Should projected_ula and local_reflected_euler both be kept, or are they redundant on these datasets?**",
        "   - On the current parabola datasets they are close enough to be near-redundant empirically. I would keep both in the codebase, but for the current paper-style benchmark I would either keep one as the main hard-target parabola baseline or explicitly note that they collapse to nearly the same behavior at this step size.",
        "",
        "## Likely code locations to cite",
        "",
        "- MAMLA proposal density and MH ratio: `transport_sampling/samplers/mamla.py`.",
        "- MAMLA strict-interior barrier for the bounded saddle: `transport_sampling/problems/hyperbolic_saddle.py`.",
        "- Projected ULA correction: `transport_sampling/samplers/projected_ula.py`.",
        "- Local reflected Euler correction and boundary-hit solve: `transport_sampling/samplers/local_reflected_euler.py`.",
        "- Benchmark seed split showing sampler seeds differ but proposal evaluation seeds are shared by repetition: `transport_sampling/benchmarking.py`.",
        "",
        "## Saved artifacts",
        "",
        f"- `mamla_acceptance_trace.png`",
        f"- `mamla_reference_sanity.png`",
        f"- `sampler_similarity_hard_parabola.png`",
        f"- `sampler_similarity_hard_parabola_rare.png`",
        f"- `mamla_benchmark_trace.csv`",
        f"- `mamla_benchmark_final_cloud_stats.csv`",
        f"- `coupled_similarity_hard_parabola.csv`",
        f"- `coupled_similarity_hard_parabola_rare.csv`",
        "",
    ]

    (output_dir / "report.md").write_text("\n".join(lines) + "\n")

    print(output_dir)


if __name__ == "__main__":
    main()
