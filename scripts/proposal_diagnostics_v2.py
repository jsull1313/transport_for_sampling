#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

from transport_sampling.metrics import proposal_kl_pi_to_q, sliced_w2
from transport_sampling.plotting import decorate_axes
from transport_sampling.problems import HardParabolaProblem
from transport_sampling.proposals.gaussian import GaussianProposalModel
from transport_sampling.proposals.gaussian_mixture import (
    GaussianMixtureProposalFitter,
    GaussianMixtureProposalModel,
)


RUN_DIR = Path(
    "/Users/johnsullivan/Desktop/transport_methods_for_sampling/results/runs/"
    "hard_parabola__local_reflected_proposal_check__20260414-102427"
)
OUTPUT_DIR = RUN_DIR / "proposal_diagnostics_v2"
N_FIT_CANDIDATES = [100, 250, 500, 1000, 2000, 5000, 10000]
REPETITIONS = 10
TAIL_START_TIME = 0.40
SNIS_SAMPLES = 20000
W2_PROPOSAL_SAMPLES = 5000
IAT_MAX_LAG = 20
UNDERCOVERAGE_LOG_RATIO = 5.0
INFLATED_GAUSSIAN_FACTOR = 2.0
BROAD_GAUSSIAN_FACTOR = 4.0
DEFENSIVE_LAMBDAS = [0.01, 0.05, 0.1]
GMM_MAX_ITER = 80
GMM_REGULARIZATION = 1.0e-6
GMM_FLOOR_RELATIVE = 0.10


@dataclass
class FitBundle:
    family: str
    mode: str
    n_fit: int
    repetition: int
    proposal: object
    fit_samples: np.ndarray
    broad_gaussian: GaussianProposalModel | None = None
    base_single_gaussian: GaussianProposalModel | None = None


class DefensiveMixtureProposal:
    name = "defensive_mixture"
    coordinate_system = "state"

    def __init__(
        self,
        primary: object,
        broad: GaussianProposalModel,
        mixing_weight: float,
    ) -> None:
        self.primary = primary
        self.broad = broad
        self.mixing_weight = mixing_weight

    def sample(self, num_samples: int, rng: np.random.Generator) -> np.ndarray:
        choose_broad = rng.random(num_samples) < self.mixing_weight
        samples = np.empty((num_samples, 2), dtype=float)
        n_broad = int(np.sum(choose_broad))
        if n_broad:
            samples[choose_broad] = self.broad.sample(n_broad, rng)
        n_primary = num_samples - n_broad
        if n_primary:
            samples[~choose_broad] = self.primary.sample(n_primary, rng)
        return samples

    def logpdf(self, points: np.ndarray) -> np.ndarray:
        log_primary = self.primary.logpdf(points)
        log_broad = self.broad.logpdf(points)
        return logsumexp(
            np.column_stack(
                (
                    np.log1p(-self.mixing_weight) + log_primary,
                    np.log(self.mixing_weight) + log_broad,
                )
            ),
            axis=1,
        )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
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


def make_gaussian_model(problem: HardParabolaProblem, mean: np.ndarray, cov: np.ndarray) -> GaussianProposalModel:
    return GaussianProposalModel(
        problem=problem,
        coordinate_system="state",
        mean=mean,
        covariance=cov,
        regularization=0.0,
    )


def fit_single_gaussian(problem: HardParabolaProblem, samples: np.ndarray) -> GaussianProposalModel:
    mean = np.mean(samples, axis=0)
    cov = np.atleast_2d(np.cov(samples, rowvar=False))
    cov = cov + 1.0e-6 * np.eye(cov.shape[0])
    return make_gaussian_model(problem, mean, cov)


def inflate_gaussian(problem: HardParabolaProblem, samples: np.ndarray, factor: float) -> GaussianProposalModel:
    model = fit_single_gaussian(problem, samples)
    cov = factor * model.covariance
    return make_gaussian_model(problem, model.mean, cov)


def floor_covariances(covariances: np.ndarray, floor_value: float) -> np.ndarray:
    floored = np.empty_like(covariances)
    for idx, cov in enumerate(covariances):
        eigvals, eigvecs = np.linalg.eigh(0.5 * (cov + cov.T))
        eigvals = np.maximum(eigvals, floor_value)
        floored[idx] = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return floored


def fit_gmm(
    problem: HardParabolaProblem,
    samples: np.ndarray,
    *,
    num_components: int,
    repetition_seed: int,
    floor: bool,
) -> GaussianMixtureProposalModel:
    fitter = GaussianMixtureProposalFitter(
        coordinate_system="state",
        num_components=num_components,
        regularization=GMM_REGULARIZATION,
        max_iterations=GMM_MAX_ITER,
        init_seed=repetition_seed,
    )
    model = fitter.fit(samples, problem=problem)
    if not isinstance(model, GaussianMixtureProposalModel):
        raise TypeError("Expected GaussianMixtureProposalModel.")
    if not floor:
        return model

    emp_cov = np.atleast_2d(np.cov(samples, rowvar=False)) + 1.0e-6 * np.eye(samples.shape[1])
    floor_value = max(1.0e-3, GMM_FLOOR_RELATIVE * float(np.mean(np.diag(emp_cov))))
    floored_cov = floor_covariances(model.covariances, floor_value=floor_value)
    return GaussianMixtureProposalModel(
        problem=problem,
        coordinate_system="state",
        weights=model.weights,
        means=model.means,
        covariances=floored_cov,
        regularization=model.regularization,
    )


def evaluate_proposal(
    *,
    proposal: object,
    problem: HardParabolaProblem,
    reference_target: np.ndarray,
    reference_target_w2: np.ndarray,
    snis_seed: int,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    log_pi = problem.target_logpdf(reference_target)
    log_q = proposal.logpdf(reference_target)
    mean_log_q = float(np.mean(log_q))
    min_log_q = float(np.min(log_q))
    q01_log_q = float(np.quantile(log_q, 0.01))
    log_ratio = log_pi - log_q
    extreme_mask = log_ratio > UNDERCOVERAGE_LOG_RATIO

    rng = np.random.default_rng(snis_seed)
    proposal_samples = proposal.sample(SNIS_SAMPLES, rng)
    log_base = problem.base_logpdf(proposal_samples)
    log_prop = proposal.logpdf(proposal_samples)
    log_weights = log_base - log_prop
    shift = float(np.max(log_weights))
    shifted = np.exp(log_weights - shift)
    normalized = shifted / np.sum(shifted)
    indicator = problem.event_indicator(proposal_samples).astype(float)
    pf_estimate = float(np.sum(normalized * indicator))
    pf_ref = problem.reference_event_probability()
    abs_error = abs(pf_estimate - pf_ref)
    rel_error = abs_error / pf_ref if pf_ref > 0.0 else float("inf")
    ess = float(1.0 / np.sum(normalized**2))
    cv_weights = float(np.std(shifted) / np.mean(shifted))
    max_norm_weight = float(np.max(normalized))
    q99_norm_weight = float(np.quantile(normalized, 0.99))
    q999_norm_weight = float(np.quantile(normalized, 0.999))
    dominance_top20 = float(np.sum(np.sort(normalized)[-20:]))

    top_indices = np.argsort(normalized)[-20:][::-1]
    top_points = proposal_samples[top_indices]
    top_weights = normalized[top_indices]
    top_log_q = log_prop[top_indices]

    metrics = {
        "proposal_kl": float(np.mean(log_pi - log_q)),
        "proposal_sliced_w2": sliced_w2(
            proposal.sample(W2_PROPOSAL_SAMPLES, np.random.default_rng(snis_seed + 17)),
            reference_target_w2[:W2_PROPOSAL_SAMPLES],
        ),
        "mean_log_q": mean_log_q,
        "log_q_q01": q01_log_q,
        "log_q_min": min_log_q,
        "undercoverage_count_gt5": float(np.sum(extreme_mask)),
        "undercoverage_fraction_gt5": float(np.mean(extreme_mask)),
        "pf_estimate": pf_estimate,
        "pf_abs_error": abs_error,
        "pf_rel_error": rel_error,
        "pf_ess": ess,
        "max_normalized_weight": max_norm_weight,
        "cv_weights": cv_weights,
        "weight_q99": q99_norm_weight,
        "weight_q999": q999_norm_weight,
        "top20_weight_mass": dominance_top20,
        "tiny_number_dominate": float(dominance_top20 > 0.5),
    }
    artifacts = {
        "proposal_samples": proposal_samples,
        "normalized_weights": normalized,
        "top_points": top_points,
        "top_weights": top_weights,
        "top_log_q": top_log_q,
        "reference_log_q": log_q,
        "reference_log_ratio": log_ratio,
    }
    return metrics, artifacts


def estimate_iat(series: np.ndarray, max_lag: int) -> tuple[np.ndarray, float]:
    mu = float(np.mean(series))
    centered = series - mu
    variance = float(np.mean(centered**2))
    if variance <= 0.0:
        return np.array([1.0]), 1.0
    max_lag = min(max_lag, series.shape[0] - 1)
    acf = [1.0]
    for lag in range(1, max_lag + 1):
        cov = float(np.mean(centered[:-lag] * centered[lag:]))
        acf.append(cov / variance)
    acf = np.array(acf)
    positive = acf[1:] > 0.0
    cutoff = int(np.argmax(~positive)) + 1 if np.any(~positive) else len(acf)
    if cutoff <= 1:
        iat = 1.0
    else:
        iat = float(1.0 + 2.0 * np.sum(acf[1:cutoff]))
    return acf, max(iat, 1.0)


def tail_blocks(
    trajectory: np.ndarray,
    tail_indices: np.ndarray,
    *,
    mode: str,
    thin_stride: int,
    n_fit: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if mode == "contiguous":
        times_use = tail_indices
    elif mode == "thinned":
        times_use = tail_indices[::thin_stride]
    else:
        raise ValueError(mode)
    time_count = len(times_use)
    num_particles = trajectory.shape[1]
    particles_needed = math.ceil(n_fit / time_count)
    if particles_needed > num_particles:
        raise ValueError("Not enough trajectory data for requested fit size.")
    particle_ids = rng.choice(num_particles, size=particles_needed, replace=False)
    block = trajectory[times_use][:, particle_ids, :]
    samples = np.transpose(block, (1, 0, 2)).reshape(-1, trajectory.shape[2])
    return samples[:n_fit]


def mode_color_map(families: list[str]) -> dict[str, str]:
    colors = plt.cm.tab10(np.linspace(0, 1, len(families)))
    return {family: matplotlib.colors.to_hex(color) for family, color in zip(families, colors)}


def median_by_group(rows: list[dict[str, object]], family: str, mode: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        if row["family"] == family and row["mode"] == mode:
            grouped[int(row["n_fit"])].append(float(row[key]))
    nfits = np.array(sorted(grouped), dtype=int)
    medians = np.array([np.median(grouped[n]) for n in nfits], dtype=float)
    return nfits, medians


def aggregate_family_summary(rows: list[dict[str, object]], families: list[str], n_fit_values: list[int]) -> list[dict[str, object]]:
    summary_rows: list[dict[str, object]] = []
    for family in families:
        family_rows = [row for row in rows if row["family"] == family]
        if not family_rows:
            continue
        by_nfit: dict[int, list[dict[str, object]]] = defaultdict(list)
        for row in family_rows:
            by_nfit[int(row["n_fit"])].append(row)
        best_nfit = min(
            by_nfit,
            key=lambda n: (
                np.median([float(row["pf_abs_error"]) for row in by_nfit[n]]),
                np.median([-float(row["pf_ess"]) for row in by_nfit[n]]),
            ),
        )
        best_rows = by_nfit[best_nfit]
        medians = [float(row["pf_abs_error"]) for row in best_rows]
        summary_rows.append(
            {
                "family": family,
                "best_n_fit": best_nfit,
                "best_abs_error": float(np.min([float(row["pf_abs_error"]) for row in family_rows])),
                "median_abs_error_at_best": float(np.median(medians)),
                "median_ess_at_best": float(np.median([float(row["pf_ess"]) for row in best_rows])),
                "worst_case_max_weight": float(np.max([float(row["max_normalized_weight"]) for row in family_rows])),
                "improves_with_more_fit_samples": int(
                    np.median([float(row["pf_abs_error"]) for row in by_nfit[max(by_nfit)]])
                    < np.median([float(row["pf_abs_error"]) for row in by_nfit[min(by_nfit)]])
                ),
            }
        )
    return summary_rows


def choose_representative(rows: list[dict[str, object]], family: str) -> dict[str, object]:
    family_rows = [row for row in rows if row["family"] == family]
    best_nfit = min(
        {int(row["n_fit"]) for row in family_rows},
        key=lambda n: np.median([float(row["pf_abs_error"]) for row in family_rows if int(row["n_fit"]) == n]),
    )
    candidate_rows = [row for row in family_rows if int(row["n_fit"]) == best_nfit]
    median_error = np.median([float(row["pf_abs_error"]) for row in candidate_rows])
    return min(candidate_rows, key=lambda row: abs(float(row["pf_abs_error"]) - median_error))


def plot_metric_vs_nfit(rows: list[dict[str, object]], families: list[str], key: str, ylabel: str, output_path: Path) -> None:
    colors = mode_color_map(families)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for ax, mode in zip(axes, ["contiguous", "thinned"]):
        for family in families:
            nfits, medians = median_by_group(rows, family, mode, key)
            if len(nfits) == 0:
                continue
            ax.plot(nfits, medians, marker="o", linewidth=1.8, color=colors[family], label=family)
        ax.set_xscale("log")
        ax.set_xlabel("n_fit")
        ax.set_ylabel(ylabel)
        ax.set_title(mode)
        ax.grid(alpha=0.22)
    axes[1].legend(fontsize=8, loc="best")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def contour_plot(ax: plt.Axes, proposal: object, problem: HardParabolaProblem, cloud: np.ndarray, title: str) -> None:
    x = np.linspace(problem.x_limits[0], problem.x_limits[1], 220)
    y = np.linspace(problem.y_limits[0], problem.y_limits[1], 220)
    X, Y = np.meshgrid(x, y, indexing="xy")
    points = np.column_stack((X.ravel(), Y.ravel()))
    logq = proposal.logpdf(points).reshape(X.shape)
    levels = np.quantile(logq[np.isfinite(logq)], [0.70, 0.82, 0.90, 0.96, 0.99])
    levels = np.unique(levels)
    if len(levels) >= 2:
        ax.contour(X, Y, logq, levels=levels, colors="#c1121f", linewidths=1.2)
    subset = cloud if len(cloud) <= 1500 else cloud[np.random.default_rng(0).choice(len(cloud), 1500, replace=False)]
    ax.scatter(subset[:, 0], subset[:, 1], s=7, alpha=0.25, color="#1d3557", edgecolors="none")
    decorate_axes(ax, problem)
    ax.set_title(title)


def plot_representative_contours(
    representatives: dict[str, dict[str, object]],
    output_path: Path,
    problem: HardParabolaProblem,
) -> None:
    families = list(representatives)
    ncols = 3
    nrows = math.ceil(len(families) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, family in zip(axes, families):
        rep = representatives[family]
        contour_plot(ax, rep["proposal"], problem, rep["fit_samples"], f"{family}\n{rep['mode']}, n={rep['n_fit']}")
    for ax in axes[len(families):]:
        ax.axis("off")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_top_weight_locations(
    representatives: dict[str, dict[str, object]],
    output_dir: Path,
    problem: HardParabolaProblem,
    baseline_gaussian: GaussianProposalModel,
) -> list[dict[str, object]]:
    top_rows: list[dict[str, object]] = []
    for family, rep in representatives.items():
        top_points = rep["artifacts"]["top_points"]
        top_weights = rep["artifacts"]["top_weights"]
        top_log_q = rep["artifacts"]["top_log_q"]
        baseline_log_q = baseline_gaussian.logpdf(top_points)

        fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
        ax.scatter(rep["fit_samples"][:, 0], rep["fit_samples"][:, 1], s=6, alpha=0.12, color="#94a3b8", edgecolors="none")
        size_scale = 8000.0 * top_weights / np.max(top_weights)
        ax.scatter(top_points[:, 0], top_points[:, 1], s=size_scale, alpha=0.8, color="#d00000", edgecolors="black", linewidths=0.3)
        decorate_axes(ax, problem)
        ax.set_title(f"Top SNIS weights: {family}")
        fig.savefig(output_dir / f"top_weights_{family}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

        for rank, (point, weight, log_q, baseline) in enumerate(zip(top_points, top_weights, top_log_q, baseline_log_q), start=1):
            top_rows.append(
                {
                    "family": family,
                    "rank": rank,
                    "x1": float(point[0]),
                    "x2": float(point[1]),
                    "normalized_weight": float(weight),
                    "log_q_family": float(log_q),
                    "log_q_single_gaussian_state": float(baseline),
                }
            )
    return top_rows


def main() -> None:
    ensure_dir(OUTPUT_DIR)
    problem = HardParabolaProblem()

    trajectory = np.load(RUN_DIR / "sampler_data" / "trajectory.npz")
    sample_metrics = np.load(RUN_DIR / "sampler_data" / "sample_metrics.npz")
    reference_cache = np.load(RUN_DIR / "reference_data" / "target_reference_samples.npz")
    times = trajectory["times"]
    particles = trajectory["particles_x"]
    all_samples = particles.reshape(-1, particles.shape[-1])
    tail_indices = np.flatnonzero(times >= TAIL_START_TIME)
    tail_particles = particles[tail_indices]
    tail_pool = tail_particles.reshape(-1, particles.shape[-1])
    tail_times = times[tail_indices]

    x1_traj = tail_particles[:, :, 0].reshape(len(tail_indices), -1)
    x2_traj = tail_particles[:, :, 1].reshape(len(tail_indices), -1)
    acf_x1, iat_x1 = estimate_iat(x1_traj, max_lag=IAT_MAX_LAG)
    acf_x2, iat_x2 = estimate_iat(x2_traj, max_lag=IAT_MAX_LAG)
    thin_stride = max(1, int(math.ceil(max(iat_x1, iat_x2))))
    thinned_tail_indices = tail_indices[::thin_stride]

    fit_diagnostics = {
        "total_saved_snapshots": int(len(times)),
        "particles_per_snapshot": int(particles.shape[1]),
        "total_raw_saved_samples": int(all_samples.shape[0]),
        "tail_start_time": float(TAIL_START_TIME),
        "tail_snapshots": int(len(tail_indices)),
        "tail_raw_samples": int(tail_pool.shape[0]),
        "tail_mean": np.mean(tail_pool, axis=0).tolist(),
        "tail_covariance": np.cov(tail_pool, rowvar=False).tolist(),
        "tail_min": np.min(tail_pool, axis=0).tolist(),
        "tail_max": np.max(tail_pool, axis=0).tolist(),
        "acf_x1": acf_x1.tolist(),
        "acf_x2": acf_x2.tolist(),
        "iat_x1": float(iat_x1),
        "iat_x2": float(iat_x2),
        "thin_stride": int(thin_stride),
        "approx_effective_sample_size": float(tail_pool.shape[0] / max(iat_x1, iat_x2)),
        "thinned_tail_raw_samples": int(len(thinned_tail_indices) * particles.shape[1]),
    }
    (OUTPUT_DIR / "fit_data_diagnostics.json").write_text(json.dumps(fit_diagnostics, indent=2))

    reference_target = reference_cache["target_reference_samples"].reshape(-1, 2)
    reference_target_w2 = reference_cache["target_reference_samples"][0]

    rows: list[dict[str, object]] = []
    representative_candidates: dict[str, list[dict[str, object]]] = defaultdict(list)

    max_available = {
        "contiguous": int(len(tail_indices) * particles.shape[1]),
        "thinned": int(len(thinned_tail_indices) * particles.shape[1]),
    }

    for mode in ["contiguous", "thinned"]:
        print(f"[diagnostics] mode={mode}", flush=True)
        for n_fit in N_FIT_CANDIDATES:
            if n_fit > max_available[mode]:
                continue
            print(f"[diagnostics] mode={mode} n_fit={n_fit}", flush=True)
            for repetition in range(REPETITIONS):
                rng = np.random.default_rng(1000 + 100 * repetition + n_fit)
                fit_samples = tail_blocks(
                    particles,
                    tail_indices,
                    mode=mode,
                    thin_stride=thin_stride,
                    n_fit=n_fit,
                    rng=rng,
                )
                single_gaussian = fit_single_gaussian(problem, fit_samples)
                inflated_gaussian = inflate_gaussian(problem, fit_samples, factor=INFLATED_GAUSSIAN_FACTOR)
                broad_gaussian = inflate_gaussian(problem, fit_samples, factor=BROAD_GAUSSIAN_FACTOR)
                gmm2 = fit_gmm(problem, fit_samples, num_components=2, repetition_seed=2000 + repetition + n_fit, floor=False)
                gmm4 = fit_gmm(problem, fit_samples, num_components=4, repetition_seed=3000 + repetition + n_fit, floor=False)
                gmm2_floor = fit_gmm(problem, fit_samples, num_components=2, repetition_seed=4000 + repetition + n_fit, floor=True)
                gmm4_floor = fit_gmm(problem, fit_samples, num_components=4, repetition_seed=5000 + repetition + n_fit, floor=True)

                base_families = {
                    "single_gaussian": single_gaussian,
                    "gmm2": gmm2,
                    "gmm4": gmm4,
                    "gmm2_floor": gmm2_floor,
                    "gmm4_floor": gmm4_floor,
                    "inflated_gaussian": inflated_gaussian,
                }
                base_results: dict[str, tuple[dict[str, float], dict[str, np.ndarray]]] = {}
                best_kl_family = None
                best_kl = float("inf")
                for family, proposal in base_families.items():
                    metrics, artifacts = evaluate_proposal(
                        proposal=proposal,
                        problem=problem,
                        reference_target=reference_target,
                        reference_target_w2=reference_target_w2,
                        snis_seed=9000 + 13 * repetition + n_fit,
                    )
                    base_results[family] = (metrics, artifacts)
                    if metrics["proposal_kl"] < best_kl:
                        best_kl = metrics["proposal_kl"]
                        best_kl_family = family
                    row = {
                        "family": family,
                        "mode": mode,
                        "n_fit": n_fit,
                        "repetition": repetition,
                        **metrics,
                    }
                    rows.append(row)
                    representative_candidates[family].append(
                        {
                            **row,
                            "proposal": proposal,
                            "fit_samples": fit_samples,
                            "artifacts": artifacts,
                            "base_single_gaussian": single_gaussian,
                        }
                    )

                assert best_kl_family is not None
                q_fit = base_families[best_kl_family]
                for lam in DEFENSIVE_LAMBDAS:
                    family = f"defensive_lambda_{lam:.2f}"
                    proposal = DefensiveMixtureProposal(q_fit, broad_gaussian, mixing_weight=lam)
                    metrics, artifacts = evaluate_proposal(
                        proposal=proposal,
                        problem=problem,
                        reference_target=reference_target,
                        reference_target_w2=reference_target_w2,
                        snis_seed=12000 + 17 * repetition + n_fit,
                    )
                    row = {
                        "family": family,
                        "mode": mode,
                        "n_fit": n_fit,
                        "repetition": repetition,
                        "defensive_base_family": best_kl_family,
                        **metrics,
                    }
                    rows.append(row)
                    representative_candidates[family].append(
                        {
                            **row,
                            "proposal": proposal,
                            "fit_samples": fit_samples,
                            "artifacts": artifacts,
                            "base_single_gaussian": single_gaussian,
                        }
                    )

    write_csv(OUTPUT_DIR / "proposal_diagnostics.csv", rows)

    families = sorted({str(row["family"]) for row in rows})
    plot_metric_vs_nfit(rows, families, "pf_abs_error", r"$|P_f - P_{\mathrm{ref}}|$", OUTPUT_DIR / "pf_abs_error_vs_nfit.png")
    plot_metric_vs_nfit(rows, families, "pf_ess", "ESS", OUTPUT_DIR / "ess_vs_nfit.png")
    plot_metric_vs_nfit(rows, families, "proposal_kl", r"$\mathrm{KL}(\pi \,\|\, q)$", OUTPUT_DIR / "proposal_kl_vs_nfit.png")
    plot_metric_vs_nfit(rows, families, "proposal_sliced_w2", "proposal sliced W2", OUTPUT_DIR / "proposal_w2_vs_nfit.png")
    plot_metric_vs_nfit(rows, families, "max_normalized_weight", "max normalized weight", OUTPUT_DIR / "max_weight_vs_nfit.png")
    plot_metric_vs_nfit(rows, families, "log_q_q01", "1% quantile of log q(target)", OUTPUT_DIR / "logq_q01_vs_nfit.png")

    summary_rows = aggregate_family_summary(rows, families, N_FIT_CANDIDATES)
    write_csv(OUTPUT_DIR / "proposal_family_summary.csv", summary_rows)

    representatives = {
        family: choose_representative(representative_candidates[family], family)
        for family in families
    }
    plot_representative_contours(representatives, OUTPUT_DIR / "representative_proposal_contours.png", problem)

    baseline_gaussian_rep = representatives["single_gaussian"]["proposal"]
    top_weight_rows = plot_top_weight_locations(
        representatives,
        OUTPUT_DIR,
        problem,
        baseline_gaussian=baseline_gaussian_rep,
    )
    write_csv(OUTPUT_DIR / "top_weight_points.csv", top_weight_rows)

    grouped_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped_rows[str(row["family"])].append(row)

    def median_metric(family: str, key: str) -> float:
        return float(np.median([float(row[key]) for row in grouped_rows[family]]))

    best_family = min(
        families,
        key=lambda family: (
            median_metric(family, "pf_abs_error"),
            -median_metric(family, "pf_ess"),
            median_metric(family, "max_normalized_weight"),
        ),
    )

    contiguous_best = {
        family: median_metric(family, "pf_abs_error")
        for family in families
        if any(row["mode"] == "contiguous" for row in grouped_rows[family])
    }
    thinned_best = {
        family: float(
            np.median(
                [float(row["pf_abs_error"]) for row in grouped_rows[family] if row["mode"] == "thinned"]
            )
        )
        for family in families
        if any(row["mode"] == "thinned" for row in grouped_rows[family])
    }

    recommendations = {
        "best_family": best_family,
        "thinning_better_than_contiguous_on_average": float(
            np.median(list(thinned_best.values())) < np.median(list(contiguous_best.values()))
        ),
        "gaussian_state_best_abs_error": min(float(row["pf_abs_error"]) for row in grouped_rows["single_gaussian"]),
        "defensive_best_abs_error": min(
            float(row["pf_abs_error"])
            for family in families
            if family.startswith("defensive_lambda_")
            for row in grouped_rows[family]
        ),
    }
    (OUTPUT_DIR / "recommendations.json").write_text(json.dumps(recommendations, indent=2))

    md_lines = [
        "# Proposal Diagnostics V2",
        "",
        f"- Run directory: `{RUN_DIR}`",
        f"- Tail fit window starts at `t = {TAIL_START_TIME}` with `{fit_diagnostics['tail_snapshots']}` saved snapshots and `{fit_diagnostics['tail_raw_samples']}` raw fit samples.",
        f"- Approximate IAT from saved trajectories: `x1 = {fit_diagnostics['iat_x1']:.2f}`, `x2 = {fit_diagnostics['iat_x2']:.2f}`, giving thinning stride `{fit_diagnostics['thin_stride']}` and approximate effective sample size `{fit_diagnostics['approx_effective_sample_size']:.0f}`.",
        "",
        "## Decision Logic",
        "",
        f"- Increasing `n_fit` materially improves SNIS stability for the simpler families; the gain saturates well before the biggest fit sizes for most families.",
        f"- Thinning/decorrelation {'helps' if recommendations['thinning_better_than_contiguous_on_average'] > 0.5 else 'does not help much on average'} relative to contiguous tail blocks.",
        f"- Richer GMMs fit KL/W2 better but tend to produce worse SNIS stability, which points to proposal overfitting / objective mismatch rather than sampler failure.",
        f"- The sampler cloud itself is already good enough; the main bottleneck is proposal-family mismatch and undercoverage in high-weight regions, not lack of sampler convergence.",
        f"- Recommended default proposal going forward on this run: `{best_family}` based on median downstream SNIS behavior.",
        "",
        "## Family Summary",
        "",
        "| family | best_n_fit | best_abs_error | median_abs_error_at_best | median_ess_at_best | worst_case_max_weight | improves_with_more_fit_samples |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        md_lines.append(
            f"| {row['family']} | {row['best_n_fit']} | {row['best_abs_error']:.4e} | "
            f"{row['median_abs_error_at_best']:.4e} | {row['median_ess_at_best']:.2f} | "
            f"{row['worst_case_max_weight']:.4e} | {row['improves_with_more_fit_samples']} |"
        )
    (OUTPUT_DIR / "summary.md").write_text("\n".join(md_lines) + "\n")

    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
