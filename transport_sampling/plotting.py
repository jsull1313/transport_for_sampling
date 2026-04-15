from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from transport_sampling.problems.base import Problem


def decorate_axes(ax: plt.Axes, problem: Problem) -> None:
    boundary = problem.domain_curve()
    ax.plot(boundary[:, 0], boundary[:, 1], linewidth=2.0, color="#0f172a")
    if hasattr(problem, "x_limits") and hasattr(problem, "y_limits"):
        ax.set_xlim(*problem.x_limits)
        ax.set_ylim(*problem.y_limits)
    ax.set_aspect("equal")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")


def plot_reference_contours(ax: plt.Axes, problem: Problem, bins: int) -> None:
    x_centers, y_centers, probs = problem.reference_density_grid(bins)
    positive = probs[probs > 0.0]
    if positive.size == 0:
        return
    levels = np.quantile(positive, [0.78, 0.88, 0.94, 0.975, 0.99])
    levels = np.unique(levels)
    if levels.size < 2:
        low = float(np.min(positive))
        high = float(np.max(positive))
        if high <= low:
            return
        levels = np.linspace(low, high, 5)[1:]
    ax.contour(
        x_centers,
        y_centers,
        probs,
        levels=levels,
        linewidths=1.1,
        colors="#94a3b8",
    )


def plot_point_cloud_convergence(
    output_path: Path,
    *,
    problem: Problem,
    snapshots_x: dict[int, np.ndarray],
    point_times: list[float],
    step_size: float,
    scatter_points: int,
    seed: int,
    bins: int,
) -> None:
    rng = np.random.default_rng(seed)
    panels = lookup_snapshots_for_times(snapshots_x, point_times, step_size)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for ax, (_, time_value, particles) in zip(axes.ravel(), panels):
        plot_reference_contours(ax, problem, bins)
        subset = particles if len(particles) <= scatter_points else particles[
            rng.choice(len(particles), size=scatter_points, replace=False)
        ]
        ax.scatter(
            subset[:, 0],
            subset[:, 1],
            s=8,
            alpha=0.45,
            color="#14746f",
            edgecolors="none",
        )
        decorate_axes(ax, problem)
        ax.set_title(f"t = {time_value:.2f}")

    fig.suptitle("Point-cloud convergence", fontsize=15, y=1.02)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_sample_wasserstein(
    output_path: Path,
    *,
    times: np.ndarray,
    wasserstein_values: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.5), constrained_layout=True)
    ax.plot(times, wasserstein_values, linewidth=2.2, color="#3a5a40")
    ax.set_xlabel("time")
    ax.set_ylabel("sample sliced W2")
    ax.set_title("Sample Wasserstein convergence")
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.22)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_sampler_diagnostics(
    output_path: Path,
    *,
    times: np.ndarray,
    metric_arrays: dict[str, np.ndarray],
) -> None:
    keys = [
        key
        for key in [
            "event_fraction",
            "mean_penalty_distance_sq",
            "mean_level_set",
            "max_level_set",
            "mamla_acceptance_rate",
            "mamla_mean_accept_prob",
            "mamla_rejection_rate",
            "mamla_mean_barrier",
        ]
        if key in metric_arrays
    ]
    if not keys:
        return

    fig, axes = plt.subplots(1, len(keys), figsize=(6.0 * len(keys), 4.8), constrained_layout=True)
    if len(keys) == 1:
        axes = [axes]

    labels = {
        "event_fraction": "fraction inside F",
        "mean_penalty_distance_sq": r"mean $\mathrm{dist}(x,F)^2$",
        "mean_level_set": r"mean $G(x)$",
        "max_level_set": r"max $G(x)$",
        "mamla_acceptance_rate": "acceptance rate",
        "mamla_mean_accept_prob": "mean accept prob",
        "mamla_rejection_rate": "rejection rate",
        "mamla_mean_barrier": "mean barrier value",
    }
    titles = {
        "event_fraction": "Inside-set fraction",
        "mean_penalty_distance_sq": "Penalty distance",
        "mean_level_set": "Mean level-set trace",
        "max_level_set": "Max level-set trace",
        "mamla_acceptance_rate": "MAMLA acceptance",
        "mamla_mean_accept_prob": "MAMLA mean accept prob",
        "mamla_rejection_rate": "MAMLA rejection",
        "mamla_mean_barrier": "MAMLA barrier trace",
    }
    colors = {
        "event_fraction": "#355070",
        "mean_penalty_distance_sq": "#9b2226",
        "mean_level_set": "#3a5a40",
        "max_level_set": "#bc6c25",
        "mamla_acceptance_rate": "#355070",
        "mamla_mean_accept_prob": "#3a5a40",
        "mamla_rejection_rate": "#9b2226",
        "mamla_mean_barrier": "#6d597a",
    }

    for ax, key in zip(axes, keys):
        ax.plot(times, metric_arrays[key], linewidth=2.0, color=colors[key])
        ax.set_xlabel("time")
        ax.set_ylabel(labels[key])
        ax.set_title(titles[key])
        ax.grid(alpha=0.22)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_proposal_metrics(
    output_path: Path,
    *,
    times: np.ndarray,
    proposal_kl: np.ndarray,
    proposal_w2: np.ndarray,
    proposal_pf_error: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)

    axes[0].plot(times, proposal_kl, linewidth=2.0, color="#355070")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel(r"$\mathrm{KL}(\pi \,\|\, q_t)$")
    axes[0].set_title("Proposal KL")
    axes[0].set_ylim(bottom=0.0)
    axes[0].grid(alpha=0.22)

    axes[1].plot(times, proposal_w2, linewidth=2.0, color="#3a5a40")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("proposal sliced W2")
    axes[1].set_title("Proposal Wasserstein")
    axes[1].set_ylim(bottom=0.0)
    axes[1].grid(alpha=0.22)

    axes[2].plot(times, proposal_pf_error, linewidth=2.0, color="#9b2226")
    axes[2].set_xlabel("time")
    axes[2].set_ylabel(r"$|P_f - P_{\mathrm{ref}}|$")
    axes[2].set_title("Failure-probability error")
    axes[2].set_ylim(bottom=0.0)
    axes[2].grid(alpha=0.22)

    fig.suptitle("Proposal metrics versus time", fontsize=15, y=1.02)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def lookup_snapshots_for_times(
    snapshots_x: dict[int, np.ndarray],
    point_times: list[float],
    step_size: float,
) -> list[tuple[int, float, np.ndarray]]:
    available_steps = sorted(snapshots_x)
    selected: list[tuple[int, float, np.ndarray]] = []
    for time_value in point_times:
        requested = int(round(time_value / step_size))
        nearest = min(available_steps, key=lambda step: abs(step - requested))
        selected.append((nearest, nearest * step_size, snapshots_x[nearest]))
    return selected
