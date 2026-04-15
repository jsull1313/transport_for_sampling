#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transport_sampling.registry import PROBLEM_REGISTRY
from transport_sampling.plotting import decorate_axes

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a naive Monte Carlo figure for the parabola rare-event problem."
    )
    parser.add_argument("--problem", default="parabola", choices=sorted(PROBLEM_REGISTRY))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/monte_carlo_baseline"),
    )
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260414)
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    problem = PROBLEM_REGISTRY[args.problem]()
    rng = np.random.default_rng(args.seed)
    samples = problem.sample_base(args.num_samples, rng)
    failure_mask = problem.event_indicator(samples)
    failures = samples[failure_mask]
    successes = samples[~failure_mask]

    pf_hat = float(np.mean(failure_mask))
    pf_ref = problem.reference_event_probability()
    count = int(np.sum(failure_mask))
    alpha = 0.05
    lower_95 = 0.0 if count == 0 else float(beta.ppf(alpha / 2.0, count, args.num_samples - count + 1))
    upper_95 = (
        1.0
        if count == args.num_samples
        else float(beta.ppf(1.0 - alpha / 2.0, count + 1, args.num_samples - count))
    )
    upper_ratio_vs_ref = upper_95 / pf_ref if pf_ref > 0.0 else float("inf")

    x = np.linspace(problem.x_limits[0], problem.x_limits[1], 300)
    y = np.linspace(problem.y_limits[0], problem.y_limits[1], 300)
    X, Y = np.meshgrid(x, y, indexing="xy")
    grid_points = np.column_stack((X.ravel(), Y.ravel()))
    base_density = np.exp(problem.base_logpdf(grid_points)).reshape(X.shape)

    fig, ax = plt.subplots(figsize=(9.0, 8.0), constrained_layout=True)
    levels = np.quantile(base_density.ravel(), [0.70, 0.84, 0.93, 0.975, 0.992])
    ax.contour(
        X,
        Y,
        base_density,
        levels=levels,
        linewidths=1.2,
        colors="#94a3b8",
    )
    if len(successes):
        ax.scatter(
            successes[:, 0],
            successes[:, 1],
            s=12,
            alpha=0.35,
            color="#2563eb",
            edgecolors="none",
            label="non-failure samples",
        )
    if len(failures):
        ax.scatter(
            failures[:, 0],
            failures[:, 1],
            s=26,
            alpha=0.95,
            color="#dc2626",
            edgecolors="white",
            linewidths=0.25,
            label="failure samples",
        )
    decorate_axes(ax, problem)
    ax.set_title(f"Naive Monte Carlo for {problem.name}")
    ax.legend(loc="upper right", frameon=True)

    annotation = (
        f"N = {args.num_samples}\n"
        f"failures = {count}\n"
        f"$\\hat P_f$ = {pf_hat:.5f}\n"
        f"$P_f^{{\\mathrm{{ref}}}}$ = {pf_ref:.3e}\n"
        f"95% CI = [{lower_95:.1e}, {upper_95:.1e}]\n"
        f"95% upper bound / $P_f^{{\\mathrm{{ref}}}}$ = {upper_ratio_vs_ref:.2e}"
    )
    ax.text(
        0.03,
        0.97,
        annotation,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "white",
            "edgecolor": "#cbd5e1",
            "alpha": 0.95,
        },
    )

    figure_path = args.output_dir / f"naive_monte_carlo_{problem.name}.png"
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary_path = args.output_dir / "summary.txt"
    summary_path.write_text(
        "\n".join(
            [
                f"num_samples={args.num_samples}",
                f"seed={args.seed}",
                f"problem={problem.name}",
                f"failure_count={count}",
                f"pf_hat={pf_hat:.12f}",
                f"pf_ref={pf_ref:.12f}",
                f"ci95_lower={lower_95:.12f}",
                f"ci95_upper={upper_95:.12f}",
                f"ci95_upper_over_pf_ref={upper_ratio_vs_ref:.12f}",
            ]
        )
        + "\n"
    )

    np.savez_compressed(
        args.output_dir / "monte_carlo_samples.npz",
        samples=samples,
        failure_mask=failure_mask,
    )

    print(figure_path)


if __name__ == "__main__":
    main()
