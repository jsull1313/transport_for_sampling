#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transport_sampling.plotting import decorate_axes
from transport_sampling.registry import PROBLEM_REGISTRY

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the prior density and the conditional-on-failure density."
    )
    parser.add_argument("--problem", default="hard_parabola", choices=sorted(PROBLEM_REGISTRY))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/conditioning_demo"),
    )
    parser.add_argument("--grid-size", type=int, default=350)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    problem = PROBLEM_REGISTRY[args.problem]()
    x = np.linspace(problem.x_limits[0], problem.x_limits[1], args.grid_size)
    y = np.linspace(problem.y_limits[0], problem.y_limits[1], args.grid_size)
    X, Y = np.meshgrid(x, y, indexing="xy")
    grid_points = np.column_stack((X.ravel(), Y.ravel()))

    prior_density = np.exp(problem.base_logpdf(grid_points)).reshape(X.shape)
    failure_mask = problem.event_indicator(grid_points).reshape(X.shape)
    conditional_density = np.where(
        failure_mask,
        prior_density / problem.reference_event_probability(),
        0.0,
    )

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(color="white")
    prior_norm = Normalize(vmin=0.0, vmax=float(np.max(prior_density)))
    conditional_norm = Normalize(vmin=0.0, vmax=float(np.max(conditional_density)))

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), constrained_layout=True)

    prior_im = axes[0].pcolormesh(
        X,
        Y,
        np.ma.masked_less_equal(prior_density, 0.0),
        shading="nearest",
        cmap=cmap,
        norm=prior_norm,
    )
    decorate_axes(axes[0], problem)
    axes[0].set_title("Prior density with failure set")
    axes[0].text(
        0.03,
        0.97,
        f"$P(F)$ = {problem.reference_event_probability():.3e}",
        transform=axes[0].transAxes,
        va="top",
        ha="left",
        fontsize=11,
        color="white",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#0f172a",
            "edgecolor": "#cbd5e1",
            "alpha": 0.92,
        },
    )

    prior_colorbar = fig.colorbar(
        prior_im,
        ax=axes[0],
        fraction=0.046,
        pad=0.03,
    )
    prior_colorbar.set_label("prior density")

    conditional_im = axes[1].pcolormesh(
        X,
        Y,
        np.ma.masked_less_equal(conditional_density, 0.0),
        shading="nearest",
        cmap=cmap,
        norm=conditional_norm,
    )
    decorate_axes(axes[1], problem)
    axes[1].set_title("Conditional density given failure")

    colorbar = fig.colorbar(
        conditional_im,
        ax=axes[1],
        fraction=0.046,
        pad=0.03,
    )
    colorbar.set_label(r"conditional density $p(x \mid F)$")

    figure_path = args.output_dir / f"conditioning_demo_{problem.name}.png"
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    (args.output_dir / "summary.txt").write_text(
        "\n".join(
            [
                f"problem={problem.name}",
                f"grid_size={args.grid_size}",
                f"reference_failure_probability={problem.reference_event_probability():.12e}",
                f"prior_density_max={float(np.max(prior_density)):.12e}",
                f"conditional_density_max={float(np.max(conditional_density)):.12e}",
            ]
        )
        + "\n"
    )

    print(figure_path)


if __name__ == "__main__":
    main()
