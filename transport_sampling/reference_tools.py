from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np

from transport_sampling.problems.base import Problem


LogpdfFn = Callable[[np.ndarray], np.ndarray]


def fixed_random_directions(num_directions: int, seed: int) -> np.ndarray:
    if num_directions <= 0:
        raise ValueError("num_directions must be positive.")
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(num_directions, 2))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions /= np.maximum(norms, 1.0e-14)
    return directions


def sliced_w2_with_directions(
    points: np.ndarray,
    reference: np.ndarray,
    *,
    directions: np.ndarray,
) -> float:
    values = []
    for direction in np.asarray(directions, dtype=float):
        x = np.asarray(points, dtype=float) @ direction
        y = np.asarray(reference, dtype=float) @ direction
        num_quantiles = max(len(x), len(y))
        quantiles = (np.arange(num_quantiles, dtype=float) + 0.5) / num_quantiles
        x_quantiles = np.quantile(np.sort(x), quantiles, method="linear")
        y_quantiles = np.quantile(np.sort(y), quantiles, method="linear")
        values.append(float(np.sqrt(np.mean((x_quantiles - y_quantiles) ** 2))))
    return float(np.sqrt(np.mean(np.square(values))))


def grid_logpdf_to_density(
    *,
    problem: Problem,
    logpdf_fn: LogpdfFn,
    bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if bins <= 1:
        raise ValueError("bins must be greater than 1.")
    x_edges = np.linspace(problem.x_limits[0], problem.x_limits[1], bins + 1)
    y_edges = np.linspace(problem.y_limits[0], problem.y_limits[1], bins + 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    X, Y = np.meshgrid(x_centers, y_centers, indexing="xy")
    grid = np.column_stack((X.ravel(), Y.ravel()))
    logw = np.asarray(logpdf_fn(grid), dtype=float)
    finite = np.isfinite(logw)
    if not np.any(finite):
        raise ValueError("Log-density is non-finite on the entire grid.")
    stabilized = np.full_like(logw, -1.0e12, dtype=float)
    stabilized[finite] = logw[finite] - np.max(logw[finite])
    probs = np.exp(stabilized).reshape(X.shape)
    probs /= np.sum(probs)
    return x_edges, y_edges, X, Y, probs


def sample_from_grid_logpdf(
    *,
    problem: Problem,
    logpdf_fn: LogpdfFn,
    bins: int,
    num_samples: int,
    seed: int,
) -> np.ndarray:
    x_edges, y_edges, _, _, probs = grid_logpdf_to_density(problem=problem, logpdf_fn=logpdf_fn, bins=bins)
    rng = np.random.default_rng(seed)
    flat_probs = probs.ravel()
    flat_index = rng.choice(flat_probs.size, size=num_samples, replace=True, p=flat_probs)
    iy, ix = np.divmod(flat_index, probs.shape[1])
    x = rng.uniform(x_edges[ix], x_edges[ix + 1])
    y = rng.uniform(y_edges[iy], y_edges[iy + 1])
    return np.column_stack((x, y))


def save_reference_bundle(
    path: Path,
    *,
    samples: np.ndarray,
    directions: np.ndarray,
    metadata: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        samples=np.asarray(samples, dtype=float),
        directions=np.asarray(directions, dtype=float),
    )
    (path.with_suffix(".json")).write_text(__import__("json").dumps(metadata, indent=2) + "\n")
