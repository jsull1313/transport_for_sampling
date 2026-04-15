from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from transport_sampling.problems.base import Problem

from .base import Sampler


ArrayFn = Callable[[np.ndarray], np.ndarray]


def penalized_langevin(
    x0: np.ndarray,
    *,
    grad_U: ArrayFn,
    G: ArrayFn,
    project_to_F: ArrayFn,
    step_size: float,
    penalty_lambda: float,
    n_steps: int,
    burn_in: int = 0,
    thinning: int = 1,
    rng_seed: int = 0,
) -> np.ndarray:
    if penalty_lambda <= 0.0:
        raise ValueError("penalty_lambda must be positive.")
    if thinning < 1:
        raise ValueError("thinning must be at least 1.")
    if burn_in < 0:
        raise ValueError("burn_in must be nonnegative.")

    particles = np.asarray(x0, dtype=float)
    squeeze = particles.ndim == 1
    particles = np.atleast_2d(particles)
    rng = np.random.default_rng(rng_seed)

    retained: list[np.ndarray] = []
    for step in range(n_steps):
        projections = project_to_F(particles)
        drift = grad_U(particles) + (particles - projections) / penalty_lambda
        particles = (
            particles
            - step_size * drift
            + math.sqrt(2.0 * step_size) * rng.normal(size=particles.shape)
        )
        if step + 1 <= burn_in:
            continue
        if (step + 1 - burn_in) % thinning == 0:
            retained.append(particles.copy())

    if not retained:
        result = np.empty((0,) + particles.shape, dtype=float)
    else:
        result = np.stack(retained, axis=0)
    if squeeze:
        return result[:, 0, :]
    return result


class PenalizedLangevinSampler(Sampler):
    name = "penalized_langevin"

    def __init__(
        self,
        *,
        penalty_lambda: float = 0.05,
        projection_mode: str = "analytic",
    ) -> None:
        if penalty_lambda <= 0.0:
            raise ValueError("penalty_lambda must be positive.")
        if projection_mode not in {"analytic", "numeric"}:
            raise ValueError("projection_mode must be 'analytic' or 'numeric'.")
        self.penalty_lambda = penalty_lambda
        self.projection_mode = projection_mode

    def get_metadata(self) -> dict[str, object]:
        return {
            "penalty_lambda": self.penalty_lambda,
            "projection_mode": self.projection_mode,
        }

    def _project(self, problem: Problem, points: np.ndarray) -> np.ndarray:
        if self.projection_mode == "numeric":
            return problem.project_to_domain_numeric(points)
        return problem.project_to_domain(points)

    def initialize(
        self,
        problem: Problem,
        num_particles: int,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return problem.initialize_particles(num_particles)

    def observe(self, particles: np.ndarray, *, problem: Problem) -> dict[str, float]:
        projections = self._project(problem, particles)
        sqdist = np.sum((particles - projections) ** 2, axis=1)
        level_values = problem.level_set(particles)
        return {
            "mean_penalty_distance_sq": float(np.mean(sqdist)),
            "mean_level_set": float(np.mean(level_values)),
            "max_level_set": float(np.max(level_values)),
        }

    def step(
        self,
        particles: np.ndarray,
        *,
        problem: Problem,
        step_size: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, float]]:
        projections = self._project(problem, particles)
        drift = problem.base_potential_gradient(particles) + (
            particles - projections
        ) / self.penalty_lambda
        updated = (
            particles
            - step_size * drift
            + math.sqrt(2.0 * step_size) * rng.normal(size=particles.shape)
        )
        sqdist = np.sum((particles - projections) ** 2, axis=1)
        diagnostics = {
            "fraction_inside": float(np.mean(problem.event_indicator(particles))),
            "cost_particle_updates": float(len(particles)),
            "cost_gradient_evals": float(len(particles)),
            "cost_gaussian_draws": float(np.prod(particles.shape)),
            "cost_projections": float(len(particles)),
            "cost_penalty_distance_sq_sum": float(np.sum(sqdist)),
        }
        return updated, diagnostics
