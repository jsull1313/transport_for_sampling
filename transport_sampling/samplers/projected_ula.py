from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from transport_sampling.problems.base import Problem

from .base import Sampler


ArrayFn = Callable[[np.ndarray], np.ndarray]


def _projected_ula_step(
    particles: np.ndarray,
    *,
    grad_U: ArrayFn,
    G: ArrayFn,
    project_to_F: ArrayFn,
    step_size: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, float]]:
    gradients = grad_U(particles)
    proposal = (
        particles
        - step_size * gradients
        + math.sqrt(2.0 * step_size) * rng.normal(size=particles.shape)
    )
    proposal_g = G(proposal)
    outside_mask = proposal_g > 0.0
    updated = proposal.copy()
    if np.any(outside_mask):
        updated[outside_mask] = project_to_F(proposal[outside_mask])
    updated_g = G(updated)

    diagnostics = {
        "mean_projection_distance": float(np.mean(np.linalg.norm(updated - proposal, axis=1))),
        "projection_rate": float(np.mean(outside_mask)),
        "post_projection_violation": float(np.max(np.maximum(updated_g, 0.0))),
        "cost_particle_updates": float(len(particles)),
        "cost_gradient_evals": float(len(particles)),
        "cost_G_evals": float(2 * len(particles)),
        "cost_gaussian_draws": float(np.prod(particles.shape)),
        "cost_projections": float(np.sum(outside_mask)),
    }
    return updated, diagnostics


def projected_ula(
    x0: np.ndarray,
    *,
    grad_U: ArrayFn,
    G: ArrayFn,
    project_to_F: ArrayFn,
    step_size: float,
    n_steps: int,
    burn_in: int = 0,
    thinning: int = 1,
    rng_seed: int = 0,
) -> np.ndarray:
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
        particles, _ = _projected_ula_step(
            particles,
            grad_U=grad_U,
            G=G,
            project_to_F=project_to_F,
            step_size=step_size,
            rng=rng,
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


class ProjectedULASampler(Sampler):
    name = "projected_ula"

    def initialize(
        self,
        problem: Problem,
        num_particles: int,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return problem.initialize_particles(num_particles)

    def observe(self, particles: np.ndarray, *, problem: Problem) -> dict[str, float]:
        return {
            "mean_projection_distance": 0.0,
            "projection_rate": 0.0,
            "post_projection_violation": 0.0,
        }

    def step(
        self,
        particles: np.ndarray,
        *,
        problem: Problem,
        step_size: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, float]]:
        return _projected_ula_step(
            particles,
            grad_U=problem.base_potential_gradient,
            G=problem.level_set,
            project_to_F=problem.project_to_domain_numeric,
            step_size=step_size,
            rng=rng,
        )
