from __future__ import annotations

import math

import numpy as np

from transport_sampling.problems.base import Problem

from .base import Sampler


class ReflectedEulerSampler(Sampler):
    name = "reflected_euler"

    def initialize(
        self,
        problem: Problem,
        num_particles: int,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return problem.initialize_particles(num_particles)

    def observe(self, particles: np.ndarray, *, problem: Problem) -> dict[str, float]:
        return {"mean_reflection_distance": 0.0}

    def step(
        self,
        particles: np.ndarray,
        *,
        problem: Problem,
        step_size: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, float]]:
        proposal = (1.0 - step_size) * particles + math.sqrt(2.0 * step_size) * rng.normal(
            size=particles.shape
        )
        reflected = problem.project_to_domain(proposal)
        diagnostics = {
            "mean_reflection_distance": float(np.mean(np.linalg.norm(reflected - proposal, axis=1))),
            "cost_particle_updates": float(len(particles)),
            "cost_projections": float(len(particles)),
            "cost_gaussian_draws": float(np.prod(particles.shape)),
        }
        return reflected, diagnostics
