from __future__ import annotations

import math

import numpy as np

from transport_sampling.problems.base import Problem

from .base import Sampler


class GradientFreeALDISampler(Sampler):
    name = "aldi_gradient_free"

    def __init__(
        self,
        *,
        smoothing_scale: float = 0.05,
        smoothing_shift: float | None = None,
        initialization: str = "base",
        initial_jitter: float = 0.5,
    ) -> None:
        if initialization not in {"base", "projected_origin_jitter"}:
            raise ValueError(
                "initialization must be either 'base' or 'projected_origin_jitter'."
            )
        self.smoothing_scale = smoothing_scale
        self.smoothing_shift = (
            smoothing_shift
            if smoothing_shift is not None
            else max(
                smoothing_scale,
                2.0 * smoothing_scale * math.log(max(2.0, 1.0 / smoothing_scale)),
            )
        )
        self.initialization = initialization
        self.initial_jitter = initial_jitter

    def get_metadata(self) -> dict[str, object]:
        return {
            "smoothing_scale": self.smoothing_scale,
            "smoothing_shift": self.smoothing_shift,
            "initialization": self.initialization,
            "initial_jitter": self.initial_jitter,
            "gradient_free": True,
        }

    def initialize(
        self,
        problem: Problem,
        num_particles: int,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if num_particles <= problem.dimension + 1:
            raise ValueError(
                "Gradient-free ALDI requires num_particles > dimension + 1 for the "
                "nondegenerate finite-ensemble regime described in the ALDI paper."
            )
        if self.initialization == "base":
            return problem.sample_base(num_particles, rng)

        origin_cloud = problem.initialize_particles(num_particles)
        return origin_cloud + self.initial_jitter * rng.normal(size=origin_cloud.shape)

    def observe(self, particles: np.ndarray, *, problem: Problem) -> dict[str, float]:
        centered = particles - np.mean(particles, axis=0, keepdims=True)
        covariance = centered.T @ centered / len(particles)
        forward_values = problem.aldi_forward_map(
            particles,
            smoothing_scale=self.smoothing_scale,
            smoothing_shift=self.smoothing_shift,
        )
        return {
            "aldi_cov_trace": float(np.trace(covariance)),
            "aldi_centered_norm": float(np.mean(np.linalg.norm(centered, axis=1))),
            "aldi_forward_mean": float(np.mean(forward_values)),
            "aldi_forward_std": float(np.std(forward_values)),
        }

    def step(
        self,
        particles: np.ndarray,
        *,
        problem: Problem,
        step_size: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, float]]:
        num_particles, dimension = particles.shape
        centered = particles - np.mean(particles, axis=0, keepdims=True)
        covariance = centered.T @ centered / num_particles

        forward_values = problem.aldi_forward_map(
            particles,
            smoothing_scale=self.smoothing_scale,
            smoothing_shift=self.smoothing_shift,
        )
        observation = problem.aldi_observation(
            smoothing_scale=self.smoothing_scale,
            smoothing_shift=self.smoothing_shift,
        )
        observation_inv_cov = problem.aldi_observation_inverse_covariance(
            smoothing_scale=self.smoothing_scale,
            smoothing_shift=self.smoothing_shift,
        )
        forward_centered = forward_values - np.mean(forward_values, axis=0, keepdims=True)
        cross_covariance = centered.T @ forward_centered / num_particles
        weighted_residuals = (forward_values - observation[None, :]) @ observation_inv_cov.T
        misfit_drift = weighted_residuals @ cross_covariance.T

        base_gradients = problem.base_potential_gradient(particles)
        prior_drift = base_gradients @ covariance.T

        correction = ((dimension + 1.0) / num_particles) * centered
        gaussian_matrix = rng.normal(size=(num_particles, num_particles))
        noise = (gaussian_matrix @ centered) / math.sqrt(num_particles)

        updated = (
            particles
            - step_size * (misfit_drift + prior_drift)
            + step_size * correction
            + math.sqrt(2.0 * step_size) * noise
        )

        return updated, {
            "cost_particle_updates": float(num_particles),
            "cost_forward_evals": float(num_particles),
            "cost_gradient_evals": float(num_particles),
            "cost_covariance_builds": 1.0,
            "cost_cross_covariance_builds": 1.0,
            "cost_centering_ops": 2.0,
            "cost_noise_matrix_draws": float(num_particles * num_particles),
        }
