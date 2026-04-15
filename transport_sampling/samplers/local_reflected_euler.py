from __future__ import annotations

import math

import numpy as np

from transport_sampling.problems.base import Problem

from .base import Sampler


def _boundary_hit_bisection(
    x_inside: np.ndarray,
    y_outside: np.ndarray,
    *,
    problem: Problem,
    max_iterations: int,
    tolerance: float,
    inside_slack: float,
) -> tuple[np.ndarray, dict[str, float]]:
    left = x_inside.copy()
    right = y_outside.copy()
    left_values = problem.level_set(left)
    right_values = problem.level_set(right)
    level_set_evals = float(len(left) + len(right))
    grad_evals = 0.0
    if np.any(left_values > inside_slack):
        gradients = problem.level_set_gradient(left)
        grad_evals += float(len(left))
        grad_norm_sq = np.sum(gradients**2, axis=1, keepdims=True)
        adjustment = np.maximum(left_values + inside_slack, 0.0)[:, None]
        left = left - adjustment * gradients / np.maximum(grad_norm_sq, 1.0e-14)
        left_values = problem.level_set(left)
        level_set_evals += float(len(left))
    if np.any(left_values > inside_slack):
        raise ValueError("Bisection start point must be inside the domain.")
    if np.any(right_values <= 0.0):
        raise ValueError("Bisection end point must be outside the domain.")

    for _ in range(max_iterations):
        midpoint = 0.5 * (left + right)
        mid_values = problem.level_set(midpoint)
        level_set_evals += float(len(midpoint))
        go_right = mid_values <= 0.0
        left = np.where(go_right[:, None], midpoint, left)
        right = np.where(go_right[:, None], right, midpoint)
        if np.max(np.linalg.norm(right - left, axis=1)) <= tolerance:
            break
    return 0.5 * (left + right), {
        "cost_G_evals": level_set_evals,
        "cost_level_set_gradient_evals": grad_evals,
    }


class LocalHalfspaceReflectedEulerSampler(Sampler):
    name = "local_reflected_euler"

    def __init__(
        self,
        *,
        hit_tolerance: float = 1.0e-10,
        hit_max_iterations: int = 80,
        max_reflections: int = 8,
        inward_nudge: float = 1.0e-12,
    ) -> None:
        self.hit_tolerance = hit_tolerance
        self.hit_max_iterations = hit_max_iterations
        self.max_reflections = max_reflections
        self.inward_nudge = inward_nudge

    def get_metadata(self) -> dict[str, object]:
        return {
            "hit_tolerance": self.hit_tolerance,
            "hit_max_iterations": self.hit_max_iterations,
            "max_reflections": self.max_reflections,
            "inward_nudge": self.inward_nudge,
        }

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
            "mean_reflection_distance": 0.0,
            "local_reflection_rate": 0.0,
            "boundary_hit_residual": 0.0,
            "post_reflection_violation": 0.0,
            "mean_reflection_rounds": 0.0,
        }

    def step(
        self,
        particles: np.ndarray,
        *,
        problem: Problem,
        step_size: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, float]]:
        gradients = problem.base_potential_gradient(particles)
        proposal = (
            particles
            - step_size * gradients
            + math.sqrt(2.0 * step_size) * rng.normal(size=particles.shape)
        )
        inside_mask = problem.event_indicator(proposal)
        updated = proposal.copy()

        reflected_count = int(np.sum(~inside_mask))
        mean_reflection_distance = 0.0
        boundary_residual = 0.0
        post_reflection_violation = 0.0
        reflection_rounds = 0.0
        boundary_hit_solves = 0.0
        boundary_hit_g_evals = 0.0
        boundary_hit_grad_evals = 0.0

        if reflected_count:
            exterior_points = proposal[~inside_mask].copy()
            interior_points = particles[~inside_mask].copy()
            reflected_points = exterior_points.copy()
            total_reflection_displacement = np.zeros(reflected_count)

            unresolved = np.ones(reflected_count, dtype=bool)
            for reflection_round in range(1, self.max_reflections + 1):
                if not np.any(unresolved):
                    break
                hit_points, hit_info = _boundary_hit_bisection(
                    interior_points[unresolved],
                    reflected_points[unresolved],
                    problem=problem,
                    max_iterations=self.hit_max_iterations,
                    tolerance=self.hit_tolerance,
                    inside_slack=1.0e-9,
                )
                boundary_hit_solves += float(np.sum(unresolved))
                boundary_hit_g_evals += hit_info["cost_G_evals"]
                boundary_hit_grad_evals += hit_info["cost_level_set_gradient_evals"]
                boundary_residual = max(
                    boundary_residual,
                    float(np.max(np.abs(problem.level_set(hit_points)))),
                )
                normals = problem.level_set_gradient(hit_points)
                normal_norms = np.linalg.norm(normals, axis=1, keepdims=True)
                normals = normals / np.maximum(normal_norms, 1.0e-14)

                overshoot = reflected_points[unresolved] - hit_points
                signed_distance = np.sum(overshoot * normals, axis=1, keepdims=True)
                newly_reflected = reflected_points[unresolved] - 2.0 * signed_distance * normals
                total_reflection_displacement[unresolved] += np.linalg.norm(
                    newly_reflected - reflected_points[unresolved],
                    axis=1,
                )
                reflected_points[unresolved] = newly_reflected

                still_outside_subset = problem.level_set(newly_reflected) > 0.0
                full_mask = unresolved.copy()
                full_mask[unresolved] = still_outside_subset
                unresolved = full_mask
                if np.any(unresolved):
                    boundary_points = hit_points[still_outside_subset]
                    boundary_normals = normals[still_outside_subset]
                    interior_points[unresolved] = (
                        boundary_points - self.inward_nudge * boundary_normals
                    )
                reflection_rounds = float(reflection_round)

            updated[~inside_mask] = reflected_points
            mean_reflection_distance = float(
                np.mean(total_reflection_displacement)
            )
            post_reflection_violation = float(
                np.max(np.maximum(problem.level_set(updated[~inside_mask]), 0.0))
            )

        diagnostics = {
            "mean_reflection_distance": mean_reflection_distance,
            "local_reflection_rate": reflected_count / len(particles),
            "boundary_hit_residual": boundary_residual,
            "post_reflection_violation": post_reflection_violation,
            "mean_reflection_rounds": reflection_rounds,
            "cost_particle_updates": float(len(particles)),
            "cost_gradient_evals": float(len(particles)),
            "cost_G_evals": float(len(particles) + reflected_count) + float(boundary_hit_g_evals),
            "cost_gaussian_draws": float(np.prod(particles.shape)),
            "cost_boundary_hit_solves": boundary_hit_solves,
            "cost_level_set_gradient_evals": float(reflected_count) + float(boundary_hit_grad_evals),
        }
        return updated, diagnostics
