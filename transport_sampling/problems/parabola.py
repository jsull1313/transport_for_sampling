from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from .base import Problem


SQRT2 = math.sqrt(2.0)


def to_uv(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = (points[:, 0] + points[:, 1]) / SQRT2
    v = (points[:, 0] - points[:, 1]) / SQRT2
    return u, v


def from_uv(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.column_stack(((u + v) / SQRT2, (u - v) / SQRT2))


def boundary_u(v: np.ndarray) -> np.ndarray:
    return 0.2 * v**2 + 2.5


class ParabolaProblem(Problem):
    name = "parabola"
    default_coordinate_system = "flattened"

    def __init__(
        self,
        *,
        mean: tuple[float, float] = (0.0, 0.0),
        variance: float = 1.0,
        x_limits: tuple[float, float] = (-1.0, 5.75),
        y_limits: tuple[float, float] = (-1.0, 5.75),
        support_clip_tol: float = 1.0e-12,
    ) -> None:
        if variance <= 0.0:
            raise ValueError("variance must be positive.")
        self.mean = np.asarray(mean, dtype=float)
        self.variance = float(variance)
        self.std = math.sqrt(self.variance)
        self.x_limits = x_limits
        self.y_limits = y_limits
        self.support_clip_tol = support_clip_tol
        self.mean_u = float((self.mean[0] + self.mean[1]) / SQRT2)
        self.mean_v = float((self.mean[0] - self.mean[1]) / SQRT2)
        self._reference_pf = self._compute_reference_pf()

    def _compute_reference_pf(self) -> float:
        v_grid = np.linspace(self.mean_v - 8.0 * self.std, self.mean_v + 8.0 * self.std, 40001)
        integrand = norm.pdf(v_grid, loc=self.mean_v, scale=self.std) * norm.sf(
            boundary_u(v_grid),
            loc=self.mean_u,
            scale=self.std,
        )
        return float(np.trapezoid(integrand, v_grid))

    def initialize_particles(self, num_particles: int) -> np.ndarray:
        initial_point = self.mean[None, :]
        reflected_initial = self.project_to_domain(initial_point)[0]
        return np.repeat(reflected_initial[None, :], num_particles, axis=0)

    def sample_base(self, num_samples: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(loc=self.mean, scale=self.std, size=(num_samples, 2))

    def _analytic_project_to_domain(self, points: np.ndarray) -> np.ndarray:
        u, v = to_uv(points)
        u_boundary = boundary_u(v)
        inside_mask = u >= u_boundary

        projected_u = u.copy()
        projected_v = v.copy()

        outside_idx = np.flatnonzero(~inside_mask)
        if outside_idx.size:
            u_out = u[outside_idx]
            v_out = v[outside_idx]
            s = v_out.copy()
            for _ in range(8):
                residual = 0.08 * s**3 + (2.0 - 0.4 * u_out) * s - v_out
                jacobian = 0.24 * s**2 + (2.0 - 0.4 * u_out)
                s = s - residual / jacobian
            projected_v[outside_idx] = s
            projected_u[outside_idx] = boundary_u(s)

        return from_uv(projected_u, projected_v)

    def project_to_domain(self, points: np.ndarray) -> np.ndarray:
        return self._analytic_project_to_domain(points)

    def project_to_domain_numeric(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        projected = points.copy()
        outside_mask = self.level_set(points) > 0.0
        if not np.any(outside_mask):
            return projected

        warm_start = self._analytic_project_to_domain(points[outside_mask])

        for local_index, point in enumerate(points[outside_mask]):
            if self.level_set(point[None, :])[0] <= 0.0:
                continue

            initial_guess = warm_start[local_index]

            def objective(candidate: np.ndarray) -> float:
                diff = candidate - point
                return 0.5 * float(diff @ diff)

            def objective_jac(candidate: np.ndarray) -> np.ndarray:
                return candidate - point

            constraint = {
                "type": "ineq",
                "fun": lambda candidate: -float(self.level_set(candidate[None, :])[0]),
                "jac": lambda candidate: -self.level_set_gradient(candidate[None, :])[0],
            }
            result = minimize(
                objective,
                x0=initial_guess,
                jac=objective_jac,
                constraints=[constraint],
                method="SLSQP",
                options={"ftol": 1.0e-12, "maxiter": 100, "disp": False},
            )
            candidate = result.x if result.success else initial_guess
            if self.level_set(candidate[None, :])[0] > 1.0e-8:
                candidate = initial_guess
            projected[np.flatnonzero(outside_mask)[local_index]] = candidate

        return projected

    def sample_target(self, num_samples: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        v_grid = np.linspace(self.mean_v - 8.0 * self.std, self.mean_v + 8.0 * self.std, 20001)
        dv = v_grid[1] - v_grid[0]

        log_weights = norm.logpdf(v_grid, loc=self.mean_v, scale=self.std) + norm.logsf(
            boundary_u(v_grid),
            loc=self.mean_u,
            scale=self.std,
        )
        log_weights -= log_weights.max()
        weights = np.exp(log_weights)

        cdf = np.concatenate([[0.0], np.cumsum((weights[:-1] + weights[1:]) * 0.5 * dv)])
        cdf /= cdf[-1]

        v = np.interp(rng.random(num_samples), cdf, v_grid)
        thresholds = boundary_u(v)
        u = norm.isf(
            rng.random(num_samples) * norm.sf(thresholds, loc=self.mean_u, scale=self.std),
            loc=self.mean_u,
            scale=self.std,
        )
        return from_uv(u, v)

    def target_logpdf(self, points: np.ndarray) -> np.ndarray:
        inside = self.event_indicator(points)
        logp = self.base_logpdf(points) - math.log(self._reference_pf)
        return np.where(inside, logp, -np.inf)

    def base_logpdf(self, points: np.ndarray) -> np.ndarray:
        centered = points - self.mean
        dimension = points.shape[1]
        quadratic = np.sum(centered**2, axis=1) / self.variance
        log_normalizer = dimension * 0.5 * math.log(2.0 * math.pi * self.variance)
        return -0.5 * quadratic - log_normalizer

    def base_potential_gradient(self, points: np.ndarray) -> np.ndarray:
        return (points - self.mean) / self.variance

    def event_indicator(self, points: np.ndarray) -> np.ndarray:
        return self.level_set(points) <= 1.0e-9

    def level_set(self, points: np.ndarray) -> np.ndarray:
        u, v = to_uv(points)
        return boundary_u(v) - u

    def level_set_gradient(self, points: np.ndarray) -> np.ndarray:
        return -self.rare_event_margin_gradient(points)

    def reference_event_probability(self) -> float:
        return self._reference_pf

    def rare_event_margin(self, points: np.ndarray) -> np.ndarray:
        u, v = to_uv(points)
        return u - boundary_u(v)

    def rare_event_margin_gradient(self, points: np.ndarray) -> np.ndarray:
        _, v = to_uv(points)
        grad_x1 = (1.0 - 0.4 * v) / SQRT2
        grad_x2 = (1.0 + 0.4 * v) / SQRT2
        return np.column_stack((grad_x1, grad_x2))

    def to_coordinates(self, points: np.ndarray, system: str) -> np.ndarray:
        if system == "state":
            return points.copy()
        if system == "flattened":
            u, v = to_uv(points)
            y = u - boundary_u(v)
            coords = np.column_stack((y, v))
            tiny_negative = (coords[:, 0] < 0.0) & (coords[:, 0] >= -self.support_clip_tol)
            coords[tiny_negative, 0] = 0.0
            return coords
        raise ValueError(f"Unknown coordinate system: {system}")

    def from_coordinates(self, coords: np.ndarray, system: str) -> np.ndarray:
        if system == "state":
            return coords.copy()
        if system == "flattened":
            y = coords[:, 0]
            z = coords[:, 1]
            u = y + boundary_u(z)
            v = z
            return from_uv(u, v)
        raise ValueError(f"Unknown coordinate system: {system}")

    def storage_views(self, particles: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "state": particles.copy(),
            "flattened": self.to_coordinates(particles, "flattened"),
        }

    def aldi_potential_gradient(
        self,
        points: np.ndarray,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        if smoothing_scale <= 0.0:
            raise ValueError("smoothing_scale must be positive.")
        margin = self.rare_event_margin(points)
        grad_margin = self.rare_event_margin_gradient(points)
        scaled = (margin + smoothing_shift) / smoothing_scale
        soft_event_factor = expit(-scaled) / smoothing_scale
        base_gradient = self.base_potential_gradient(points)
        return base_gradient - soft_event_factor[:, None] * grad_margin

    def aldi_forward_map(
        self,
        points: np.ndarray,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        if smoothing_scale <= 0.0:
            raise ValueError("smoothing_scale must be positive.")
        margin = self.rare_event_margin(points)
        scaled = -(margin + smoothing_shift) / smoothing_scale
        soft_misfit = np.logaddexp(0.0, scaled)
        forward = np.sqrt(2.0 * np.maximum(soft_misfit, 0.0))
        return forward[:, None]

    def aldi_observation(
        self,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        _ = smoothing_scale
        _ = smoothing_shift
        return np.zeros(1, dtype=float)

    def aldi_observation_inverse_covariance(
        self,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        _ = smoothing_scale
        _ = smoothing_shift
        return np.eye(1, dtype=float)

    def penalized_target_logpdf(
        self,
        points: np.ndarray,
        *,
        penalty_lambda: float,
    ) -> np.ndarray:
        if penalty_lambda <= 0.0:
            raise ValueError("penalty_lambda must be positive.")
        points = np.atleast_2d(points)
        projections = self.project_to_domain(points)
        dist_sq = np.sum((points - projections) ** 2, axis=1)
        return self.base_logpdf(points) - 0.5 * dist_sq / penalty_lambda

    def aldi_target_logpdf(
        self,
        points: np.ndarray,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        if smoothing_scale <= 0.0:
            raise ValueError("smoothing_scale must be positive.")
        points = np.atleast_2d(points)
        margin = self.rare_event_margin(points)
        soft_penalty = np.logaddexp(0.0, -(margin + smoothing_shift) / smoothing_scale)
        return self.base_logpdf(points) - soft_penalty

    def reference_density_grid(
        self, bins: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_edges = np.linspace(self.x_limits[0], self.x_limits[1], bins + 1)
        y_edges = np.linspace(self.y_limits[0], self.y_limits[1], bins + 1)
        x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
        y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
        X, Y = np.meshgrid(x_centers, y_centers, indexing="xy")
        points = np.column_stack((X.ravel(), Y.ravel()))
        log_weights = self.target_logpdf(points)
        log_weights = np.where(np.isfinite(log_weights), log_weights, -1.0e12)
        log_weights -= np.max(log_weights)
        probs = np.exp(log_weights).reshape(X.shape) + 1.0e-300
        probs /= probs.sum()
        return X, Y, probs

    def domain_curve(self) -> np.ndarray:
        v = np.linspace(-4.5, 4.5, 500)
        u = boundary_u(v)
        return from_uv(u, v)


class HardParabolaProblem(ParabolaProblem):
    name = "hard_parabola"

    def __init__(self, *, support_clip_tol: float = 1.0e-12) -> None:
        super().__init__(
            mean=(-2.0, -2.0),
            variance=0.8,
            x_limits=(-5.5, 4.5),
            y_limits=(-5.5, 4.5),
            support_clip_tol=support_clip_tol,
        )


class HardParabolaRareProblem(ParabolaProblem):
    name = "hard_parabola_rare"

    def __init__(self, *, support_clip_tol: float = 1.0e-12) -> None:
        super().__init__(
            mean=(-2.5, -2.5),
            variance=0.8,
            x_limits=(-6.0, 4.0),
            y_limits=(-6.0, 4.0),
            support_clip_tol=support_clip_tol,
        )
