from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from .base import Problem


class HyperbolicSaddleProblem(Problem):
    name = "hyperbolic_saddle"
    default_coordinate_system = "state"

    def __init__(
        self,
        *,
        mean: tuple[float, float] = (-2.0, -2.0),
        variance: float = 0.5,
        threshold: float = 0.5,
        time_horizon: float = 1.0,
        x_limits: tuple[float, float] = (-3.5, 1.5),
        y_limits: tuple[float, float] = (-3.0, 1.0),
    ) -> None:
        if variance <= 0.0:
            raise ValueError("variance must be positive.")
        if threshold <= 0.0:
            raise ValueError("threshold must be positive.")
        self.mean = np.asarray(mean, dtype=float)
        self.variance = float(variance)
        self.std = math.sqrt(self.variance)
        self.threshold = float(threshold)
        self.time_horizon = float(time_horizon)
        self.x_limits = x_limits
        self.y_limits = y_limits

        self.ax = 0.5 * (1.0 - math.exp(-2.0 * self.time_horizon))
        self.ay = 0.5 * (math.exp(2.0 * self.time_horizon) - 1.0)
        self.rx = math.sqrt(self.threshold / self.ax)
        self.ry = math.sqrt(self.threshold / self.ay)
        self.ellipse_center = np.zeros(2, dtype=float)
        self.ellipse_A = np.diag([self.ax / self.threshold, self.ay / self.threshold])
        self._reference_pf = self._compute_reference_pf()

    def sample_prior(self, num_samples: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(loc=self.mean, scale=self.std, size=(num_samples, 2))

    def log_prior(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        centered = points - self.mean
        dimension = points.shape[1]
        quadratic = np.sum(centered**2, axis=1) / self.variance
        log_normalizer = dimension * 0.5 * math.log(2.0 * math.pi * self.variance)
        return -0.5 * quadratic - log_normalizer

    def A(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        return self.ax * points[:, 0] ** 2 + self.ay * points[:, 1] ** 2

    def G(self, points: np.ndarray) -> np.ndarray:
        return self.A(points) - self.threshold

    def ellipse_r(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        centered = points - self.ellipse_center
        return np.sum((centered @ self.ellipse_A) * centered, axis=1)

    def grad_r(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        centered = points - self.ellipse_center
        return 2.0 * (centered @ self.ellipse_A.T)

    def hess_r(self) -> np.ndarray:
        return 2.0 * self.ellipse_A

    def grad_G(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        return np.column_stack((2.0 * self.ax * points[:, 0], 2.0 * self.ay * points[:, 1]))

    def in_failure(self, points: np.ndarray) -> np.ndarray:
        return self.G(points) <= 1.0e-9

    def soft_G(self, points: np.ndarray) -> np.ndarray:
        return np.maximum(self.G(points), 0.0)

    def soft_target_logpdf(
        self,
        points: np.ndarray,
        *,
        penalty_scale: float,
    ) -> np.ndarray:
        if penalty_scale <= 0.0:
            raise ValueError("penalty_scale must be positive.")
        soft_values = self.soft_G(points)
        return self.log_prior(points) - 0.5 * (soft_values**2) / penalty_scale

    def penalized_target_logpdf(
        self,
        points: np.ndarray,
        *,
        penalty_lambda: float,
    ) -> np.ndarray:
        return self.soft_target_logpdf(points, penalty_scale=penalty_lambda)

    def _x_interval_halfwidth(self, y: np.ndarray) -> np.ndarray:
        residual = np.maximum(self.threshold - self.ay * y**2, 0.0)
        return np.sqrt(residual / self.ax)

    def _compute_reference_pf(self) -> float:
        y_grid = np.linspace(-self.ry, self.ry, 40001)
        halfwidth = self._x_interval_halfwidth(y_grid)
        conditional_mass = norm.cdf(
            (halfwidth - self.mean[0]) / self.std
        ) - norm.cdf((-halfwidth - self.mean[0]) / self.std)
        integrand = norm.pdf(y_grid, loc=self.mean[1], scale=self.std) * conditional_mass
        return float(np.trapezoid(integrand, y_grid))

    def initialize_particles(self, num_particles: int) -> np.ndarray:
        projected = self.project_to_domain(self.mean[None, :])[0]
        return np.repeat(projected[None, :], num_particles, axis=0)

    def sample_base(self, num_samples: int, rng: np.random.Generator) -> np.ndarray:
        return self.sample_prior(num_samples, rng)

    def project_to_domain(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        projected = points.copy()
        gvals = self.G(points)
        outside_idx = np.flatnonzero(gvals > 0.0)
        if outside_idx.size == 0:
            return projected

        for idx in outside_idx:
            z = points[idx]
            z0, z1 = float(z[0]), float(z[1])

            def residual(lam: float) -> float:
                x = z0 / (1.0 + 2.0 * lam * self.ax)
                y = z1 / (1.0 + 2.0 * lam * self.ay)
                return self.ax * x * x + self.ay * y * y - self.threshold

            lo = 0.0
            hi = 1.0
            while residual(hi) > 0.0:
                hi *= 2.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if residual(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            lam = hi
            projected[idx, 0] = z0 / (1.0 + 2.0 * lam * self.ax)
            projected[idx, 1] = z1 / (1.0 + 2.0 * lam * self.ay)

        return projected

    def sample_target(self, num_samples: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        y_grid = np.linspace(-self.ry, self.ry, 40001)
        halfwidth = self._x_interval_halfwidth(y_grid)
        conditional_mass = norm.cdf(
            (halfwidth - self.mean[0]) / self.std
        ) - norm.cdf((-halfwidth - self.mean[0]) / self.std)
        weights = norm.pdf(y_grid, loc=self.mean[1], scale=self.std) * conditional_mass
        cdf = np.concatenate([[0.0], np.cumsum((weights[:-1] + weights[1:]) * 0.5 * (y_grid[1] - y_grid[0]))])
        cdf /= cdf[-1]

        y = np.interp(rng.random(num_samples), cdf, y_grid)
        halfwidth_y = self._x_interval_halfwidth(y)
        lower = norm.cdf((-halfwidth_y - self.mean[0]) / self.std)
        upper = norm.cdf((halfwidth_y - self.mean[0]) / self.std)
        u = lower + rng.random(num_samples) * (upper - lower)
        x = self.mean[0] + self.std * norm.ppf(u)
        return np.column_stack((x, y))

    def target_logpdf(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        inside = self.in_failure(points)
        logp = self.log_prior(points) - math.log(self._reference_pf)
        return np.where(inside, logp, -np.inf)

    def base_logpdf(self, points: np.ndarray) -> np.ndarray:
        return self.log_prior(points)

    def base_potential_gradient(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        return (points - self.mean) / self.variance

    def event_indicator(self, points: np.ndarray) -> np.ndarray:
        return self.in_failure(points)

    def level_set(self, points: np.ndarray) -> np.ndarray:
        return self.G(points)

    def level_set_gradient(self, points: np.ndarray) -> np.ndarray:
        return self.grad_G(points)

    def reference_event_probability(self) -> float:
        return self._reference_pf

    def supports_mamla(self) -> bool:
        return True

    def mamla_strict_interior_mask(
        self,
        points: np.ndarray,
        *,
        eps: float,
    ) -> np.ndarray:
        return self.ellipse_r(points) < 1.0 - eps

    def mamla_barrier(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        r = self.ellipse_r(points)
        values = np.full(len(points), np.inf, dtype=float)
        inside = r < 1.0
        values[inside] = -np.log1p(-r[inside])
        return values

    def mamla_barrier_gradient(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        r = self.ellipse_r(points)
        denom = 1.0 - r
        return self.grad_r(points) / denom[:, None]

    def mamla_barrier_hessian(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        r = self.ellipse_r(points)
        grad_r = self.grad_r(points)
        denom = 1.0 - r
        base = self.hess_r()[None, :, :] / denom[:, None, None]
        outer = grad_r[:, :, None] * grad_r[:, None, :]
        return base + outer / (denom[:, None, None] ** 2)

    def mamla_interior_point(self) -> np.ndarray:
        return self.ellipse_center.copy()

    def to_coordinates(self, points: np.ndarray, system: str) -> np.ndarray:
        if system == "state":
            return np.asarray(points, dtype=float).copy()
        raise ValueError(f"Unknown coordinate system: {system}")

    def from_coordinates(self, coords: np.ndarray, system: str) -> np.ndarray:
        if system == "state":
            return np.asarray(coords, dtype=float).copy()
        raise ValueError(f"Unknown coordinate system: {system}")

    def aldi_potential_gradient(
        self,
        points: np.ndarray,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        _ = smoothing_shift
        if smoothing_scale <= 0.0:
            raise ValueError("smoothing_scale must be positive.")
        soft_values = self.soft_G(points)
        outside = soft_values > 0.0
        gradient = self.base_potential_gradient(points)
        if np.any(outside):
            gradient[outside] = gradient[outside] + (
                soft_values[outside, None] / smoothing_scale
            ) * self.grad_G(points[outside])
        return gradient

    def aldi_forward_map(
        self,
        points: np.ndarray,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        _ = smoothing_shift
        if smoothing_scale <= 0.0:
            raise ValueError("smoothing_scale must be positive.")
        return (self.soft_G(points) / math.sqrt(smoothing_scale))[:, None]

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

    def aldi_target_logpdf(
        self,
        points: np.ndarray,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        _ = smoothing_shift
        return self.soft_target_logpdf(points, penalty_scale=smoothing_scale)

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
        theta = np.linspace(0.0, 2.0 * math.pi, 600)
        x = self.rx * np.cos(theta)
        y = self.ry * np.sin(theta)
        return np.column_stack((x, y))


class HardSaddleProblem(HyperbolicSaddleProblem):
    name = "hard_saddle"
