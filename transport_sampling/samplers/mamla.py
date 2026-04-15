from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from transport_sampling.problems.base import Problem

from .base import Sampler


VectorFn = Callable[[np.ndarray], np.ndarray]
ScalarFn = Callable[[np.ndarray], float]
MaskFn = Callable[[np.ndarray, float], bool]
MatrixFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class InverseMirrorResult:
    point: np.ndarray
    success: bool
    iterations: int
    backtracks: int


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def _safe_cholesky(
    matrix: np.ndarray,
    *,
    base_jitter: float = 1.0e-12,
    max_attempts: int = 8,
) -> tuple[np.ndarray, float]:
    sym = _symmetrize(matrix)
    identity = np.eye(sym.shape[0])
    jitter = 0.0
    for attempt in range(max_attempts):
        try:
            return np.linalg.cholesky(sym + jitter * identity), jitter
        except np.linalg.LinAlgError:
            jitter = base_jitter if attempt == 0 else 10.0 * jitter
    raise np.linalg.LinAlgError("Unable to stabilize Hessian for Cholesky factorization.")


def inverse_mirror_map_newton(
    y: np.ndarray,
    *,
    x_init: np.ndarray,
    barrier_value: ScalarFn,
    grad_phi: VectorFn,
    hess_phi: MatrixFn,
    inside_strict: MaskFn,
    interior_eps: float,
    newton_tol: float,
    max_iterations: int,
    max_backtracks: int,
) -> InverseMirrorResult:
    x = np.asarray(x_init, dtype=float).copy()
    total_backtracks = 0

    for iteration in range(1, max_iterations + 1):
        gradient = grad_phi(x) - y
        gradient_norm = float(np.linalg.norm(gradient))
        hessian = _symmetrize(hess_phi(x))
        try:
            step_direction = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return InverseMirrorResult(
                point=x,
                success=False,
                iterations=iteration,
                backtracks=total_backtracks,
            )
        step_norm = float(np.linalg.norm(step_direction))
        if gradient_norm <= newton_tol and step_norm <= newton_tol * (1.0 + np.linalg.norm(x)):
            return InverseMirrorResult(
                point=x,
                success=True,
                iterations=iteration,
                backtracks=total_backtracks,
            )

        current_objective = barrier_value(x) - float(y @ x)
        directional_derivative = float(gradient @ step_direction)
        step_scale = 1.0
        accepted = False
        for _ in range(max_backtracks):
            candidate = x - step_scale * step_direction
            if inside_strict(candidate, interior_eps):
                candidate_objective = barrier_value(candidate) - float(y @ candidate)
                if candidate_objective <= current_objective - 1.0e-4 * step_scale * directional_derivative:
                    x = candidate
                    accepted = True
                    break
            step_scale *= 0.5
            total_backtracks += 1
        if not accepted:
            return InverseMirrorResult(
                point=x,
                success=False,
                iterations=iteration,
                backtracks=total_backtracks,
            )

    return InverseMirrorResult(
        point=x,
        success=False,
        iterations=max_iterations,
        backtracks=total_backtracks,
    )


def mamla_log_proposal_density(
    x: np.ndarray,
    z: np.ndarray,
    *,
    grad_U: VectorFn,
    grad_phi: VectorFn,
    hess_phi: MatrixFn,
    step_size: float,
) -> float:
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    dimension = len(x)

    gx = grad_phi(x)
    gz = grad_phi(z)
    Hx = _symmetrize(hess_phi(x))
    Hz = _symmetrize(hess_phi(z))
    sign_x, logdet_x = np.linalg.slogdet(Hx)
    sign_z, logdet_z = np.linalg.slogdet(Hz)
    if sign_x <= 0.0 or sign_z <= 0.0:
        return -np.inf

    residual = gz - gx + step_size * grad_U(x)
    try:
        solved = np.linalg.solve(Hx, residual)
    except np.linalg.LinAlgError:
        return -np.inf
    quadratic = float(residual @ solved)

    return (
        logdet_z
        - 0.5 * logdet_x
        - 0.5 * dimension * math.log(4.0 * math.pi * step_size)
        - 0.25 * quadratic / step_size
    )


def mamla_log_acceptance_ratio(
    x: np.ndarray,
    z: np.ndarray,
    *,
    log_prior: ScalarFn,
    grad_U: VectorFn,
    grad_phi: VectorFn,
    hess_phi: MatrixFn,
    step_size: float,
) -> float:
    return (
        log_prior(z)
        + mamla_log_proposal_density(
            z,
            x,
            grad_U=grad_U,
            grad_phi=grad_phi,
            hess_phi=hess_phi,
            step_size=step_size,
        )
        - log_prior(x)
        - mamla_log_proposal_density(
            x,
            z,
            grad_U=grad_U,
            grad_phi=grad_phi,
            hess_phi=hess_phi,
            step_size=step_size,
        )
    )


def mamla_step(
    x: np.ndarray,
    *,
    log_prior: ScalarFn,
    grad_U: VectorFn,
    inside_strict: MaskFn,
    grad_phi: VectorFn,
    hess_phi: MatrixFn,
    inverse_mirror_map: Callable[[np.ndarray, np.ndarray], InverseMirrorResult],
    step_size: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, float]]:
    x = np.asarray(x, dtype=float)
    if not inside_strict(x, 0.0):
        raise ValueError("MAMLA requires the current state to lie strictly inside the bounded domain.")

    Hx = _symmetrize(hess_phi(x))
    try:
        chol_Hx, jitter = _safe_cholesky(Hx)
    except np.linalg.LinAlgError:
        return x.copy(), {
            "accepted": 0.0,
            "accept_prob": 0.0,
            "rejected": 1.0,
            "inverse_failed": 0.0,
            "chol_failed": 1.0,
            "newton_iterations": 0.0,
            "newton_backtracks": 0.0,
            "chol_jitter": float("inf"),
        }

    gx = grad_phi(x)
    proposal_mirror = (
        gx
        - step_size * grad_U(x)
        + math.sqrt(2.0 * step_size) * (chol_Hx @ rng.normal(size=len(x)))
    )
    inverse_result = inverse_mirror_map(proposal_mirror, x)
    if not inverse_result.success:
        return x.copy(), {
            "accepted": 0.0,
            "accept_prob": 0.0,
            "rejected": 1.0,
            "inverse_failed": 1.0,
            "chol_failed": 0.0,
            "newton_iterations": float(inverse_result.iterations),
            "newton_backtracks": float(inverse_result.backtracks),
            "chol_jitter": float(jitter),
        }

    z = inverse_result.point
    if not inside_strict(z, 0.0):
        return x.copy(), {
            "accepted": 0.0,
            "accept_prob": 0.0,
            "rejected": 1.0,
            "inverse_failed": 1.0,
            "chol_failed": 0.0,
            "newton_iterations": float(inverse_result.iterations),
            "newton_backtracks": float(inverse_result.backtracks),
            "chol_jitter": float(jitter),
        }

    log_alpha = mamla_log_acceptance_ratio(
        x,
        z,
        log_prior=log_prior,
        grad_U=grad_U,
        grad_phi=grad_phi,
        hess_phi=hess_phi,
        step_size=step_size,
    )
    if not np.isfinite(log_alpha):
        accept_prob = 0.0
        accepted = False
    else:
        accept_prob = float(min(1.0, math.exp(min(0.0, log_alpha))))
        accepted = rng.random() < accept_prob

    next_state = z if accepted else x.copy()
    return next_state, {
        "accepted": float(accepted),
        "accept_prob": accept_prob,
        "rejected": float(not accepted),
        "inverse_failed": 0.0,
        "chol_failed": 0.0,
        "newton_iterations": float(inverse_result.iterations),
        "newton_backtracks": float(inverse_result.backtracks),
        "chol_jitter": float(jitter),
    }


def mamla_run(
    x0: np.ndarray,
    *,
    log_prior: ScalarFn,
    grad_U: VectorFn,
    inside_strict: MaskFn,
    grad_phi: VectorFn,
    hess_phi: MatrixFn,
    inverse_mirror_map: Callable[[np.ndarray, np.ndarray], InverseMirrorResult],
    step_size: float,
    n_steps: int,
    burn_in: int = 0,
    thinning: int = 1,
    rng_seed: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    if thinning < 1:
        raise ValueError("thinning must be at least 1.")
    if burn_in < 0:
        raise ValueError("burn_in must be nonnegative.")
    x = np.asarray(x0, dtype=float).copy()
    rng = np.random.default_rng(rng_seed)
    retained: list[np.ndarray] = []
    accepted = 0.0
    rejected = 0.0
    inverse_failed = 0.0
    chol_failed = 0.0

    for step in range(n_steps):
        x, info = mamla_step(
            x,
            log_prior=log_prior,
            grad_U=grad_U,
            inside_strict=inside_strict,
            grad_phi=grad_phi,
            hess_phi=hess_phi,
            inverse_mirror_map=inverse_mirror_map,
            step_size=step_size,
            rng=rng,
        )
        accepted += info["accepted"]
        rejected += info["rejected"]
        inverse_failed += info["inverse_failed"]
        chol_failed += info["chol_failed"]
        if step + 1 <= burn_in:
            continue
        if (step + 1 - burn_in) % thinning == 0:
            retained.append(x.copy())

    samples = np.stack(retained, axis=0) if retained else np.empty((0, len(x)), dtype=float)
    return samples, {
        "acceptance_rate": accepted / max(1, n_steps),
        "rejection_rate": rejected / max(1, n_steps),
        "inverse_failures": inverse_failed,
        "chol_failures": chol_failed,
    }


class MAMLASampler(Sampler):
    name = "mamla"

    def __init__(
        self,
        *,
        interior_eps: float = 1.0e-10,
        newton_tol: float = 1.0e-10,
        max_newton_iterations: int = 40,
        max_backtracks: int = 40,
        initial_jitter: float = 0.0,
    ) -> None:
        self.interior_eps = interior_eps
        self.newton_tol = newton_tol
        self.max_newton_iterations = max_newton_iterations
        self.max_backtracks = max_backtracks
        self.initial_jitter = initial_jitter

    def get_metadata(self) -> dict[str, object]:
        return {
            "interior_eps": self.interior_eps,
            "newton_tol": self.newton_tol,
            "max_newton_iterations": self.max_newton_iterations,
            "max_backtracks": self.max_backtracks,
            "initial_jitter": self.initial_jitter,
        }

    def _check_problem(self, problem: Problem) -> None:
        if not problem.supports_mamla():
            raise ValueError(
                "MAMLA is only implemented for bounded convex domains that provide "
                "explicit mirror-geometry hooks. This problem does not support MAMLA."
            )

    def _inside_strict(self, problem: Problem, point: np.ndarray, eps: float | None = None) -> bool:
        margin = self.interior_eps if eps is None else eps
        return bool(problem.mamla_strict_interior_mask(point[None, :], eps=margin)[0])

    def _inverse_mirror_map(
        self,
        problem: Problem,
        y: np.ndarray,
        x_init: np.ndarray,
    ) -> InverseMirrorResult:
        return inverse_mirror_map_newton(
            y,
            x_init=x_init,
            barrier_value=lambda x: float(problem.mamla_barrier(x[None, :])[0]),
            grad_phi=lambda x: problem.mamla_barrier_gradient(x[None, :])[0],
            hess_phi=lambda x: problem.mamla_barrier_hessian(x[None, :])[0],
            inside_strict=lambda x, eps: self._inside_strict(problem, x, eps),
            interior_eps=self.interior_eps,
            newton_tol=self.newton_tol,
            max_iterations=self.max_newton_iterations,
            max_backtracks=self.max_backtracks,
        )

    def initialize(
        self,
        problem: Problem,
        num_particles: int,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        self._check_problem(problem)
        interior = problem.mamla_interior_point()
        if not self._inside_strict(problem, interior):
            raise ValueError("Provided MAMLA interior point is not strictly inside the domain.")
        particles = np.repeat(interior[None, :], num_particles, axis=0)
        if self.initial_jitter <= 0.0:
            return particles

        jittered = particles.copy()
        for idx in range(num_particles):
            for _ in range(50):
                candidate = interior + self.initial_jitter * rng.normal(size=problem.dimension)
                if self._inside_strict(problem, candidate):
                    jittered[idx] = candidate
                    break
            else:
                jittered[idx] = interior
        return jittered

    def observe(self, particles: np.ndarray, *, problem: Problem) -> dict[str, float]:
        self._check_problem(problem)
        barrier_values = problem.mamla_barrier(particles)
        return {
            "mamla_acceptance_rate": 0.0,
            "mamla_mean_accept_prob": 0.0,
            "mamla_rejection_rate": 0.0,
            "mamla_inverse_failures": 0.0,
            "mamla_mean_barrier": float(np.mean(barrier_values)),
        }

    def step(
        self,
        particles: np.ndarray,
        *,
        problem: Problem,
        step_size: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, float]]:
        self._check_problem(problem)
        updated = particles.copy()
        accepted = 0.0
        rejected = 0.0
        inverse_failed = 0.0
        chol_failed = 0.0
        accept_probs: list[float] = []
        newton_iterations = 0.0
        newton_backtracks = 0.0
        jitters: list[float] = []

        for index, particle in enumerate(particles):
            next_state, info = mamla_step(
                particle,
                log_prior=lambda x: float(problem.base_logpdf(x[None, :])[0]),
                grad_U=lambda x: problem.base_potential_gradient(x[None, :])[0],
                inside_strict=lambda x, eps: self._inside_strict(problem, x, eps),
                grad_phi=lambda x: problem.mamla_barrier_gradient(x[None, :])[0],
                hess_phi=lambda x: problem.mamla_barrier_hessian(x[None, :])[0],
                inverse_mirror_map=lambda y, x_init: self._inverse_mirror_map(problem, y, x_init),
                step_size=step_size,
                rng=rng,
            )
            updated[index] = next_state
            accepted += info["accepted"]
            rejected += info["rejected"]
            inverse_failed += info["inverse_failed"]
            chol_failed += info["chol_failed"]
            accept_probs.append(info["accept_prob"])
            newton_iterations += info["newton_iterations"]
            newton_backtracks += info["newton_backtracks"]
            jitters.append(info["chol_jitter"])

        diagnostics = {
            "mamla_acceptance_rate": accepted / len(particles),
            "mamla_mean_accept_prob": float(np.mean(accept_probs)),
            "mamla_rejection_rate": rejected / len(particles),
            "mamla_inverse_failures": inverse_failed,
            "mamla_cholesky_failures": chol_failed,
            "mamla_mean_newton_iterations": newton_iterations / len(particles),
            "mamla_mean_newton_backtracks": newton_backtracks / len(particles),
            "mamla_max_cholesky_jitter": float(np.max(jitters)),
            "cost_particle_updates": float(len(particles)),
            "cost_gradient_evals": float(len(particles)),
            "cost_barrier_gradient_evals": float(len(particles)),
            "cost_barrier_hessian_evals": float(len(particles)),
            "cost_inverse_map_solves": float(len(particles)),
            "cost_newton_iterations": float(newton_iterations),
            "cost_proposal_density_evals": float(2 * len(particles)),
        }
        return updated, diagnostics
