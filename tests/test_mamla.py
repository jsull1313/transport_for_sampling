from __future__ import annotations

import unittest

import numpy as np

from transport_sampling.problems import HyperbolicSaddleProblem, ParabolaProblem
from transport_sampling.samplers.mamla import (
    MAMLASampler,
    inverse_mirror_map_newton,
    mamla_log_acceptance_ratio,
)


class MAMLATests(unittest.TestCase):
    def setUp(self) -> None:
        self.problem = HyperbolicSaddleProblem()
        self.sampler = MAMLASampler()

    def test_inverse_mirror_roundtrip(self) -> None:
        x = np.array([0.1, 0.05], dtype=float)
        y = self.problem.mamla_barrier_gradient(x[None, :])[0]
        x_init = np.array([0.08, 0.04], dtype=float)
        result = inverse_mirror_map_newton(
            y,
            x_init=x_init,
            barrier_value=lambda point: float(self.problem.mamla_barrier(point[None, :])[0]),
            grad_phi=lambda point: self.problem.mamla_barrier_gradient(point[None, :])[0],
            hess_phi=lambda point: self.problem.mamla_barrier_hessian(point[None, :])[0],
            inside_strict=lambda point, eps: bool(
                self.problem.mamla_strict_interior_mask(point[None, :], eps=eps)[0]
            ),
            interior_eps=1.0e-10,
            newton_tol=1.0e-10,
            max_iterations=50,
            max_backtracks=40,
        )
        self.assertTrue(result.success)
        self.assertLess(np.linalg.norm(result.point - x), 1.0e-8)

    def test_acceptance_ratio_is_antisymmetric(self) -> None:
        x = np.array([0.05, 0.03], dtype=float)
        z = np.array([-0.06, 0.04], dtype=float)
        self.assertTrue(self.problem.mamla_strict_interior_mask(x[None, :], eps=1.0e-10)[0])
        self.assertTrue(self.problem.mamla_strict_interior_mask(z[None, :], eps=1.0e-10)[0])

        forward = mamla_log_acceptance_ratio(
            x,
            z,
            log_prior=lambda point: float(self.problem.base_logpdf(point[None, :])[0]),
            grad_U=lambda point: self.problem.base_potential_gradient(point[None, :])[0],
            grad_phi=lambda point: self.problem.mamla_barrier_gradient(point[None, :])[0],
            hess_phi=lambda point: self.problem.mamla_barrier_hessian(point[None, :])[0],
            step_size=1.0e-3,
        )
        reverse = mamla_log_acceptance_ratio(
            z,
            x,
            log_prior=lambda point: float(self.problem.base_logpdf(point[None, :])[0]),
            grad_U=lambda point: self.problem.base_potential_gradient(point[None, :])[0],
            grad_phi=lambda point: self.problem.mamla_barrier_gradient(point[None, :])[0],
            hess_phi=lambda point: self.problem.mamla_barrier_hessian(point[None, :])[0],
            step_size=1.0e-3,
        )
        self.assertAlmostEqual(forward + reverse, 0.0, places=8)

    def test_parabola_problem_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.sampler.initialize(ParabolaProblem(), 4, rng=np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
