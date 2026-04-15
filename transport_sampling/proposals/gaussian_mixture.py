from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from transport_sampling.problems.base import Problem

from .base import ProposalFitRecord, ProposalFitter, ProposalModel


def _log_gaussian_density(
    points: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
) -> np.ndarray:
    num_components, dimension = means.shape
    log_densities = np.empty((len(points), num_components))
    for index in range(num_components):
        centered = points - means[index]
        precision = np.linalg.inv(covariances[index])
        logdet = float(np.linalg.slogdet(covariances[index])[1])
        quadratic = np.sum((centered @ precision) * centered, axis=1)
        log_densities[:, index] = -0.5 * (
            dimension * math.log(2.0 * math.pi) + logdet + quadratic
        )
    return log_densities


@dataclass
class GaussianMixtureProposalModel(ProposalModel):
    problem: Problem
    coordinate_system: str
    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    regularization: float

    name: str = "gaussian_mixture"

    def sample(self, num_samples: int, rng: np.random.Generator) -> np.ndarray:
        component_ids = rng.choice(len(self.weights), size=num_samples, p=self.weights)
        coords = np.empty((num_samples, self.means.shape[1]))
        for component in range(len(self.weights)):
            mask = component_ids == component
            if np.any(mask):
                coords[mask] = rng.multivariate_normal(
                    self.means[component],
                    self.covariances[component],
                    size=int(np.sum(mask)),
                )
        return self.problem.from_coordinates(coords, self.coordinate_system)

    def logpdf(self, points: np.ndarray) -> np.ndarray:
        coords = self.problem.to_coordinates(points, self.coordinate_system)
        component_logs = _log_gaussian_density(coords, self.means, self.covariances)
        log_mix = logsumexp(np.log(self.weights)[None, :] + component_logs, axis=1)
        return log_mix + self.problem.coordinate_logabsdet_jacobian(points, self.coordinate_system)

    def to_record(self) -> ProposalFitRecord:
        return ProposalFitRecord(
            arrays={
                "weights": self.weights,
                "means": self.means,
                "covariances": self.covariances,
            },
            scalars={
                "regularization": self.regularization,
                "num_components": int(len(self.weights)),
            },
            strings={
                "proposal_name": self.name,
                "coordinate_system": self.coordinate_system,
            },
        )


class GaussianMixtureProposalFitter(ProposalFitter):
    name = "gaussian_mixture"

    def __init__(
        self,
        *,
        coordinate_system: str = "state",
        num_components: int = 3,
        regularization: float = 1.0e-5,
        max_iterations: int = 50,
        tolerance: float = 1.0e-5,
        init_seed: int = 1234,
    ) -> None:
        if num_components < 1:
            raise ValueError("num_components must be positive.")
        self.coordinate_system = coordinate_system
        self.num_components = num_components
        self.regularization = regularization
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.init_seed = init_seed

    def get_metadata(self) -> dict[str, object]:
        return {
            "coordinate_system": self.coordinate_system,
            "num_components": self.num_components,
            "regularization": self.regularization,
            "max_iterations": self.max_iterations,
            "tolerance": self.tolerance,
            "init_seed": self.init_seed,
        }

    def fit(self, particles: np.ndarray, *, problem: Problem) -> ProposalModel:
        coords = problem.to_coordinates(particles, self.coordinate_system)
        num_points, dimension = coords.shape
        num_components = min(self.num_components, num_points)
        rng = np.random.default_rng(self.init_seed)

        global_covariance = np.cov(coords, rowvar=False)
        global_covariance = np.atleast_2d(global_covariance)
        global_covariance = global_covariance + self.regularization * np.eye(dimension)

        if num_components == 1:
            weights = np.array([1.0])
            means = np.mean(coords, axis=0, keepdims=True)
            covariances = global_covariance[None, :, :]
            return GaussianMixtureProposalModel(
                problem=problem,
                coordinate_system=self.coordinate_system,
                weights=weights,
                means=means,
                covariances=covariances,
                regularization=self.regularization,
            )

        chosen = rng.choice(num_points, size=num_components, replace=False)
        means = coords[chosen].copy()
        covariances = np.repeat(global_covariance[None, :, :], num_components, axis=0)
        weights = np.full(num_components, 1.0 / num_components)

        previous_log_likelihood = -np.inf
        identity = np.eye(dimension)

        for _ in range(self.max_iterations):
            component_logs = _log_gaussian_density(coords, means, covariances)
            weighted_logs = np.log(np.maximum(weights, 1.0e-16))[None, :] + component_logs
            normalizers = logsumexp(weighted_logs, axis=1, keepdims=True)
            responsibilities = np.exp(weighted_logs - normalizers)

            log_likelihood = float(np.sum(normalizers))
            if log_likelihood - previous_log_likelihood < self.tolerance:
                break
            previous_log_likelihood = log_likelihood

            effective_counts = responsibilities.sum(axis=0) + 1.0e-12
            weights = effective_counts / np.sum(effective_counts)
            means = (responsibilities.T @ coords) / effective_counts[:, None]

            for component in range(num_components):
                centered = coords - means[component]
                weighted_centered = responsibilities[:, component][:, None] * centered
                covariance = (weighted_centered.T @ centered) / effective_counts[component]
                covariances[component] = covariance + self.regularization * identity

        return GaussianMixtureProposalModel(
            problem=problem,
            coordinate_system=self.coordinate_system,
            weights=weights,
            means=means,
            covariances=covariances,
            regularization=self.regularization,
        )


def fit_gmm_proposal(
    samples: np.ndarray,
    *,
    problem: Problem,
    n_components: int,
    coordinate_system: str = "state",
    regularization: float = 1.0e-5,
    max_iterations: int = 50,
    tolerance: float = 1.0e-5,
    init_seed: int = 1234,
) -> GaussianMixtureProposalModel:
    fitter = GaussianMixtureProposalFitter(
        coordinate_system=coordinate_system,
        num_components=n_components,
        regularization=regularization,
        max_iterations=max_iterations,
        tolerance=tolerance,
        init_seed=init_seed,
    )
    model = fitter.fit(samples, problem=problem)
    if not isinstance(model, GaussianMixtureProposalModel):
        raise TypeError("Expected a GaussianMixtureProposalModel.")
    return model


def sample_proposal(
    model: GaussianMixtureProposalModel,
    n_samples: int,
    *,
    rng_seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    return model.sample(n_samples, rng)


def eval_proposal_density(
    model: GaussianMixtureProposalModel,
    x: np.ndarray,
) -> np.ndarray:
    points = np.atleast_2d(np.asarray(x, dtype=float))
    density = np.exp(model.logpdf(points))
    if np.asarray(x).ndim == 1:
        return density[0]
    return density
