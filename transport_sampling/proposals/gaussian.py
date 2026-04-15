from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from transport_sampling.problems.base import Problem

from .base import ProposalFitRecord, ProposalFitter, ProposalModel


@dataclass
class GaussianProposalModel(ProposalModel):
    problem: Problem
    coordinate_system: str
    mean: np.ndarray
    covariance: np.ndarray
    regularization: float

    name: str = "gaussian"

    def __post_init__(self) -> None:
        self.dimension = len(self.mean)
        self.cholesky = np.linalg.cholesky(self.covariance)
        self.precision = np.linalg.inv(self.covariance)
        self.logdet = float(np.linalg.slogdet(self.covariance)[1])

    def sample(self, num_samples: int, rng: np.random.Generator) -> np.ndarray:
        coords = rng.multivariate_normal(self.mean, self.covariance, size=num_samples)
        return self.problem.from_coordinates(coords, self.coordinate_system)

    def logpdf(self, points: np.ndarray) -> np.ndarray:
        coords = self.problem.to_coordinates(points, self.coordinate_system)
        centered = coords - self.mean
        quadratic = np.sum((centered @ self.precision) * centered, axis=1)
        log_norm = -0.5 * (
            self.dimension * math.log(2.0 * math.pi) + self.logdet
        )
        return (
            log_norm
            - 0.5 * quadratic
            + self.problem.coordinate_logabsdet_jacobian(points, self.coordinate_system)
        )

    def to_record(self) -> ProposalFitRecord:
        return ProposalFitRecord(
            arrays={"mean": self.mean, "covariance": self.covariance},
            scalars={"regularization": self.regularization},
            strings={
                "proposal_name": self.name,
                "coordinate_system": self.coordinate_system,
            },
        )


class GaussianProposalFitter(ProposalFitter):
    name = "gaussian"

    def __init__(
        self,
        *,
        coordinate_system: str = "state",
        regularization: float = 1.0e-6,
    ) -> None:
        self.coordinate_system = coordinate_system
        self.regularization = regularization

    def get_metadata(self) -> dict[str, object]:
        return {
            "coordinate_system": self.coordinate_system,
            "regularization": self.regularization,
        }

    def fit(self, particles: np.ndarray, *, problem: Problem) -> ProposalModel:
        coords = problem.to_coordinates(particles, self.coordinate_system)
        mean = np.mean(coords, axis=0)
        covariance = np.cov(coords, rowvar=False)
        covariance = np.atleast_2d(covariance)
        covariance = covariance + self.regularization * np.eye(covariance.shape[0])
        return GaussianProposalModel(
            problem=problem,
            coordinate_system=self.coordinate_system,
            mean=mean,
            covariance=covariance,
            regularization=self.regularization,
        )


def fit_gaussian_proposal(
    samples: np.ndarray,
    *,
    problem: Problem,
    coordinate_system: str = "state",
    regularization: float = 1.0e-6,
) -> GaussianProposalModel:
    fitter = GaussianProposalFitter(
        coordinate_system=coordinate_system,
        regularization=regularization,
    )
    model = fitter.fit(samples, problem=problem)
    if not isinstance(model, GaussianProposalModel):
        raise TypeError("Expected a GaussianProposalModel.")
    return model


def sample_gaussian_proposal(
    model: GaussianProposalModel,
    n_samples: int,
    *,
    rng_seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    return model.sample(n_samples, rng)


def eval_gaussian_proposal_density(
    model: GaussianProposalModel,
    x: np.ndarray,
) -> np.ndarray:
    points = np.atleast_2d(np.asarray(x, dtype=float))
    density = np.exp(model.logpdf(points))
    if np.asarray(x).ndim == 1:
        return density[0]
    return density
