from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from transport_sampling.problems.base import Problem

from .base import ProposalFitRecord, ProposalFitter, ProposalModel
from .gaussian import GaussianProposalFitter, GaussianProposalModel


@dataclass
class DefensiveGaussianProposalModel(ProposalModel):
    problem: Problem
    coordinate_system: str
    primary: GaussianProposalModel
    broad: GaussianProposalModel
    mixing_weight: float

    name: str = "defensive_gaussian"

    def sample(self, num_samples: int, rng: np.random.Generator) -> np.ndarray:
        use_broad = rng.random(num_samples) < self.mixing_weight
        samples = np.empty((num_samples, self.problem.dimension), dtype=float)
        num_broad = int(np.sum(use_broad))
        if num_broad:
            samples[use_broad] = self.broad.sample(num_broad, rng)
        num_primary = num_samples - num_broad
        if num_primary:
            samples[~use_broad] = self.primary.sample(num_primary, rng)
        return samples

    def logpdf(self, points: np.ndarray) -> np.ndarray:
        log_primary = self.primary.logpdf(points)
        log_broad = self.broad.logpdf(points)
        return logsumexp(
            np.column_stack(
                (
                    np.log1p(-self.mixing_weight) + log_primary,
                    np.log(self.mixing_weight) + log_broad,
                )
            ),
            axis=1,
        )

    def to_record(self) -> ProposalFitRecord:
        return ProposalFitRecord(
            arrays={
                "primary_mean": self.primary.mean,
                "primary_covariance": self.primary.covariance,
                "broad_mean": self.broad.mean,
                "broad_covariance": self.broad.covariance,
            },
            scalars={
                "mixing_weight": self.mixing_weight,
                "primary_regularization": self.primary.regularization,
                "broad_regularization": self.broad.regularization,
            },
            strings={
                "proposal_name": self.name,
                "coordinate_system": self.coordinate_system,
                "primary_name": self.primary.name,
                "broad_name": self.broad.name,
            },
        )


class DefensiveGaussianProposalFitter(ProposalFitter):
    name = "defensive_gaussian"

    def __init__(
        self,
        *,
        coordinate_system: str = "state",
        regularization: float = 1.0e-6,
        broad_inflation: float = 4.0,
        mixing_weight: float = 0.05,
    ) -> None:
        if not (0.0 < mixing_weight < 1.0):
            raise ValueError("mixing_weight must lie in (0, 1).")
        if broad_inflation <= 1.0:
            raise ValueError("broad_inflation must be greater than 1.")
        self.coordinate_system = coordinate_system
        self.regularization = regularization
        self.broad_inflation = broad_inflation
        self.mixing_weight = mixing_weight

    def get_metadata(self) -> dict[str, object]:
        return {
            "coordinate_system": self.coordinate_system,
            "regularization": self.regularization,
            "broad_inflation": self.broad_inflation,
            "mixing_weight": self.mixing_weight,
        }

    def fit(self, particles: np.ndarray, *, problem: Problem) -> ProposalModel:
        base_fitter = GaussianProposalFitter(
            coordinate_system=self.coordinate_system,
            regularization=self.regularization,
        )
        primary = base_fitter.fit(particles, problem=problem)
        if not isinstance(primary, GaussianProposalModel):
            raise TypeError("Expected GaussianProposalModel from GaussianProposalFitter.")
        broad = GaussianProposalModel(
            problem=problem,
            coordinate_system=self.coordinate_system,
            mean=primary.mean.copy(),
            covariance=self.broad_inflation * primary.covariance,
            regularization=primary.regularization,
        )
        return DefensiveGaussianProposalModel(
            problem=problem,
            coordinate_system=self.coordinate_system,
            primary=primary,
            broad=broad,
            mixing_weight=self.mixing_weight,
        )
