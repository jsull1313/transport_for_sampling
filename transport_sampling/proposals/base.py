from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from transport_sampling.problems.base import Problem


@dataclass
class ProposalFitRecord:
    arrays: dict[str, np.ndarray]
    scalars: dict[str, float | int]
    strings: dict[str, str]


class ProposalModel(ABC):
    name: str
    coordinate_system: str

    @abstractmethod
    def sample(self, num_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Sample proposal points in state coordinates."""

    @abstractmethod
    def logpdf(self, points: np.ndarray) -> np.ndarray:
        """Evaluate the proposal log density in state coordinates."""

    @abstractmethod
    def to_record(self) -> ProposalFitRecord:
        """Return serializable proposal parameters."""


class ProposalFitter(ABC):
    name: str

    def get_metadata(self) -> dict[str, object]:
        return {}

    @abstractmethod
    def fit(self, particles: np.ndarray, *, problem: Problem) -> ProposalModel:
        """Fit a proposal to the current particle cloud."""
