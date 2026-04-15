from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from transport_sampling.problems.base import Problem


class Sampler(ABC):
    name: str

    def get_metadata(self) -> dict[str, object]:
        return {}

    def observe(self, particles: np.ndarray, *, problem: Problem) -> dict[str, float]:
        return {}

    @abstractmethod
    def initialize(
        self,
        problem: Problem,
        num_particles: int,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Create the initial particle cloud."""

    @abstractmethod
    def step(
        self,
        particles: np.ndarray,
        *,
        problem: Problem,
        step_size: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Advance the sampler one step and return auxiliary diagnostics.

        Keys starting with ``cost_`` are interpreted as per-step compute-budget
        counters and are accumulated by the pipeline.
        """
