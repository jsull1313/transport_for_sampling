from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Problem(ABC):
    name: str
    dimension: int = 2
    default_coordinate_system: str = "state"

    @abstractmethod
    def initialize_particles(self, num_particles: int) -> np.ndarray:
        """Return the sampler's initial particle cloud."""

    @abstractmethod
    def sample_base(self, num_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Sample from the unconstrained/base distribution in state coordinates."""

    @abstractmethod
    def project_to_domain(self, points: np.ndarray) -> np.ndarray:
        """Project points into the admissible event domain."""

    def project_to_domain_numeric(self, points: np.ndarray) -> np.ndarray:
        """Optionally override with a numerical projection solver."""
        return self.project_to_domain(points)

    @abstractmethod
    def sample_target(self, num_samples: int, seed: int) -> np.ndarray:
        """Sample from the reference conditional target distribution."""

    @abstractmethod
    def target_logpdf(self, points: np.ndarray) -> np.ndarray:
        """Evaluate the conditional target log density in state coordinates."""

    @abstractmethod
    def base_logpdf(self, points: np.ndarray) -> np.ndarray:
        """Evaluate the unconstrained reference/base log density."""

    @abstractmethod
    def base_potential_gradient(self, points: np.ndarray) -> np.ndarray:
        """Evaluate grad U where base density is proportional to exp(-U)."""

    @abstractmethod
    def event_indicator(self, points: np.ndarray) -> np.ndarray:
        """Boolean mask for points in the rare-event domain."""

    @abstractmethod
    def level_set(self, points: np.ndarray) -> np.ndarray:
        """Evaluate G(x) with failure domain F = {x : G(x) <= 0}."""

    @abstractmethod
    def level_set_gradient(self, points: np.ndarray) -> np.ndarray:
        """Evaluate grad G(x) for the level-set representation of the domain."""

    @abstractmethod
    def reference_event_probability(self) -> float:
        """Exact or trusted reference failure probability."""

    @abstractmethod
    def to_coordinates(self, points: np.ndarray, system: str) -> np.ndarray:
        """Map state-space points to a named coordinate system."""

    @abstractmethod
    def from_coordinates(self, coords: np.ndarray, system: str) -> np.ndarray:
        """Map a named coordinate system back to state space."""

    def coordinate_logabsdet_jacobian(
        self, points: np.ndarray, system: str
    ) -> np.ndarray:
        return np.zeros(len(points))

    def storage_views(self, particles: np.ndarray) -> dict[str, np.ndarray]:
        return {"state": particles}

    def aldi_potential_gradient(
        self,
        points: np.ndarray,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement an ALDI potential gradient."
        )

    def aldi_forward_map(
        self,
        points: np.ndarray,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement a gradient-free ALDI forward map."
        )

    def aldi_observation(
        self,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement a gradient-free ALDI observation."
        )

    def aldi_observation_inverse_covariance(
        self,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement a gradient-free ALDI observation covariance."
        )

    def penalized_target_logpdf(
        self,
        points: np.ndarray,
        *,
        penalty_lambda: float,
    ) -> np.ndarray:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement a penalized soft target log density."
        )

    def aldi_target_logpdf(
        self,
        points: np.ndarray,
        *,
        smoothing_scale: float,
        smoothing_shift: float,
    ) -> np.ndarray:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement an ALDI soft target log density."
        )

    def supports_mamla(self) -> bool:
        return False

    def mamla_strict_interior_mask(
        self,
        points: np.ndarray,
        *,
        eps: float,
    ) -> np.ndarray:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support strict-interior MAMLA checks."
        )

    def mamla_barrier(self, points: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement a MAMLA barrier."
        )

    def mamla_barrier_gradient(self, points: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement a MAMLA barrier gradient."
        )

    def mamla_barrier_hessian(self, points: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement a MAMLA barrier Hessian."
        )

    def mamla_interior_point(self) -> np.ndarray:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not provide a strict interior point for MAMLA."
        )

    @abstractmethod
    def reference_density_grid(
        self, bins: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return x-centers, y-centers, and conditional target cell probabilities."""

    @abstractmethod
    def domain_curve(self) -> np.ndarray:
        """Return a curve in state coordinates describing the event boundary."""
