from __future__ import annotations

from transport_sampling.problems import (
    HardParabolaRareProblem,
    HardSaddleProblem,
    HardParabolaProblem,
    HyperbolicSaddleProblem,
    ParabolaProblem,
)
from transport_sampling.proposals import (
    DefensiveGaussianProposalFitter,
    GaussianMixtureProposalFitter,
    GaussianProposalFitter,
)
from transport_sampling.samplers import (
    ALDISampler,
    GradientFreeALDISampler,
    LocalHalfspaceReflectedEulerSampler,
    MAMLASampler,
    PenalizedLangevinSampler,
    ProjectedULASampler,
    ReflectedEulerSampler,
)


PROBLEM_REGISTRY = {
    "hard_parabola": HardParabolaProblem,
    "hard_parabola_rare": HardParabolaRareProblem,
    "hard_saddle": HardSaddleProblem,
    "hyperbolic_saddle": HyperbolicSaddleProblem,
    "parabola": ParabolaProblem,
}

SAMPLER_REGISTRY = {
    "aldi": ALDISampler,
    "aldi_gradient_free": GradientFreeALDISampler,
    "local_reflected_euler": LocalHalfspaceReflectedEulerSampler,
    "mamla": MAMLASampler,
    "penalized_langevin": PenalizedLangevinSampler,
    "projected_ula": ProjectedULASampler,
    "reflected_euler": ReflectedEulerSampler,
}

PROPOSAL_REGISTRY = {
    "defensive_gaussian": DefensiveGaussianProposalFitter,
    "gaussian": GaussianProposalFitter,
    "gaussian_mixture": GaussianMixtureProposalFitter,
}
