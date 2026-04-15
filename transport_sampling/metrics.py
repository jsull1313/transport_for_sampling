from __future__ import annotations

import math

import numpy as np

from transport_sampling.proposals.base import ProposalModel
from transport_sampling.problems.base import Problem


def one_dimensional_w2(x: np.ndarray, y: np.ndarray) -> float:
    x_sorted = np.sort(x)
    y_sorted = np.sort(y)
    num_quantiles = max(len(x_sorted), len(y_sorted))
    quantiles = (np.arange(num_quantiles, dtype=float) + 0.5) / num_quantiles
    x_quantiles = np.quantile(x_sorted, quantiles, method="linear")
    y_quantiles = np.quantile(y_sorted, quantiles, method="linear")
    return float(np.sqrt(np.mean((x_quantiles - y_quantiles) ** 2)))


def sliced_w2(points: np.ndarray, reference: np.ndarray, num_angles: int = 24) -> float:
    values = []
    for theta in np.linspace(0.0, math.pi, num_angles, endpoint=False):
        direction = np.array([math.cos(theta), math.sin(theta)])
        values.append(one_dimensional_w2(points @ direction, reference @ direction))
    return float(np.sqrt(np.mean(np.square(values))))


def histogram_probabilities(
    points: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray, eps: float = 1.0e-12
) -> np.ndarray:
    hist, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=[x_edges, y_edges])
    hist = hist.astype(float) + eps
    hist /= hist.sum()
    return hist.T


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * np.log(p / q)))


def proposal_kl_pi_to_q(
    *,
    proposal: ProposalModel,
    problem: Problem,
    reference_target_samples: np.ndarray,
) -> float:
    log_pi = problem.target_logpdf(reference_target_samples)
    log_q = proposal.logpdf(reference_target_samples)
    return float(np.mean(log_pi - log_q))


def proposal_wasserstein(
    *,
    proposal: ProposalModel,
    reference_target_samples: np.ndarray,
    num_samples: int,
    seed: int,
    num_angles: int,
) -> float:
    rng = np.random.default_rng(seed)
    proposal_samples = proposal.sample(num_samples, rng)
    return sliced_w2(proposal_samples, reference_target_samples[:num_samples], num_angles=num_angles)


def proposal_failure_estimate(
    *,
    proposal: ProposalModel,
    problem: Problem,
    num_samples: int,
    seed: int,
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    proposal_samples = proposal.sample(num_samples, rng)
    log_base = problem.base_logpdf(proposal_samples)
    log_q = proposal.logpdf(proposal_samples)
    log_weights = log_base - log_q
    shift = float(np.max(log_weights))
    shifted_weights = np.exp(log_weights - shift)
    normalized_weights = shifted_weights / np.sum(shifted_weights)
    indicator = problem.event_indicator(proposal_samples).astype(float)
    pf_estimate = float(np.sum(indicator * normalized_weights))
    pf_ref = problem.reference_event_probability()
    abs_error = abs(pf_estimate - pf_ref)
    rel_error = abs_error / pf_ref if pf_ref > 0.0 else float("inf")
    ess = float(1.0 / np.sum(normalized_weights**2))
    return pf_estimate, abs_error, rel_error, ess


def evaluate_snis_failure_probability(
    *,
    proposal: ProposalModel,
    problem: Problem,
    num_samples: int,
    seed: int,
) -> dict[str, float]:
    estimate, abs_error, rel_error, ess = proposal_failure_estimate(
        proposal=proposal,
        problem=problem,
        num_samples=num_samples,
        seed=seed,
    )
    return {
        "pf_estimate": estimate,
        "pf_abs_error": abs_error,
        "pf_rel_error": rel_error,
        "pf_ess": ess,
    }
