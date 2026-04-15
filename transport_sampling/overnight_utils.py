from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from transport_sampling.config import ExperimentConfig, PlotConfig, ProposalEvalConfig, SamplerConfig
from transport_sampling.proposals.defensive_gaussian import (
    DefensiveGaussianProposalFitter,
    DefensiveGaussianProposalModel,
)
from transport_sampling.proposals.gaussian import GaussianProposalModel
from transport_sampling.reference_tools import (
    fixed_random_directions,
    sample_from_grid_logpdf,
    save_reference_bundle,
    sliced_w2_with_directions,
)
from transport_sampling.registry import PROBLEM_REGISTRY, PROPOSAL_REGISTRY, SAMPLER_REGISTRY


METHOD_ORDER = [
    "local_reflected_euler",
    "projected_ula",
    "mamla",
    "penalized_langevin",
    "aldi",
    "aldi_gradient_free",
]

METHOD_LABELS = {
    "local_reflected_euler": "Local reflected Euler",
    "projected_ula": "Projected ULA",
    "mamla": "MAMLA",
    "penalized_langevin": "Penalized Langevin",
    "aldi": "ALDI",
    "aldi_gradient_free": "Gradient-free ALDI",
}

METHOD_COLORS = {
    "local_reflected_euler": "#14746f",
    "projected_ula": "#355070",
    "mamla": "#9b2226",
    "penalized_langevin": "#2a9d8f",
    "aldi": "#bc6c25",
    "aldi_gradient_free": "#6d597a",
}

METHOD_LINESTYLES = {
    "local_reflected_euler": "-",
    "projected_ula": "-.",
    "mamla": "--",
    "penalized_langevin": "-",
    "aldi": "--",
    "aldi_gradient_free": "-.",
}

METHOD_MARKERS = {
    "local_reflected_euler": "o",
    "projected_ula": "s",
    "mamla": "^",
    "penalized_langevin": "o",
    "aldi": "s",
    "aldi_gradient_free": "^",
}

CATEGORY_LABELS = {
    "hard": "hard",
    "soft": "soft",
    "smoothing": "soft_sweep",
}


@dataclass(frozen=True)
class SweepRunSpec:
    benchmark_name: str
    problem_name: str
    method_name: str
    category: str
    repeat_count: int
    seed_index: int
    seed: int
    num_particles: int
    step_size: float
    final_time: float
    save_time: float
    proposal_fit_time: float
    point_times: tuple[float, ...]
    sampler_kwargs: dict[str, Any]
    soft_target_kind: str | None = None
    soft_target_params: dict[str, Any] | None = None
    sweep_name: str | None = None
    sweep_value: float | None = None

    @property
    def run_slug(self) -> str:
        if self.sweep_name is not None:
            assert self.sweep_value is not None
            return f"{self.method_name}__{self.sweep_name}__{self.sweep_value:.6g}__seed_{self.seed:04d}"
        return f"{self.method_name}__seed_{self.seed:04d}"


def load_suite_config(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        return json.load(fh)


def suite_root_from_config(root: Path, config: dict[str, Any]) -> Path:
    return root / "results" / config["suite_name"]


def method_sort_key(name: str) -> tuple[int, str]:
    return (METHOD_ORDER.index(name), name) if name in METHOD_ORDER else (999, name)


def make_proposal_fitter(config: dict[str, Any]):
    proposal_name = config["proposal"]["name"]
    kwargs = config["proposal"].get("kwargs", {})
    return PROPOSAL_REGISTRY[proposal_name](**kwargs)


def iter_run_specs(
    config: dict[str, Any],
    *,
    benchmark_filter: str | None = None,
    method_filter: str | None = None,
    category_filter: str | None = None,
    max_seeds: int | None = None,
) -> list[SweepRunSpec]:
    base_seed = int(config.get("base_seed", 0))
    specs: list[SweepRunSpec] = []

    for group_name, category in (("hard_tasks", "hard"), ("soft_tasks", "soft")):
        for group_index, task_group in enumerate(config.get(group_name, [])):
            benchmark_name = task_group["benchmark_name"]
            if benchmark_filter is not None and benchmark_name != benchmark_filter:
                continue
            repeat_count = int(task_group["repeat_count"])
            repeat_limit = min(repeat_count, max_seeds) if max_seeds is not None else repeat_count
            for method_index, method_cfg in enumerate(task_group["methods"]):
                method_name = method_cfg["method_name"]
                if method_filter is not None and method_name != method_filter:
                    continue
                if category_filter is not None and category != category_filter:
                    continue
                for seed_index in range(repeat_limit):
                    seed = (
                        base_seed
                        + 10000 * group_index
                        + 1000 * method_index
                        + seed_index
                    )
                    specs.append(
                        SweepRunSpec(
                            benchmark_name=benchmark_name,
                            problem_name=task_group["problem_name"],
                            method_name=method_name,
                            category=category,
                            repeat_count=repeat_count,
                            seed_index=seed_index,
                            seed=seed,
                            num_particles=int(method_cfg["num_particles"]),
                            step_size=float(method_cfg["step_size"]),
                            final_time=float(method_cfg["final_time"]),
                            save_time=float(method_cfg["save_time"]),
                            proposal_fit_time=float(method_cfg["proposal_fit_time"]),
                            point_times=tuple(float(x) for x in method_cfg["point_times"]),
                            sampler_kwargs=dict(method_cfg.get("sampler_kwargs", {})),
                            soft_target_kind=method_cfg.get("soft_target_kind"),
                            soft_target_params=dict(method_cfg.get("soft_target_params", {}))
                            if method_cfg.get("soft_target_params") is not None
                            else None,
                        )
                    )

    for sweep_index, sweep_cfg in enumerate(config.get("smoothing_sweeps", [])):
        benchmark_name = sweep_cfg["benchmark_name"]
        if benchmark_filter is not None and benchmark_name != benchmark_filter:
            continue
        method_name = sweep_cfg["method_name"]
        if method_filter is not None and method_name != method_filter:
            continue
        if category_filter is not None and category_filter not in {"soft", "smoothing"}:
            continue
        repeat_count = int(sweep_cfg["repeat_count"])
        repeat_limit = min(repeat_count, max_seeds) if max_seeds is not None else repeat_count
        for value_index, value in enumerate(sweep_cfg["smoothing_values"]):
            for seed_index in range(repeat_limit):
                seed = (
                    base_seed
                    + 50000
                    + 1000 * sweep_index
                    + 100 * value_index
                    + seed_index
                )
                sampler_kwargs = dict(sweep_cfg.get("sampler_kwargs_template", {}))
                sampler_kwargs["smoothing_scale"] = float(value)
                specs.append(
                    SweepRunSpec(
                        benchmark_name=benchmark_name,
                        problem_name=sweep_cfg["problem_name"],
                        method_name=method_name,
                        category="smoothing",
                        repeat_count=repeat_count,
                        seed_index=seed_index,
                        seed=seed,
                        num_particles=int(sweep_cfg["num_particles"]),
                        step_size=float(sweep_cfg["step_size"]),
                        final_time=float(sweep_cfg["final_time"]),
                        save_time=float(sweep_cfg["save_time"]),
                        proposal_fit_time=float(sweep_cfg["proposal_fit_time"]),
                        point_times=tuple(float(x) for x in sweep_cfg["point_times"]),
                        sampler_kwargs=sampler_kwargs,
                        soft_target_kind=sweep_cfg["soft_target_kind"],
                        soft_target_params={
                            "smoothing_scale": float(value),
                            "smoothing_shift": float(value),
                        },
                        sweep_name=sweep_cfg["sweep_name"],
                        sweep_value=float(value),
                    )
                )

    return sorted(
        specs,
        key=lambda spec: (
            spec.benchmark_name,
            spec.category,
            method_sort_key(spec.method_name),
            spec.sweep_name or "",
            -1.0 if spec.sweep_value is None else spec.sweep_value,
            spec.seed,
        ),
    )


def run_dir_for_spec(suite_root: Path, spec: SweepRunSpec) -> Path:
    if spec.category == "smoothing":
        assert spec.sweep_name is not None and spec.sweep_value is not None
        variant = f"{spec.sweep_name}__{spec.sweep_value:.6g}"
        return (
            suite_root
            / "raw"
            / "runs"
            / "smoothing"
            / spec.benchmark_name
            / spec.method_name
            / variant
            / f"seed_{spec.seed:04d}"
        )
    return (
        suite_root
        / "raw"
        / "runs"
        / spec.category
        / spec.benchmark_name
        / spec.method_name
        / f"seed_{spec.seed:04d}"
    )


def make_experiment_config(
    *,
    spec: SweepRunSpec,
    suite_root: Path,
    references_cfg: dict[str, Any],
) -> ExperimentConfig:
    return ExperimentConfig(
        output_root=suite_root / "raw" / "runs",
        run_name=spec.run_slug,
        sampler=SamplerConfig(
            num_particles=spec.num_particles,
            step_size=spec.step_size,
            final_time=spec.final_time,
            save_time=spec.save_time,
            seed=spec.seed,
            progress=True,
            progress_steps=max(1, int(round(0.1 / spec.step_size))),
        ),
        proposal_eval=ProposalEvalConfig(
            proposal_fit_time=spec.proposal_fit_time,
            proposal_coordinate_system="state",
            target_reference_samples=int(references_cfg["proposal_reference_samples"]),
            target_reference_seeds=[2026, 2027, 2028],
            main_reference_seed=2026,
            proposal_metric_samples=int(references_cfg["proposal_reference_samples"]),
            proposal_metric_seed=404,
            sample_w2_reference_samples=int(references_cfg["w2_reference_subsample"]),
            sample_w2_reference_seed=303,
            sample_w2_num_angles=int(references_cfg["fixed_projection_count"]),
            proposal_w2_num_angles=int(references_cfg["fixed_projection_count"]),
        ),
        plotting=PlotConfig(
            point_times=list(spec.point_times),
            scatter_points=min(2500, max(300, spec.num_particles)),
            grid_bins=180,
        ),
    )


def make_problem(problem_name: str):
    return PROBLEM_REGISTRY[problem_name]()


def make_sampler(method_name: str, sampler_kwargs: dict[str, Any]):
    return SAMPLER_REGISTRY[method_name](**sampler_kwargs)


def hard_reference_path(suite_root: Path, benchmark_name: str) -> Path:
    return suite_root / "raw" / "references" / benchmark_name / "hard_target_reference.npz"


def soft_reference_path(
    suite_root: Path,
    benchmark_name: str,
    method_name: str,
    soft_target_kind: str,
    params: dict[str, Any],
) -> Path:
    parts = [f"{key}_{params[key]:.6g}" for key in sorted(params)]
    slug = "__".join(parts) if parts else "default"
    return (
        suite_root
        / "raw"
        / "references"
        / benchmark_name
        / f"{method_name}__{soft_target_kind}__{slug}.npz"
    )


def directions_path(suite_root: Path) -> Path:
    return suite_root / "raw" / "references" / "fixed_sliced_w2_directions.npz"


def ensure_fixed_directions(
    suite_root: Path,
    *,
    num_directions: int,
    seed: int,
) -> np.ndarray:
    path = directions_path(suite_root)
    if path.exists():
        return np.load(path)["directions"]
    directions = fixed_random_directions(num_directions, seed)
    save_reference_bundle(
        path,
        samples=np.zeros((0, 2)),
        directions=directions,
        metadata={
            "num_directions": int(num_directions),
            "seed": int(seed),
        },
    )
    return directions


def ensure_hard_reference(
    suite_root: Path,
    *,
    benchmark_name: str,
    problem_name: str,
    num_samples: int,
    seed: int,
    directions: np.ndarray,
) -> np.ndarray:
    path = hard_reference_path(suite_root, benchmark_name)
    if path.exists():
        return np.load(path)["samples"]
    problem = make_problem(problem_name)
    samples = problem.sample_target(num_samples, seed=seed)
    save_reference_bundle(
        path,
        samples=samples,
        directions=directions,
        metadata={
            "benchmark_name": benchmark_name,
            "problem_name": problem_name,
            "reference_kind": "hard_target",
            "num_samples": int(num_samples),
            "seed": int(seed),
        },
    )
    return samples


def _soft_target_logpdf(problem, soft_target_kind: str, params: dict[str, Any]):
    if soft_target_kind == "penalized":
        penalty_lambda = float(params["penalty_lambda"])
        return lambda points: problem.penalized_target_logpdf(points, penalty_lambda=penalty_lambda)
    if soft_target_kind == "aldi":
        smoothing_scale = float(params["smoothing_scale"])
        smoothing_shift = float(params.get("smoothing_shift", smoothing_scale))
        return lambda points: problem.aldi_target_logpdf(
            points,
            smoothing_scale=smoothing_scale,
            smoothing_shift=smoothing_shift,
        )
    raise ValueError(f"Unsupported soft target kind: {soft_target_kind}")


def ensure_soft_reference(
    suite_root: Path,
    *,
    benchmark_name: str,
    problem_name: str,
    method_name: str,
    soft_target_kind: str,
    params: dict[str, Any],
    num_samples: int,
    bins: int,
    seed: int,
    directions: np.ndarray,
) -> np.ndarray:
    path = soft_reference_path(suite_root, benchmark_name, method_name, soft_target_kind, params)
    if path.exists():
        return np.load(path)["samples"]
    problem = make_problem(problem_name)
    logpdf_fn = _soft_target_logpdf(problem, soft_target_kind, params)
    samples = sample_from_grid_logpdf(
        problem=problem,
        logpdf_fn=logpdf_fn,
        bins=bins,
        num_samples=num_samples,
        seed=seed,
    )
    save_reference_bundle(
        path,
        samples=samples,
        directions=directions,
        metadata={
            "benchmark_name": benchmark_name,
            "problem_name": problem_name,
            "method_name": method_name,
            "reference_kind": "soft_target",
            "soft_target_kind": soft_target_kind,
            "params": params,
            "num_samples": int(num_samples),
            "grid_bins": int(bins),
            "seed": int(seed),
        },
    )
    return samples


def compute_soft_target_gap(
    *,
    suite_root: Path,
    benchmark_name: str,
    problem_name: str,
    method_name: str,
    soft_target_kind: str,
    params: dict[str, Any],
    references_cfg: dict[str, Any],
    directions: np.ndarray,
) -> float:
    hard_reference = ensure_hard_reference(
        suite_root,
        benchmark_name=benchmark_name,
        problem_name=problem_name,
        num_samples=int(references_cfg["soft_target_samples"]),
        seed=91101,
        directions=directions,
    )
    soft_reference = ensure_soft_reference(
        suite_root,
        benchmark_name=benchmark_name,
        problem_name=problem_name,
        method_name=method_name,
        soft_target_kind=soft_target_kind,
        params=params,
        num_samples=int(references_cfg["soft_target_samples"]),
        bins=int(references_cfg["soft_target_grid_bins"]),
        seed=91121,
        directions=directions,
    )
    n = min(
        len(hard_reference),
        len(soft_reference),
        int(references_cfg["w2_reference_subsample"]),
    )
    return sliced_w2_with_directions(
        soft_reference[:n],
        hard_reference[:n],
        directions=directions,
    )


def load_proposal_model(problem_name: str, proposal_name: str, proposal_records_path: Path, index: int = -1):
    problem = make_problem(problem_name)
    records = np.load(proposal_records_path)
    if proposal_name == "defensive_gaussian":
        primary = GaussianProposalModel(
            problem=problem,
            coordinate_system="state",
            mean=records["primary_mean"][index],
            covariance=records["primary_covariance"][index],
            regularization=float(records["primary_regularization"][index]),
        )
        broad = GaussianProposalModel(
            problem=problem,
            coordinate_system="state",
            mean=records["broad_mean"][index],
            covariance=records["broad_covariance"][index],
            regularization=float(records["broad_regularization"][index]),
        )
        return DefensiveGaussianProposalModel(
            problem=problem,
            coordinate_system="state",
            primary=primary,
            broad=broad,
            mixing_weight=float(records["mixing_weight"][index]),
        )
    if proposal_name == "gaussian":
        return GaussianProposalModel(
            problem=problem,
            coordinate_system="state",
            mean=records["mean"][index],
            covariance=records["covariance"][index],
            regularization=float(records["regularization"][index]),
        )
    raise ValueError(f"Unsupported proposal record loader for {proposal_name}.")


def compute_weight_diagnostics(
    *,
    proposal,
    problem,
    num_samples: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    proposal_samples = proposal.sample(num_samples, rng)
    log_weights = problem.base_logpdf(proposal_samples) - proposal.logpdf(proposal_samples)
    shift = float(np.max(log_weights))
    shifted = np.exp(log_weights - shift)
    normalized = shifted / np.sum(shifted)
    scaled = shifted / np.mean(shifted)
    indicator = problem.event_indicator(proposal_samples).astype(float)
    pf_estimate = float(np.sum(indicator * normalized))
    pf_ref = float(problem.reference_event_probability())
    abs_error = abs(pf_estimate - pf_ref)
    rel_error = abs_error / pf_ref if pf_ref > 0.0 else float("inf")
    ess = float(1.0 / np.sum(normalized**2))
    order = np.sort(normalized)[::-1]
    top_1_count = max(1, int(math.ceil(0.01 * len(order))))
    top_5_count = max(1, int(math.ceil(0.05 * len(order))))
    return {
        "pf_estimate": pf_estimate,
        "pf_abs_error": abs_error,
        "pf_rel_error": rel_error,
        "pf_squared_error": abs_error**2,
        "ess_snis": ess,
        "normalized_weight_cv": float(np.std(scaled) / np.mean(scaled)),
        "top_1pct_weight_mass": float(np.sum(order[:top_1_count])),
        "top_5pct_weight_mass": float(np.sum(order[:top_5_count])),
        "max_normalized_weight": float(order[0]),
    }


def sampler_model_budget_from_row(row: dict[str, Any]) -> float:
    keys = (
        "cost_G_evals",
        "cost_gradient_evals",
        "cost_level_set_gradient_evals",
        "cost_projections",
        "cost_boundary_hit_solves",
        "cost_barrier_gradient_evals",
        "cost_barrier_hessian_evals",
        "cost_inverse_map_solves",
        "cost_forward_evals",
    )
    return float(sum(float(row.get(key, 0.0) or 0.0) for key in keys))


def proposal_model_budget_from_row(row: dict[str, Any]) -> float:
    keys = (
        "cost_proposal_fit_particles",
        "cost_kl_reference_samples",
        "cost_proposal_samples_for_w2",
        "cost_proposal_samples_for_pf",
    )
    return float(sum(float(row.get(key, 0.0) or 0.0) for key in keys))


def geometric_grid(values: np.ndarray, levels: int) -> np.ndarray:
    positive = np.asarray([value for value in values if np.isfinite(value) and value > 0.0], dtype=float)
    if positive.size == 0:
        return np.array([], dtype=float)
    lo = float(np.min(positive))
    hi = float(np.max(positive))
    if levels <= 1 or math.isclose(lo, hi):
        return np.array([lo], dtype=float)
    return np.geomspace(lo, hi, levels)


def aggregate_on_grid(
    rows: list[dict[str, Any]],
    *,
    group_keys: tuple[str, ...],
    x_key: str,
    y_keys: tuple[str, ...],
    grid: np.ndarray,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(tuple(row[key] for key in group_keys), []).append(row)

    aggregated: list[dict[str, Any]] = []
    for group, group_rows in grouped.items():
        seed_map: dict[Any, list[dict[str, Any]]] = {}
        for row in group_rows:
            seed_map.setdefault(row["seed"], []).append(row)

        per_seed_values: dict[float, dict[str, list[float]]] = {}
        for seed, seed_rows in seed_map.items():
            seed_rows = sorted(seed_rows, key=lambda item: float(item[x_key]))
            x = np.array([float(item[x_key]) for item in seed_rows], dtype=float)
            finite_mask = np.isfinite(x) & (x > 0.0)
            if np.sum(finite_mask) < 2:
                continue
            x = x[finite_mask]
            for metric in y_keys:
                y = np.array([float(item[metric]) for item in seed_rows], dtype=float)[finite_mask]
                valid = np.isfinite(y)
                if np.sum(valid) < 2:
                    continue
                xp = x[valid]
                yp = y[valid]
                y_interp = np.interp(grid, xp, yp, left=np.nan, right=np.nan)
                for grid_value, interp_value in zip(grid, y_interp):
                    if not np.isfinite(interp_value):
                        continue
                    per_seed_values.setdefault(grid_value, {}).setdefault(metric, []).append(float(interp_value))

        for grid_value in grid:
            payload: dict[str, Any] = {key: value for key, value in zip(group_keys, group)}
            payload[x_key] = float(grid_value)
            num_repeats = 0
            for metric in y_keys:
                values = np.asarray(per_seed_values.get(float(grid_value), {}).get(metric, []), dtype=float)
                if values.size == 0:
                    continue
                num_repeats = max(num_repeats, int(values.size))
                payload[f"{metric}_median"] = float(np.median(values))
                payload[f"{metric}_q25"] = float(np.quantile(values, 0.25))
                payload[f"{metric}_q75"] = float(np.quantile(values, 0.75))
                payload[f"{metric}_mean"] = float(np.mean(values))
            payload["num_repeats"] = num_repeats
            aggregated.append(payload)
    return aggregated
