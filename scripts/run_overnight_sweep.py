#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transport_sampling.overnight_utils import (
    METHOD_LABELS,
    CATEGORY_LABELS,
    iter_run_specs,
    load_suite_config,
    make_experiment_config,
    make_problem,
    make_proposal_fitter,
    make_sampler,
    run_dir_for_spec,
    suite_root_from_config,
)
from transport_sampling.pipeline import evaluate_proposals_on_saved_run, run_sampler_stage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the resumable overnight sweep.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "overnight_sweep.json",
        help="Path to the overnight sweep JSON config.",
    )
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=None,
        help="Optional explicit suite output root. Defaults to results/<suite_name>/",
    )
    parser.add_argument("--benchmark", type=str, default=None)
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--category", type=str, default=None, choices=["hard", "soft", "smoothing"])
    parser.add_argument("--max-seeds", type=int, default=None)
    parser.add_argument("--limit-runs", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Rerun completed runs.")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def ensure_dirs(suite_root: Path) -> dict[str, Path]:
    dirs = {
        "suite_root": suite_root,
        "raw": suite_root / "raw",
        "processed": suite_root / "processed",
        "figures": suite_root / "figures",
        "logs": suite_root / "logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_suite_readme(suite_root: Path, config_path: Path) -> None:
    readme = suite_root / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Overnight Sweep",
                "",
                f"- Config: `{config_path}`",
                "- Run with `scripts/run_overnight_sweep.py`.",
                "- Regenerate processed tables and figures with `scripts/plot_overnight_results.py`.",
                "- Safe to resume: completed runs are skipped unless `--force` is passed.",
                "",
            ]
        )
        + "\n"
    )


def suite_manifest(config: dict, specs, suite_root: Path, config_path: Path) -> dict:
    hard_methods = sorted(
        {spec.method_name for spec in specs if spec.category == "hard"},
        key=lambda name: name,
    )
    soft_methods = sorted(
        {spec.method_name for spec in specs if spec.category in {"soft", "smoothing"}},
        key=lambda name: name,
    )
    return {
        "suite_name": config["suite_name"],
        "suite_root": str(suite_root),
        "config_path": str(config_path),
        "benchmarks": sorted({spec.benchmark_name for spec in specs}),
        "hard_methods": hard_methods,
        "soft_methods": soft_methods,
        "proposal_name": config["proposal"]["name"],
        "proposal_kwargs": config["proposal"].get("kwargs", {}),
        "num_planned_runs": len(specs),
    }


def status_payload(*, spec, run_dir: Path, status: str, message: str | None = None, **extra) -> dict:
    payload = {
        "benchmark_name": spec.benchmark_name,
        "problem_name": spec.problem_name,
        "method_name": spec.method_name,
        "category": spec.category,
        "seed": spec.seed,
        "repeat_count": spec.repeat_count,
        "run_dir": str(run_dir),
        "status": status,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if spec.sweep_name is not None:
        payload["sweep_name"] = spec.sweep_name
    if spec.sweep_value is not None:
        payload["sweep_value"] = spec.sweep_value
    if message is not None:
        payload["message"] = message
    payload.update(extra)
    return payload


def completed(run_dir: Path) -> bool:
    return (run_dir / "run_complete.json").exists()


def main(args: argparse.Namespace) -> int:
    config = load_suite_config(args.config)
    suite_root = args.suite_root or suite_root_from_config(ROOT, config)
    dirs = ensure_dirs(suite_root)
    make_suite_readme(suite_root, args.config)

    specs = iter_run_specs(
        config,
        benchmark_filter=args.benchmark,
        method_filter=args.method,
        category_filter=args.category,
        max_seeds=args.max_seeds,
    )
    if args.limit_runs is not None:
        specs = specs[: args.limit_runs]

    write_json(dirs["raw"] / "suite_manifest.json", suite_manifest(config, specs, suite_root, args.config))
    write_csv(
        dirs["raw"] / "run_plan.csv",
        [
            {
                "benchmark_name": spec.benchmark_name,
                "problem_name": spec.problem_name,
                "method_name": spec.method_name,
                "method_label": METHOD_LABELS.get(spec.method_name, spec.method_name),
                "category": spec.category,
                "category_label": CATEGORY_LABELS.get(spec.category, spec.category),
                "seed": spec.seed,
                "repeat_count": spec.repeat_count,
                "num_particles": spec.num_particles,
                "step_size": spec.step_size,
                "final_time": spec.final_time,
                "save_time": spec.save_time,
                "proposal_fit_time": spec.proposal_fit_time,
                "run_dir": str(run_dir_for_spec(suite_root, spec)),
                "soft_target_kind": spec.soft_target_kind,
                "soft_target_params": json.dumps(spec.soft_target_params or {}),
                "sweep_name": spec.sweep_name or "",
                "sweep_value": "" if spec.sweep_value is None else spec.sweep_value,
            }
            for spec in specs
        ],
    )

    proposal_fitter = make_proposal_fitter(config)
    status_rows: list[dict] = []
    total = len(specs)
    for index, spec in enumerate(specs, start=1):
        run_dir = run_dir_for_spec(suite_root, spec)
        if completed(run_dir) and not args.force:
            print(
                f"[skip {index}/{total}] {spec.benchmark_name} / {spec.method_name} / seed={spec.seed} already complete",
                flush=True,
            )
            status_rows.append(status_payload(spec=spec, run_dir=run_dir, status="skipped_complete"))
            continue

        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            run_dir / "sweep_run_spec.json",
            {
                "benchmark_name": spec.benchmark_name,
                "problem_name": spec.problem_name,
                "method_name": spec.method_name,
                "category": spec.category,
                "seed": spec.seed,
                "sampler_kwargs": spec.sampler_kwargs,
                "soft_target_kind": spec.soft_target_kind,
                "soft_target_params": spec.soft_target_params,
                "sweep_name": spec.sweep_name,
                "sweep_value": spec.sweep_value,
            },
        )
        write_json(run_dir / "run_status.json", status_payload(spec=spec, run_dir=run_dir, status="running"))

        start = time.perf_counter()
        print(
            f"[run {index}/{total}] benchmark={spec.benchmark_name} method={spec.method_name} "
            f"category={spec.category} seed={spec.seed}",
            flush=True,
        )
        try:
            problem = make_problem(spec.problem_name)
            sampler = make_sampler(spec.method_name, spec.sampler_kwargs)
            experiment_config = make_experiment_config(
                spec=spec,
                suite_root=suite_root,
                references_cfg=config["references"],
            )
            run_sampler_stage(
                problem=problem,
                sampler=sampler,
                config=experiment_config,
                run_dir=run_dir,
            )
            proposal_dir = evaluate_proposals_on_saved_run(
                problem=problem,
                proposal_fitter=proposal_fitter,
                config=experiment_config,
                run_dir=run_dir,
            )
            elapsed = time.perf_counter() - start
            payload = status_payload(
                spec=spec,
                run_dir=run_dir,
                status="completed",
                elapsed_wall_seconds=elapsed,
                proposal_dir=str(proposal_dir),
            )
            write_json(run_dir / "run_complete.json", payload)
            write_json(run_dir / "run_status.json", payload)
            status_rows.append(payload)
        except Exception as exc:  # pragma: no cover - best effort logging
            payload = status_payload(
                spec=spec,
                run_dir=run_dir,
                status="failed",
                message=str(exc),
                traceback=traceback.format_exc(),
            )
            write_json(run_dir / "run_status.json", payload)
            write_json(run_dir / "run_failed.json", payload)
            status_rows.append(payload)
            print(
                f"[fail {index}/{total}] benchmark={spec.benchmark_name} method={spec.method_name} "
                f"seed={spec.seed}: {exc}",
                flush=True,
            )
            if args.fail_fast:
                write_csv(dirs["raw"] / "run_status.csv", status_rows)
                return 1

    write_csv(dirs["raw"] / "run_status.csv", status_rows)
    print(f"[done] suite_root={suite_root}", flush=True)
    return 0


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(main(args))
