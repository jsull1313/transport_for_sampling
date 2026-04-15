from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from transport_sampling.proposals.base import ProposalFitRecord


def ensure_run_layout(run_dir: Path) -> dict[str, Path]:
    paths = {
        "run_dir": run_dir,
        "sampler_data": run_dir / "sampler_data",
        "reference_data": run_dir / "reference_data",
        "figures": run_dir / "figures",
        "proposal_root": run_dir / "proposal_evaluations",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w") as fh:
        json.dump(payload, fh, indent=2)


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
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


def write_array_text(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with path.open("w") as fh:
        for key, value in arrays.items():
            if value.ndim == 0:
                fh.write(f"{key} = {value.item()}\n")
                continue
            formatted = np.array2string(
                value,
                separator=", ",
                precision=10,
                max_line_width=120,
            )
            fh.write(f"{key} = {formatted}\n")


def save_sampler_trajectory(
    path: Path,
    *,
    steps: np.ndarray,
    times: np.ndarray,
    particles_x: np.ndarray,
    storage_views: dict[str, np.ndarray],
) -> None:
    payload = {
        "steps": steps,
        "times": times,
        "particles_x": particles_x,
    }
    payload.update(storage_views)
    np.savez_compressed(path, **payload)


def save_reference_cache(
    path: Path,
    *,
    target_reference_seeds: np.ndarray,
    target_reference_samples: np.ndarray,
) -> None:
    np.savez_compressed(
        path,
        target_reference_seeds=target_reference_seeds,
        target_reference_samples=target_reference_samples,
    )


def save_proposal_records(
    proposal_dir: Path,
    *,
    times: np.ndarray,
    steps: np.ndarray,
    records: list[ProposalFitRecord],
) -> None:
    arrays: dict[str, list[np.ndarray]] = {"times": [times], "steps": [steps]}
    scalars: dict[str, list[float | int]] = {}
    strings: dict[str, list[str]] = {}

    for record in records:
        for key, value in record.arrays.items():
            arrays.setdefault(key, []).append(value)
        for key, value in record.scalars.items():
            scalars.setdefault(key, []).append(value)
        for key, value in record.strings.items():
            strings.setdefault(key, []).append(value)

    payload = {
        "times": times,
        "steps": steps,
    }
    for key, values in arrays.items():
        if key in {"times", "steps"}:
            continue
        payload[key] = np.stack(values, axis=0)
    for key, values in scalars.items():
        payload[key] = np.array(values)
    np.savez_compressed(proposal_dir / "proposal_records.npz", **payload)
    write_json(proposal_dir / "proposal_records.json", strings)
