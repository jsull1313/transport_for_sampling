from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SamplerConfig:
    num_particles: int = 5000
    step_size: float = 1.0e-7
    final_time: float = 1.0
    save_time: float = 0.02
    seed: int = 151
    progress: bool = True
    progress_steps: int = 100000


@dataclass
class ProposalEvalConfig:
    proposal_fit_time: float = 0.02
    proposal_coordinate_system: str = "state"
    target_reference_samples: int = 50000
    target_reference_seeds: list[int] = field(default_factory=lambda: [2026, 2027, 2028])
    main_reference_seed: int = 2026
    proposal_metric_samples: int = 5000
    proposal_metric_seed: int = 404
    sample_w2_reference_samples: int = 5000
    sample_w2_reference_seed: int = 303
    sample_w2_num_angles: int = 24
    proposal_w2_num_angles: int = 24


@dataclass
class PlotConfig:
    point_times: list[float] = field(default_factory=lambda: [0.0, 0.02, 0.05, 0.1, 0.2, 1.0])
    scatter_points: int = 1800
    grid_bins: int = 150


@dataclass
class ExperimentConfig:
    output_root: Path
    run_name: str
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    proposal_eval: ProposalEvalConfig = field(default_factory=ProposalEvalConfig)
    plotting: PlotConfig = field(default_factory=PlotConfig)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["output_root"] = str(self.output_root)
        return payload
