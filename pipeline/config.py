"""Pipeline configuration.

Three-tier override (low -> high priority):
  1. `configs/pipeline.json` (committed defaults)
  2. Environment variables
  3. CLI flags (merged by the CLI layer)

Exposed as an immutable `PipelineConfig` dataclass.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from engine.io import read_json


DEFAULT_CONFIG_PATH = Path("configs/pipeline.json")


@dataclass(frozen=True)
class PipelineConfig:
    risk_free_annual: float = 0.0
    robustness_enabled: bool = True
    walk_forward_folds: int = 4
    sensitivity_perturbations: tuple[float, ...] = (-0.25, -0.10, 0.10, 0.25)
    provider: str = "auto"   # 'auto' | 'groq' | 'heuristic'
    artifacts_subdir: str = "artifacts"
    strategies_subdir: str = "strategies"
    risk_free_annual_source: str = "configs/pipeline.json"  # for auditability
    extra: dict[str, Any] = field(default_factory=dict)

    def redacted(self) -> dict[str, Any]:
        d = {
            "risk_free_annual": self.risk_free_annual,
            "robustness_enabled": self.robustness_enabled,
            "walk_forward_folds": self.walk_forward_folds,
            "sensitivity_perturbations": list(self.sensitivity_perturbations),
            "provider": self.provider,
            "artifacts_subdir": self.artifacts_subdir,
            "strategies_subdir": self.strategies_subdir,
        }
        return d


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> PipelineConfig:
    cfg = PipelineConfig()
    if path.exists():
        raw = read_json(path)
        cfg = replace(
            cfg,
            risk_free_annual=float(raw.get("risk_free_annual", cfg.risk_free_annual)),
            robustness_enabled=bool(raw.get("robustness_enabled", cfg.robustness_enabled)),
            walk_forward_folds=int(raw.get("walk_forward_folds", cfg.walk_forward_folds)),
            sensitivity_perturbations=tuple(
                raw.get("sensitivity_perturbations", cfg.sensitivity_perturbations)
            ),
            provider=str(raw.get("provider", cfg.provider)),
        )
    # Environment overrides
    env_provider = os.environ.get("PIPELINE_PROVIDER")
    if env_provider:
        cfg = replace(cfg, provider=env_provider)
    env_rf = os.environ.get("PIPELINE_RISK_FREE")
    if env_rf is not None:
        try:
            cfg = replace(cfg, risk_free_annual=float(env_rf))
        except ValueError:
            pass
    return cfg
