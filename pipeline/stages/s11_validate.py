"""Stage 11 — VALIDATION_COMPLETE.

Cross-stage invariants. Writes `validation.json`.
"""
from __future__ import annotations

from typing import Any

from engine.io import write_json
from engine.validation.invariants import validate_run
from engine.validation.schema import validate as schema_validate

from ..config import PipelineConfig
from ..paths import Paths


class ValidationError(Exception):
    pass


def run(paths: Paths, cfg: PipelineConfig) -> dict[str, Any]:
    report = validate_run(paths.artifacts, risk_free_annual=cfg.risk_free_annual)
    schema_validate(report, "validation")
    write_json(paths.validation, report)
    if not report["passed"]:
        raise ValidationError(
            f"Validation failed ({report['n_failures']}/{report['n_checks']}). "
            f"See {paths.validation}."
        )
    return report
