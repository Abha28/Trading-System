"""Pipeline state machine. 12 strict, ordered stages.

Per-strategy state is persisted to `artifacts/state/<sid>.json` so evaluators
can see exactly which stage each strategy reached.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

from engine.io import read_json, write_json


class Stage(IntEnum):
    NONE = 0
    STRATEGIES_LOADED = 1
    DATA_FETCHED_OR_SIMULATED = 2
    STRATEGIES_FORMALISED = 3
    SPECS_VALIDATED = 4
    BACKTESTS_EXECUTED = 5
    LEDGERS_WRITTEN = 6
    METRICS_COMPUTED = 7
    STRATEGIES_CRITIQUED = 8
    OPTIONAL_ROBUSTNESS_TESTS_COMPLETE = 9
    REPORT_GENERATED = 10
    VALIDATION_COMPLETE = 11
    RESULTS_FINALISED = 12


STAGE_NAMES: list[str] = [s.name for s in Stage if s is not Stage.NONE]


class StageOrderError(RuntimeError):
    pass


@dataclass
class StrategyState:
    strategy_id: str
    last_stage: int = 0
    last_stage_name: str = Stage.NONE.name

    @classmethod
    def load(cls, path: Path, strategy_id: str) -> "StrategyState":
        if path.exists():
            raw = read_json(path)
            return cls(**raw)
        return cls(strategy_id=strategy_id)

    def save(self, path: Path) -> None:
        write_json(path, asdict(self))

    def require(self, stage: Stage) -> None:
        if self.last_stage < stage.value - 1:
            raise StageOrderError(
                f"{self.strategy_id}: stage {stage.name} requires "
                f"{Stage(stage.value - 1).name} first (current={Stage(self.last_stage).name})"
            )

    def mark(self, stage: Stage) -> None:
        # Allow idempotent re-runs of the same stage.
        self.last_stage = max(self.last_stage, stage.value)
        self.last_stage_name = Stage(self.last_stage).name
