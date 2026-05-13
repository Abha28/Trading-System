"""Pipeline state machine: ordering + persistence."""
from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.state import Stage, StageOrderError, StrategyState


def test_require_rejects_out_of_order():
    s = StrategyState(strategy_id="sma")
    s.mark(Stage.STRATEGIES_LOADED)
    # Stage 3 requires stage 2 first.
    with pytest.raises(StageOrderError):
        s.require(Stage.STRATEGIES_FORMALISED)


def test_require_accepts_monotonic():
    s = StrategyState(strategy_id="sma")
    for st in [
        Stage.STRATEGIES_LOADED,
        Stage.DATA_FETCHED_OR_SIMULATED,
        Stage.STRATEGIES_FORMALISED,
        Stage.SPECS_VALIDATED,
    ]:
        s.require(st)
        s.mark(st)


def test_state_round_trip(tmp_path: Path):
    p = tmp_path / "state.json"
    s = StrategyState(strategy_id="x")
    s.mark(Stage.METRICS_COMPUTED)
    s.save(p)
    loaded = StrategyState.load(p, "x")
    assert loaded.last_stage == int(Stage.METRICS_COMPUTED)
    assert loaded.last_stage_name == Stage.METRICS_COMPUTED.name
