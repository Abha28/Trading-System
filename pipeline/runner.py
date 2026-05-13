"""Linear stage runner. No concurrency, no async, no queues."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from llm.call_log import LLMCallLogger
from llm.client import LLMClient, get_client

from .config import PipelineConfig, load_config
from .paths import Paths, paths_for
from .stages import (
    s01_load_strategies, s02_fetch_data, s03_formalise, s04_validate_specs,
    s05_backtest, s06_write_ledgers, s07_metrics, s08_critique,
    s09_robustness, s10_report, s11_validate, s12_finalise,
)
from .state import Stage, StrategyState


def _mark_all(paths: Paths, strategy_ids: list[str], stage: Stage) -> None:
    for sid in strategy_ids:
        s = StrategyState.load(paths.state(sid), sid)
        s.mark(stage)
        s.save(paths.state(sid))


def run_pipeline(
    *,
    root: Path,
    config: PipelineConfig | None = None,
    provider: str | None = None,
    up_to: Stage = Stage.RESULTS_FINALISED,
) -> dict[str, Any]:
    """Run stages 1..up_to. Idempotent per-stage."""
    cfg = config or load_config()
    if provider is not None:
        from dataclasses import replace
        cfg = replace(cfg, provider=provider)

    paths = paths_for(root, cfg.artifacts_subdir, cfg.strategies_subdir)
    paths.artifacts.mkdir(parents=True, exist_ok=True)
    paths.state_dir.mkdir(parents=True, exist_ok=True)

    client: LLMClient = get_client(cfg.provider)
    logger = LLMCallLogger(paths.artifacts)

    results: dict[str, Any] = {}

    # Stage 1
    if up_to >= Stage.STRATEGIES_LOADED:
        results["s01"] = s01_load_strategies.run(paths)
        sids = [e["id"] for e in results["s01"]["strategies"]]
        _mark_all(paths, sids, Stage.STRATEGIES_LOADED)

    # Stage 2
    if up_to >= Stage.DATA_FETCHED_OR_SIMULATED:
        results["s02"] = s02_fetch_data.run(paths, cfg)
        _mark_all(paths, sids, Stage.DATA_FETCHED_OR_SIMULATED)

    # Stage 3 (LLM)
    if up_to >= Stage.STRATEGIES_FORMALISED:
        results["s03"] = s03_formalise.run(paths, client, logger)
        _mark_all(paths, sids, Stage.STRATEGIES_FORMALISED)

    # Stage 4
    if up_to >= Stage.SPECS_VALIDATED:
        results["s04"] = s04_validate_specs.run(paths)
        _mark_all(paths, sids, Stage.SPECS_VALIDATED)

    # Stage 5
    if up_to >= Stage.BACKTESTS_EXECUTED:
        bt = s05_backtest.run(paths)
        results["s05"] = {"n_backtested": bt["n_backtested"]}
        _mark_all(paths, sids, Stage.BACKTESTS_EXECUTED)

    # Stage 6
    if up_to >= Stage.LEDGERS_WRITTEN:
        results["s06"] = s06_write_ledgers.run(paths, bt["results"])
        _mark_all(paths, sids, Stage.LEDGERS_WRITTEN)

    # Stage 7
    if up_to >= Stage.METRICS_COMPUTED:
        results["s07"] = s07_metrics.run(paths, cfg)
        _mark_all(paths, sids, Stage.METRICS_COMPUTED)

    # Stage 8 (LLM)
    if up_to >= Stage.STRATEGIES_CRITIQUED:
        results["s08"] = s08_critique.run(paths, client, logger)
        _mark_all(paths, sids, Stage.STRATEGIES_CRITIQUED)

    # Stage 9
    if up_to >= Stage.OPTIONAL_ROBUSTNESS_TESTS_COMPLETE:
        results["s09"] = s09_robustness.run(paths, cfg)
        _mark_all(paths, sids, Stage.OPTIONAL_ROBUSTNESS_TESTS_COMPLETE)

    # Stage 10
    if up_to >= Stage.REPORT_GENERATED:
        results["s10"] = s10_report.run(paths)
        _mark_all(paths, sids, Stage.REPORT_GENERATED)

    # Stage 11
    if up_to >= Stage.VALIDATION_COMPLETE:
        results["s11"] = s11_validate.run(paths, cfg)
        _mark_all(paths, sids, Stage.VALIDATION_COMPLETE)

    # Stage 12
    if up_to >= Stage.RESULTS_FINALISED:
        results["s12"] = s12_finalise.run(
            paths, cfg, llm_provider=client.provider, llm_model=client.model,
        )
        _mark_all(paths, sids, Stage.RESULTS_FINALISED)

    return {
        "llm_provider": client.provider,
        "llm_model": client.model,
        "stages": results,
    }
