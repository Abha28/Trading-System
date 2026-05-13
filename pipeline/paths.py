"""Centralised artifact path resolution.

Every path the pipeline reads or writes resolves through this module so that
changing the on-disk layout requires editing exactly one file.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path
    artifacts: Path

    # Input (immutable)
    strategies_input: Path

    # Generated artifacts
    strategies_json: Path
    data_manifest: Path
    metrics_json: Path
    critiques_json: Path
    walk_forward: Path
    parameter_sensitivity: Path
    adversarial_scenarios: Path
    comparative_brief: Path
    llm_calls: Path
    run_manifest: Path
    validation: Path
    specs_dir: Path
    ledgers_dir: Path
    reports_dir: Path
    state_dir: Path

    def spec(self, sid: str) -> Path:        return self.specs_dir / f"{sid}.json"
    def ambiguities(self, sid: str) -> Path: return self.specs_dir / f"{sid}.ambiguities.json"
    def ledger_dir(self, sid: str) -> Path:  return self.ledgers_dir / sid
    def state(self, sid: str) -> Path:       return self.state_dir / f"{sid}.json"
    def report(self, sid: str) -> Path:      return self.reports_dir / f"{sid}.md"


def paths_for(root: Path, artifacts_subdir: str = "artifacts",
              strategies_subdir: str = "strategies") -> Paths:
    root = Path(root).resolve()
    art = root / artifacts_subdir
    return Paths(
        root=root,
        artifacts=art,
        strategies_input=root / strategies_subdir,
        strategies_json=art / "strategies.json",
        data_manifest=art / "data_manifest.json",
        metrics_json=art / "metrics.json",
        critiques_json=art / "critiques.json",
        walk_forward=art / "walk_forward.json",
        parameter_sensitivity=art / "parameter_sensitivity.json",
        adversarial_scenarios=art / "adversarial_scenarios.json",
        comparative_brief=art / "comparative_brief.md",
        llm_calls=art / "llm_calls.json",
        run_manifest=art / "run_manifest.json",
        validation=art / "validation.json",
        specs_dir=art / "specs",
        ledgers_dir=art / "ledgers",
        reports_dir=art / "reports",
        state_dir=art / "state",
    )
