"""Stage 10 — REPORT_GENERATED.

Delegates to `reporting/` for deterministic markdown generation.
"""
from __future__ import annotations

from typing import Any

from reporting.comparative import render_comparative
from reporting.per_strategy import render_all_strategies

from ..paths import Paths


def run(paths: Paths) -> dict[str, Any]:
    per = render_all_strategies(paths)
    comp = render_comparative(paths)
    return {"per_strategy_reports": per, "comparative_brief": comp}
