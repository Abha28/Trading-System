"""Comparative brief across all strategies."""
from __future__ import annotations

from typing import Any

from engine.io import read_json, write_text

from pipeline.paths import Paths


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if v != v:
            return "n/a"
        return f"{v:.4f}"
    return str(v)


def render_comparative(paths: Paths) -> str:
    strategies = read_json(paths.strategies_json)["strategies"]
    metrics = read_json(paths.metrics_json)["strategies"]
    critiques = read_json(paths.critiques_json)["strategies"]

    cols = ["total_return", "cagr", "sharpe_ratio", "sortino_ratio",
            "max_drawdown", "calmar_ratio", "exposure", "n_trades"]

    lines: list[str] = []
    a = lines.append
    a("# Comparative brief")
    a("")
    a(f"Strategies evaluated: **{len(strategies)}**")
    a("")
    a("## Headline metrics")
    a("")
    a("| Strategy | " + " | ".join(f"`{c}`" for c in cols) + " |")
    a("|" + "|".join(["---"] * (len(cols) + 1)) + "|")
    for entry in strategies:
        sid = entry["id"]
        m = metrics.get(sid, {})
        row = [f"`{sid}`"] + [_fmt(m.get(c)) for c in cols]
        a("| " + " | ".join(row) + " |")
    a("")
    a("## Critique summaries")
    a("")
    for entry in strategies:
        sid = entry["id"]
        c = critiques.get(sid, {})
        a(f"### `{sid}` — {c.get('critique_version', '')}")
        a("")
        a(c.get("summary", ""))
        findings = c.get("findings", [])
        sev = {"high": 0, "medium": 0, "low": 0}
        for f in findings:
            sev[f.get("severity", "low")] = sev.get(f.get("severity", "low"), 0) + 1
        a("")
        a(f"_Findings: {sev['high']} high, {sev['medium']} medium, {sev['low']} low._")
        a("")
    md = "\n".join(lines) + "\n"
    write_text(paths.comparative_brief, md)
    return str(paths.comparative_brief)
