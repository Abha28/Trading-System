"""Per-strategy markdown report generator."""
from __future__ import annotations

from typing import Any

from engine.io import read_json, write_text

from pipeline.paths import Paths


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if v != v:          # NaN
            return "n/a"
        return f"{v:.6f}"
    return str(v)


def render_strategy_md(
    sid: str, spec: dict[str, Any], metrics: dict[str, Any],
    critique: dict[str, Any], ambiguities: dict[str, Any],
    walk_forward: dict[str, Any] | None,
    sensitivity: dict[str, Any] | None,
    adversarial: dict[str, Any] | None,
) -> str:
    lines: list[str] = []
    a = lines.append

    a(f"# Strategy report: `{sid}`")
    a("")
    a(f"**Name:** {spec.get('name', '')}")
    a("")
    a(f"**Universe:** `{', '.join(spec.get('universe', []))}`   ")
    a(f"**Timeframe:** `{spec.get('timeframe', '')}`   ")
    a(f"**Window:** `{spec.get('start_date', '')}` .. `{spec.get('end_date', '')}`")
    a("")
    a("## Source (verbatim)")
    a("")
    a("> " + spec.get("description", "").replace("\n", "\n> "))
    a("")
    a("## Metrics")
    a("")
    a("| Metric | Value |")
    a("|---|---|")
    for k in ["total_return", "cagr", "annualised_volatility", "sharpe_ratio",
              "sortino_ratio", "max_drawdown", "max_drawdown_duration_bars",
              "calmar_ratio", "exposure", "n_bars", "n_trades", "win_rate",
              "profit_factor", "avg_trade_return", "avg_bars_held",
              "initial_equity", "final_equity"]:
        a(f"| `{k}` | {_fmt(metrics.get(k))} |")
    if "benchmark" in metrics:
        a("")
        a("**Benchmark-relative**")
        a("")
        a("| Metric | Value |")
        a("|---|---|")
        for k in ["beta", "alpha_annual", "benchmark_total_return", "excess_vs_benchmark"]:
            a(f"| `{k}` | {_fmt(metrics['benchmark'].get(k))} |")
    a("")
    a("## Ambiguities (assumptions made)")
    a("")
    for amb in ambiguities.get("ambiguities", []):
        a(f"- **{amb['id']}** — {amb['issue']}")
        a(f"    - *Quote:* “{amb['quote']}”")
        a(f"    - *Assumption:* {amb['assumption']}")
    a("")
    a("## Critique")
    a("")
    a(f"_Version: `{critique.get('critique_version', '')}`_  ")
    a("")
    a(critique.get("summary", ""))
    a("")
    a("### Findings")
    a("")
    for f in critique.get("findings", []):
        a(f"- **[{f['severity']}]** `{f['category']}` — {f['finding']}")
        a(f"    - *Implication:* {f['implication']}")
        a(f"    - *Suggested action:* {f['suggested_action']}")
    a("")
    a("### Recommendations")
    a("")
    for r in critique.get("recommendations", []):
        a(f"- {r}")
    a("")

    if walk_forward is not None:
        a("## Walk-forward")
        a("")
        agg = walk_forward.get("aggregate", {})
        a(f"- Folds: **{walk_forward.get('n_folds', 0)}**")
        a(f"- Mean test return: {_fmt(agg.get('mean_test_return'))}")
        a(f"- Mean test Sharpe: {_fmt(agg.get('mean_test_sharpe'))}")
        a(f"- Worst fold drawdown: {_fmt(agg.get('worst_fold_drawdown'))}")
        a("")

    if sensitivity is not None:
        a("## Parameter sensitivity")
        a("")
        s = sensitivity.get("summary", {})
        a(f"- Sweeps: **{s.get('n_sweeps', 0)}**")
        a(f"- Total-return range across sweeps: "
          f"[{_fmt(s.get('return_range', [None, None])[0])}, "
          f"{_fmt(s.get('return_range', [None, None])[1])}]")
        a(f"- Sharpe range across sweeps: "
          f"[{_fmt(s.get('sharpe_range', [None, None])[0])}, "
          f"{_fmt(s.get('sharpe_range', [None, None])[1])}]")
        a("")

    if adversarial is not None:
        a("## Adversarial scenarios")
        a("")
        a("| Scenario | Description | Total return | Sharpe | Max DD | Trades |")
        a("|---|---|---|---|---|---|")
        for sc in adversarial.get("scenarios", []):
            a(f"| `{sc['id']}` | {sc['description']} | "
              f"{_fmt(sc['total_return'])} | {_fmt(sc['sharpe'])} | "
              f"{_fmt(sc['max_drawdown'])} | {sc['n_trades']} |")
        a("")
    return "\n".join(lines) + "\n"


def render_all_strategies(paths: Paths) -> list[str]:
    strategies = read_json(paths.strategies_json)["strategies"]
    metrics_all = read_json(paths.metrics_json)["strategies"]
    critiques_all = read_json(paths.critiques_json)["strategies"]
    wf_all = read_json(paths.walk_forward)["strategies"] if paths.walk_forward.exists() else {}
    sens_all = read_json(paths.parameter_sensitivity)["strategies"] if paths.parameter_sensitivity.exists() else {}
    adv_all = read_json(paths.adversarial_scenarios)["strategies"] if paths.adversarial_scenarios.exists() else {}

    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    out: list[str] = []
    for entry in strategies:
        sid = entry["id"]
        spec = read_json(paths.spec(sid))
        amb = read_json(paths.ambiguities(sid))
        md = render_strategy_md(
            sid, spec, metrics_all[sid], critiques_all[sid], amb,
            wf_all.get(sid), sens_all.get(sid), adv_all.get(sid),
        )
        write_text(paths.report(sid), md)
        out.append(str(paths.report(sid)))
    return out
