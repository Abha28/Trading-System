"""CLI entrypoint for `python -m pipeline`.

Commands:
  all              run stages 1..12
  stage <N>        run stages 1..N
  clean            remove artifacts/ and data_cache/
  check            run stage 11 only (assumes 1..10 complete)
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .config import load_config
from .runner import run_pipeline
from .state import Stage


def _load_dotenv(root: Path) -> None:
    """Minimal .env loader. Silent if file missing."""
    p = root / ".env"
    if not p.exists():
        return
    import os
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip(); v = v.strip()
        if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
            v = v[1:-1]
        if k and k not in os.environ:
            os.environ[k] = v


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pipeline",
                                description="Staged AI + deterministic trading strategy evaluator.")
    p.add_argument("--root", default=Path.cwd(), type=Path,
                   help="Repository root (default: CWD).")
    p.add_argument("--provider", choices=["auto", "groq", "heuristic"],
                   default=None,
                   help="Override LLM provider. Default: value from configs/pipeline.json.")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("all", help="Run stages 1..12.")
    sp = sub.add_parser("stage", help="Run stages 1..N.")
    sp.add_argument("n", type=int, help="Final stage number (1..12).")
    sub.add_parser("clean", help="Remove artifacts/ and data_cache/.")
    sub.add_parser("check", help="Run stage 11 only (cross-stage invariants).")
    sub.add_parser("show-graph", help="Print stage -> artifact DAG.")
    return p


def _cmd_clean(root: Path) -> int:
    for name in ("artifacts", "data_cache"):
        p = root / name
        if p.exists():
            shutil.rmtree(p)
            print(f"[clean] removed {p}")
    return 0


def _cmd_graph() -> int:
    dag = [
        ("01 STRATEGIES_LOADED",              ["strategies.json"]),
        ("02 DATA_FETCHED_OR_SIMULATED",      ["data_manifest.json", "ledgers/<sid>/prices.csv"]),
        ("03 STRATEGIES_FORMALISED [LLM]",    ["specs/<sid>.json", "specs/<sid>.ambiguities.json",
                                               "llm_calls.json"]),
        ("04 SPECS_VALIDATED",                ["(validates in place)"]),
        ("05 BACKTESTS_EXECUTED",             ["(in-memory)"]),
        ("06 LEDGERS_WRITTEN",                ["ledgers/<sid>/{signals,positions,equity,trades}.csv",
                                               "ledgers/<sid>/ledger_manifest.json"]),
        ("07 METRICS_COMPUTED",               ["metrics.json"]),
        ("08 STRATEGIES_CRITIQUED [LLM]",     ["critiques.json", "llm_calls.json"]),
        ("09 OPTIONAL_ROBUSTNESS_TESTS_COMPLETE",
                                              ["walk_forward.json", "parameter_sensitivity.json",
                                               "adversarial_scenarios.json"]),
        ("10 REPORT_GENERATED",               ["reports/<sid>.md", "comparative_brief.md"]),
        ("11 VALIDATION_COMPLETE",            ["validation.json"]),
        ("12 RESULTS_FINALISED",              ["run_manifest.json"]),
    ]
    for name, outs in dag:
        print(name)
        for o in outs:
            print(f"    -> {o}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv or sys.argv[1:])
    root = Path(args.root).resolve()
    _load_dotenv(root)

    if args.command == "clean":
        return _cmd_clean(root)
    if args.command == "show-graph":
        return _cmd_graph()

    cfg = load_config(root / "configs" / "pipeline.json")

    if args.command == "all":
        up_to = Stage.RESULTS_FINALISED
    elif args.command == "check":
        up_to = Stage.VALIDATION_COMPLETE
    elif args.command == "stage":
        if args.n < 1 or args.n > 12:
            print("stage must be in 1..12", file=sys.stderr)
            return 2
        up_to = Stage(args.n)
    else:
        print(f"unknown command: {args.command}", file=sys.stderr)
        return 2

    try:
        out = run_pipeline(root=root, config=cfg, provider=args.provider, up_to=up_to)
        print(f"[pipeline] provider={out['llm_provider']} model={out['llm_model']} "
              f"up_to={up_to.name}")
        return 0
    except Exception as e:
        print(f"[pipeline] FAIL: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
