"""CLI entrypoint.

Usage:
  python run_pipeline.py --input strategies/sma_crossover.txt
  python run_pipeline.py --input strategies/ --all
  python run_pipeline.py --input strategies/rsi_mean_reversion.txt --provider heuristic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.env import load_dotenv
from src.llm import get_client
from src.pipeline import run_from_file

# Auto-load .env at import time (no-op if file is absent).
load_dotenv(Path(__file__).resolve().parent / ".env")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the staged trading strategy pipeline.")
    p.add_argument("--input", required=True, type=Path,
                   help="Path to informal strategy .txt or a directory of .txt files.")
    p.add_argument("--out", default=Path("artifacts"), type=Path,
                   help="Root directory for artifacts.")
    p.add_argument("--provider", choices=["auto", "groq", "heuristic"], default="auto",
                   help="LLM provider. 'auto' uses Groq if GROQ_API_KEY is set, "
                        "otherwise falls back to the deterministic heuristic.")
    p.add_argument("--risk-free", type=float, default=0.0,
                   help="Annual risk-free rate for Sharpe/Sortino.")
    p.add_argument("--all", action="store_true",
                   help="If --input is a directory, process every .txt file in it.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv or sys.argv[1:])
    client = get_client(args.provider)
    print(f"[pipeline] provider={client.provider} model={client.model}")

    paths: list[Path]
    if args.input.is_dir():
        if not args.all:
            print("Input is a directory; pass --all to process all .txt files.", file=sys.stderr)
            return 2
        paths = sorted(args.input.glob("*.txt"))
    else:
        paths = [args.input]

    if not paths:
        print("No strategy files found.", file=sys.stderr)
        return 2

    failures = 0
    for p in paths:
        print(f"[pipeline] running {p}")
        try:
            mfst = run_from_file(p, args.out, client=client, risk_free_annual=args.risk_free)
            sid = mfst["strategy_id"]
            print(f"[pipeline]   -> OK ({args.out / sid})")
        except Exception as e:
            failures += 1
            print(f"[pipeline]   -> FAIL: {type(e).__name__}: {e}", file=sys.stderr)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
