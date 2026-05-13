"""Cross-stage invariants (Stage 11).

Reads every artifact, recomputes what can be recomputed, and diffs against
the stored values. Produces a validation report that passes the
`validation.schema.json` schema.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..io import read_json, read_text
from ..metrics import compute_metrics
from .schema import SchemaError, validate, validate_spec_extra


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def validate_run(artifacts_dir: Path, *, risk_free_annual: float = 0.0) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            checks.append({"name": name, "status": "pass"})
        except Exception as e:
            checks.append({"name": name, "status": "fail", "error": str(e)})

    # -- top-level artifact schemas --
    strategies_path = artifacts_dir / "strategies.json"
    data_manifest_path = artifacts_dir / "data_manifest.json"
    metrics_path = artifacts_dir / "metrics.json"
    critiques_path = artifacts_dir / "critiques.json"

    check("strategies_schema", lambda: validate(read_json(strategies_path), "strategies"))
    check("data_manifest_schema", lambda: validate(read_json(data_manifest_path), "data_manifest"))
    check("metrics_schema", lambda: validate(read_json(metrics_path), "metrics"))
    check("critiques_schema", lambda: validate(read_json(critiques_path), "critique"))

    strategies = read_json(strategies_path)
    metrics_all = read_json(metrics_path)["strategies"]

    # -- per-strategy invariants --
    for entry in strategies["strategies"]:
        sid = entry["id"]
        prefix = f"[{sid}]"
        spec_path = artifacts_dir / "specs" / f"{sid}.json"
        amb_path  = artifacts_dir / "specs" / f"{sid}.ambiguities.json"
        ledger_dir = artifacts_dir / "ledgers" / sid

        check(f"{prefix} spec_schema",
              lambda p=spec_path: (validate(read_json(p), "strategy_spec"),
                                   validate_spec_extra(read_json(p))))
        check(f"{prefix} ambiguities_schema",
              lambda p=amb_path: validate(read_json(p), "ambiguities"))

        # Description preserves source + hash matches
        def _source_checks(sid_=sid, entry_=entry, spec_path_=spec_path, amb_path_=amb_path) -> None:
            informal = entry_["text"]
            want_hash = hashlib.sha256(informal.encode("utf-8")).hexdigest()
            spec = read_json(spec_path_)
            amb = read_json(amb_path_)
            _require(spec["description"] == informal,
                     f"{sid_}: spec.description != source text")
            _require(amb["source_text_sha256"] == want_hash,
                     f"{sid_}: ambiguities.source_text_sha256 mismatch")
            _require(len(amb["ambiguities"]) >= 3,
                     f"{sid_}: <3 ambiguities")
            missing = [a["id"] for a in amb["ambiguities"]
                       if (a["quote"].rstrip(".") not in informal and a["quote"] not in informal)]
            _require(not missing, f"{sid_}: ambiguity quotes not substrings: {missing}")
        check(f"{prefix} source_preservation", _source_checks)

        # Ledger alignment
        def _ledger_checks(sid_=sid, ld=ledger_dir) -> None:
            prices = pd.read_csv(ld / "prices.csv", parse_dates=["Date"], index_col="Date")
            equity = pd.read_csv(ld / "equity.csv", parse_dates=["Date"], index_col="Date")
            positions = pd.read_csv(ld / "positions.csv", parse_dates=["Date"], index_col="Date")
            _require(len(equity) == len(prices),
                     f"{sid_}: equity length {len(equity)} != prices {len(prices)}")
            _require(len(positions) == len(prices),
                     f"{sid_}: positions length {len(positions)} != prices {len(prices)}")
            _require(not equity["equity"].isna().any(), f"{sid_}: equity has NaNs")
            _require(bool((equity["equity"] > 0).all()), f"{sid_}: equity has non-positive values")
        check(f"{prefix} ledger_alignment", _ledger_checks)

        # Metrics recomputability
        def _metrics_recompute(sid_=sid, ld=ledger_dir, stored_=metrics_all.get(sid)) -> None:
            _require(stored_ is not None, f"{sid_}: missing metrics entry")
            equity = pd.read_csv(ld / "equity.csv", parse_dates=["Date"], index_col="Date")["equity"]
            positions = pd.read_csv(ld / "positions.csv", parse_dates=["Date"], index_col="Date")["position"]
            trades = pd.read_csv(ld / "trades.csv") if (ld / "trades.csv").exists() else pd.DataFrame()
            bm_path = ld / "benchmark.csv"
            bm = pd.read_csv(bm_path, parse_dates=["Date"], index_col="Date")["Close"] if bm_path.exists() else None
            recomputed = compute_metrics(equity, trades, positions,
                                         benchmark_close=bm, risk_free_annual=risk_free_annual)
            mismatches: list[str] = []
            for k, v in recomputed.items():
                if k == "benchmark":
                    continue
                if k not in stored_:
                    mismatches.append(f"missing:{k}")
                    continue
                a, b = stored_[k], v
                if isinstance(b, float) and isinstance(a, float):
                    if not (np.isnan(a) and np.isnan(b)) \
                            and not np.isclose(a, b, rtol=0, atol=1e-8, equal_nan=True):
                        mismatches.append(f"{k}: stored={a} recomputed={b}")
                else:
                    if a != b:
                        mismatches.append(f"{k}: stored={a} recomputed={b}")
            _require(not mismatches, f"{sid_}: " + "; ".join(mismatches))
        check(f"{prefix} metrics_recomputable", _metrics_recompute)

    # -- cross-stage artifacts exist --
    # Note: run_manifest.json is produced by Stage 12, AFTER this validation,
    # so it is intentionally not required here.
    for name in ("walk_forward.json", "parameter_sensitivity.json",
                 "adversarial_scenarios.json", "comparative_brief.md",
                 "llm_calls.json"):
        check(f"artifact_exists:{name}",
              lambda p=artifacts_dir / name: _require(p.exists(), f"missing {p.name}"))

    n_fail = sum(1 for c in checks if c["status"] != "pass")
    return {
        "schema_version": "1.0.0",
        "passed": n_fail == 0,
        "n_checks": len(checks),
        "n_failures": n_fail,
        "checks": checks,
    }
