"""Stage 6 — LEDGERS_WRITTEN.

Persist the in-memory ledgers produced by Stage 5 to CSV and write a small
per-strategy ledger manifest for provenance.
"""
from __future__ import annotations

from typing import Any

from engine.io import sha256_file, write_json
from engine.validation import validate

from ..paths import Paths


def run(paths: Paths, backtests: dict[str, Any]) -> dict[str, Any]:
    manifests: dict[str, Any] = {}
    for sid, res in backtests.items():
        ld = paths.ledger_dir(sid)
        ld.mkdir(parents=True, exist_ok=True)

        # Keep prices.csv already on disk from Stage 2/5; write the rest.
        sig_p = ld / "signals.csv"
        pos_p = ld / "positions.csv"
        eq_p  = ld / "equity.csv"
        tr_p  = ld / "trades.csv"

        res["signals"].to_csv(sig_p, float_format="%.6f")
        res["positions"].to_csv(pos_p)
        res["equity"].to_csv(eq_p, float_format="%.6f")
        res["trades"].to_csv(tr_p, index=False, float_format="%.6f")

        manifest = {
            "schema_version": "1.0.0",
            "strategy_id": sid,
            "n_bars": int(res["equity"].shape[0]),
            "n_trades": int(res["trades"].shape[0]),
            "final_equity": float(res["equity"]["equity"].iloc[-1]),
            "signals_sha256":   sha256_file(sig_p),
            "positions_sha256": sha256_file(pos_p),
            "equity_sha256":    sha256_file(eq_p),
            "trades_sha256":    sha256_file(tr_p),
        }
        validate(manifest, "ledger")
        write_json(ld / "ledger_manifest.json", manifest)
        manifests[sid] = manifest
    return {"n_written": len(manifests), "manifests": manifests}
