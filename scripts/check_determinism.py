"""Run the pipeline twice for each bundled strategy and compare artifact
hashes. Fails loudly if any non-timestamp artifact differs.

Usage: python scripts/check_determinism.py
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm import HeuristicClient  # noqa: E402
from src.pipeline import run_from_file  # noqa: E402


TRACKED = [
    "spec.json",
    "ambiguities.json",
    "prices.csv",
    "benchmark.csv",
    "signals.csv",
    "positions.csv",
    "equity.csv",
    "trades.csv",
    "metrics.json",
    "critique.json",
    "validation.json",
    "stage1_manifest.json",
    "stage2_manifest.json",
    "stage3_manifest.json",
    "stage4_manifest.json",
    "stage5_manifest.json",
    "stage6_manifest.json",
]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _hashes(d: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in TRACKED:
        p = d / name
        if p.exists():
            out[name] = _sha256(p)
    return out


def main() -> int:
    out_a = ROOT / "artifacts_det_a"
    out_b = ROOT / "artifacts_det_b"
    if out_a.exists():
        shutil.rmtree(out_a)
    if out_b.exists():
        shutil.rmtree(out_b)

    strategies = sorted((ROOT / "strategies").glob("*.txt"))
    if not strategies:
        print("no strategies found", file=sys.stderr)
        return 2

    failures = 0
    for s in strategies:
        run_from_file(s, out_a, client=HeuristicClient())
        run_from_file(s, out_b, client=HeuristicClient())
        sid = s.stem
        ha = _hashes(out_a / sid)
        hb = _hashes(out_b / sid)
        diffs = {k: (ha.get(k), hb.get(k)) for k in set(ha) | set(hb) if ha.get(k) != hb.get(k)}
        if diffs:
            failures += 1
            print(f"[FAIL] {sid} non-deterministic artifacts:")
            for k, (a, b) in diffs.items():
                print(f"       {k}: A={a[:12] if a else None}  B={b[:12] if b else None}")
        else:
            print(f"[ OK ] {sid} ({len(ha)} tracked artifacts byte-identical)")

    shutil.rmtree(out_a)
    shutil.rmtree(out_b)

    if failures:
        print(f"\n{failures} strategy(ies) failed determinism check.", file=sys.stderr)
        return 1
    print("\nAll strategies deterministic.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
