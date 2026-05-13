"""Architectural invariants — evaluated by AST, not at runtime.

Enforces the hard layering rules stated in the README and module docstrings:

  engine/*   MUST NOT import from llm.* or pipeline.* or reporting.*
  llm/*      MUST NOT import from engine.backtest.*, engine.metrics.*,
                           engine.robustness.*, engine.data.*
             (llm may depend only on engine.io, engine.validation)

These rules make the LLM-vs-math boundary mechanically auditable.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]


def _iter_py(pkg: str) -> Iterable[Path]:
    for p in (ROOT / pkg).rglob("*.py"):
        # Skip __pycache__ if present
        if "__pycache__" in p.parts:
            continue
        yield p


def _imported_modules(py: Path) -> list[str]:
    try:
        tree = ast.parse(py.read_text(encoding="utf-8"))
    except Exception:
        return []
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.append(node.module)
    return mods


def test_engine_does_not_import_llm_or_pipeline_or_reporting():
    violations: list[str] = []
    for py in _iter_py("engine"):
        for m in _imported_modules(py):
            if m.startswith("llm") or m.startswith("pipeline") or m.startswith("reporting"):
                violations.append(f"{py.relative_to(ROOT)} -> {m}")
    assert not violations, f"engine/ imports forbidden layers: {violations}"


def test_llm_does_not_import_forbidden_engine_subpackages():
    forbidden_prefixes = (
        "engine.backtest", "engine.metrics", "engine.robustness", "engine.data",
    )
    violations: list[str] = []
    for py in _iter_py("llm"):
        for m in _imported_modules(py):
            for bad in forbidden_prefixes:
                if m == bad or m.startswith(bad + "."):
                    violations.append(f"{py.relative_to(ROOT)} -> {m}")
    assert not violations, f"llm/ imports forbidden engine subpackages: {violations}"


def test_reporting_does_not_import_llm():
    violations: list[str] = []
    for py in _iter_py("reporting"):
        for m in _imported_modules(py):
            if m.startswith("llm"):
                violations.append(f"{py.relative_to(ROOT)} -> {m}")
    assert not violations, f"reporting/ imports llm.*: {violations}"
