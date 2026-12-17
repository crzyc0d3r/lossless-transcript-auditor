"""Practical offline use cases for lossless-transcript-auditor."""

from __future__ import annotations

from typing import Any

from . import (
    compliance_audit_pipeline,
    context_window_compaction,
    storage_integrity_verifier,
)
from ._validation import validate_int

USE_CASE_MODULES = (
    compliance_audit_pipeline,
    context_window_compaction,
    storage_integrity_verifier,
)


def list_use_cases() -> list[dict[str, str]]:
    """Return metadata describing all implemented practical use cases."""
    return [
        {
            "slug": mod.SLUG,
            "title": mod.TITLE,
            "summary": mod.SUMMARY,
            "module": f"use_cases/{mod.SLUG}.py",
        }
        for mod in USE_CASE_MODULES
    ]


def run_all_use_cases(*, seed: int = 42) -> dict[str, Any]:
    """Execute all practical use cases deterministically offline."""
    validate_int(seed, "seed")
    return {
        "use_cases": [mod.run_use_case(seed=seed) for mod in USE_CASE_MODULES],
    }


__all__ = [
    "USE_CASE_MODULES",
    "compliance_audit_pipeline",
    "context_window_compaction",
    "list_use_cases",
    "run_all_use_cases",
    "storage_integrity_verifier",
]
