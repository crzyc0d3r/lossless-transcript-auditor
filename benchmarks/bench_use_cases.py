"""Offline reproducible benchmark harness for practical use cases.

Measures real wall-clock latency via ``time.perf_counter()`` and isolated peak
Python heap memory via ``tracemalloc`` (kept strictly outside timed loops so
allocator hooks never distort latency measurements). Fixture generation and
database setup are executed once outside timed loops.

Usage:
    python -m benchmarks.bench_use_cases
    python -m benchmarks.bench_use_cases --runs 12 --seed 42 --json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import tracemalloc
from typing import Any, Callable, Optional, Sequence

from use_cases import (
    compliance_audit_pipeline,
    context_window_compaction,
    storage_integrity_verifier,
)
from use_cases._validation import validate_int


def _percentile(sorted_samples: Sequence[float], q: float) -> float:
    if not sorted_samples:
        raise ValueError("samples must not be empty")
    if len(sorted_samples) == 1:
        return float(sorted_samples[0])
    idx = (len(sorted_samples) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_samples[lo])
    frac = idx - lo
    return float(
        sorted_samples[lo] + frac * (sorted_samples[hi] - sorted_samples[lo])
    )


def _measure_callable(
    fn: Callable[[], Any],
    *,
    runs: int,
    warmup: int = 2,
    min_sample_ms: float = 0.5,
    max_batch: int = 200,
) -> tuple[dict[str, float], Any]:
    """Time ``fn`` across ``runs`` iterations and measure peak memory in isolation.

    Automatically batches ultra-fast callables (< ``min_sample_ms`` per call)
    within each timed sample and divides by batch size to avoid microsecond timer
    quantization jitter while measuring single-call peak memory via ``tracemalloc``.
    """
    pilot_ms = 0.0
    for _ in range(max(1, warmup)):
        t0 = time.perf_counter()
        fn()
        pilot_ms = (time.perf_counter() - t0) * 1000.0

    batch_size = 1
    if pilot_ms < min_sample_ms:
        est = max(pilot_ms, 1e-4)
        batch_size = max(1, min(max_batch, int(math.ceil(min_sample_ms / est))))

    samples_ms: list[float] = []
    last_result: Any = None
    for _ in range(runs):
        t0 = time.perf_counter()
        for _ in range(batch_size):
            last_result = fn()
        t1 = time.perf_counter()
        elapsed_ms = max(((t1 - t0) * 1000.0) / batch_size, 1e-6)
        samples_ms.append(elapsed_ms)

    sorted_ms = sorted(samples_ms)
    mean_ms = sum(sorted_ms) / len(sorted_ms)
    p50_ms = _percentile(sorted_ms, 0.50)
    p95_ms = max(p50_ms, _percentile(sorted_ms, 0.95))
    ops_per_sec = 1000.0 / mean_ms

    # Measure peak Python allocation in a separate isolated pass so tracemalloc
    # overhead never contaminates wall-clock latency percentiles.
    gc.collect()
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.reset_peak()
        base_current, _ = tracemalloc.get_traced_memory()
        fn()
        _, raw_peak = tracemalloc.get_traced_memory()
        peak_bytes = max(0, raw_peak - base_current)
    else:
        tracemalloc.start()
        try:
            fn()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

    peak_memory_kb = max(peak_bytes / 1024.0, 0.001)

    mean_r = max(round(mean_ms, 6), 1e-6)
    p50_r = max(round(p50_ms, 6), 1e-6)
    p95_r = max(p50_r, round(p95_ms, 6))
    stats: dict[str, Any] = {
        "mean_ms": mean_r,
        "p50_ms": p50_r,
        "p95_ms": p95_r,
        "ops_per_sec": round(ops_per_sec, 2),
        "peak_memory_kb": round(peak_memory_kb, 2),
        "inner_batch_size": batch_size,
    }
    return stats, last_result


def _bench_compliance_pipeline(*, runs: int, seed: int) -> dict[str, Any]:
    # Fixture generation and input normalization strictly outside timed loops
    sessions = compliance_audit_pipeline.generate_compliance_sessions(
        seed=seed, session_count=4, turns_per_session=10
    )
    normalized = compliance_audit_pipeline._normalize_sessions_input(sessions)

    core_stats, core_out = _measure_callable(
        lambda: compliance_audit_pipeline._execute_core_compliance_pipeline(
            normalized, compact=True
        ),
        runs=runs,
    )
    base_stats, base_out = _measure_callable(
        lambda: compliance_audit_pipeline._execute_naive_slot_overwrite_baseline(
            normalized
        ),
        runs=runs,
    )

    # Sanity assertions verifying real measured work rather than no-ops
    if core_out["audit_pass_rate"] != 1.0 or core_out["forensic_query_recall"] != 1.0:
        raise RuntimeError(
            "Compliance benchmark sanity check failed: expected 1.0 audit_pass_rate and forensic_query_recall"
        )
    if core_out["historical_forensic_hits"] < core_out["marked_revisions_recorded"]:
        raise RuntimeError(
            "Compliance benchmark sanity check failed: historical original grep hits missing"
        )
    if (
        core_out["original_disclosure_preservation_rate"]
        <= base_out["original_disclosure_preservation_rate"]
    ):
        raise RuntimeError(
            "Compliance benchmark sanity check failed: core did not exceed baseline disclosure preservation"
        )

    overhead_ratio = round(core_stats["mean_ms"] / base_stats["mean_ms"], 3)
    return {
        "slug": compliance_audit_pipeline.SLUG,
        "runs": runs,
        **core_stats,
        "baseline": {
            "name": "naive_sqlite_slot_overwrite",
            **base_stats,
            "core_to_baseline_latency_ratio": overhead_ratio,
        },
        "quality_metrics": {
            "sessions_processed": core_out["sessions_processed"],
            "snapshots_ingested": core_out["snapshots_ingested"],
            "audit_pass_rate": core_out["audit_pass_rate"],
            "reconstructed_parity_rate": core_out["reconstructed_parity_rate"],
            "core_disclosure_preservation_rate": core_out[
                "original_disclosure_preservation_rate"
            ],
            "baseline_disclosure_preservation_rate": base_out[
                "original_disclosure_preservation_rate"
            ],
            "core_lost_originals": core_out["lost_original_disclosures"],
            "baseline_lost_originals": base_out["lost_original_disclosures"],
            "marked_revisions_recorded": core_out["marked_revisions_recorded"],
            "replay_events_deduplicated": core_out["replay_events_deduplicated"],
            "baseline_redundant_jitter_writes": base_out["redundant_jitter_writes"],
            "forensic_query_recall": core_out["forensic_query_recall"],
            "historical_forensic_hits": core_out["historical_forensic_hits"],
        },
    }


def _bench_context_compaction(*, runs: int, seed: int) -> dict[str, Any]:
    # Pre-generate and normalize workloads strictly outside timed loops
    workload = context_window_compaction.generate_incident_workload(
        seed=seed, total_turns=36, undo_turns=4
    )
    norm_workload = context_window_compaction._normalize_workload(workload)

    core_stats, core_out = _measure_callable(
        lambda: context_window_compaction._execute_core_compaction_pipeline(
            norm_workload,
            leaf_chunk_size=6,
            fanout=2,
            active_tail_keep=6,
            max_levels=4,
        ),
        runs=runs,
    )
    char_budget = max(1, core_out["compacted_context_chars"])
    slot_budget = max(1, core_out["context_item_count"])
    base_stats, base_out = _measure_callable(
        lambda: context_window_compaction._execute_sliding_window_baseline(
            norm_workload,
            context_slot_budget=slot_budget,
            char_budget=char_budget,
        ),
        runs=runs,
    )

    if core_out["audit_verdict"] != "PASS" or core_out["active_needle_recall"] != 1.0:
        raise RuntimeError(
            "Compaction benchmark sanity check failed: expected PASS and 100% needle recall"
        )
    if base_out["retained_messages"] <= 0 or base_out["retained_chars"] <= 0:
        raise RuntimeError(
            "Compaction benchmark sanity check failed: sliding-window baseline retained 0 messages"
        )
    if core_out["active_needle_recall"] <= base_out["active_needle_recall"]:
        raise RuntimeError(
            "Compaction benchmark sanity check failed: core did not beat sliding-window recall"
        )

    # Multi-scale latency profile across 18 / 36 / 54 turns with consistent undo_turns=4
    scale_runs = max(1, min(runs, 5))
    scaling_profiles: list[dict[str, Any]] = []
    for turns in (18, 36, 54):
        scale_workload = context_window_compaction._normalize_workload(
            context_window_compaction.generate_incident_workload(
                seed=seed, total_turns=turns, undo_turns=4
            )
        )
        s_stats, s_out = _measure_callable(
            lambda w=scale_workload: context_window_compaction._execute_core_compaction_pipeline(
                w,
                leaf_chunk_size=6,
                fanout=2,
                active_tail_keep=6,
                max_levels=4,
            ),
            runs=scale_runs,
        )
        scaling_profiles.append(
            {
                "turns": turns,
                "undo_turns": 4,
                "runs": scale_runs,
                "active_messages": s_out["active_occurrence_count"],
                "context_items": s_out["context_item_count"],
                "compression_ratio": s_out["compression_ratio"],
                "char_compression_ratio": s_out["char_compression_ratio"],
                "max_dag_level": s_out["max_dag_level"],
                "mean_ms": s_stats["mean_ms"],
                "p50_ms": s_stats["p50_ms"],
                "p95_ms": s_stats["p95_ms"],
                "ops_per_sec": s_stats["ops_per_sec"],
                "peak_memory_kb": s_stats["peak_memory_kb"],
            }
        )

    return {
        "slug": context_window_compaction.SLUG,
        "runs": runs,
        **core_stats,
        "baseline": {
            "name": "equal_char_sliding_window",
            **base_stats,
            "core_to_baseline_latency_ratio": round(
                core_stats["mean_ms"] / base_stats["mean_ms"], 3
            ),
        },
        "scaling_profiles": scaling_profiles,
        "quality_metrics": {
            "active_occurrence_count": core_out["active_occurrence_count"],
            "context_item_count": core_out["context_item_count"],
            "compression_ratio": core_out["compression_ratio"],
            "raw_active_chars": core_out["raw_active_chars"],
            "compacted_context_chars": core_out["compacted_context_chars"],
            "char_compression_ratio": core_out["char_compression_ratio"],
            "max_dag_level": core_out["max_dag_level"],
            "surviving_mid_summaries_after_undo": core_out[
                "surviving_mid_summaries_after_undo"
            ],
            "invalidated_mid_summaries_after_undo": core_out[
                "invalidated_mid_summaries_after_undo"
            ],
            "core_needle_recall": core_out["active_needle_recall"],
            "baseline_needle_recall": base_out["active_needle_recall"],
            "core_verbatim_recovery_ratio": core_out["verbatim_recovery_ratio"],
            "baseline_verbatim_recovery_ratio": base_out["verbatim_recovery_ratio"],
            "baseline_retained_messages": base_out["retained_messages"],
            "baseline_retained_chars": base_out["retained_chars"],
            "dead_end_active_leaks": core_out["dead_end_active_leaks"],
            "dead_end_history_recall": core_out["dead_end_history_recall"],
        },
    }


def _bench_storage_integrity(*, runs: int, seed: int) -> dict[str, Any]:
    # Build and populate the entire multi-session SQLite fleet strictly OUTSIDE timed loops
    scenarios = storage_integrity_verifier.build_fleet_scenarios(
        seed=seed, healthy_sessions=3, turns_per_session=10
    )

    with storage_integrity_verifier.prepare_fleet_stores(scenarios) as prepared:
        core_stats, core_out = _measure_callable(
            lambda: storage_integrity_verifier.audit_prepared_fleet(prepared),
            runs=runs,
        )
        base_stats, base_out = _measure_callable(
            lambda: storage_integrity_verifier.naive_audit_prepared_fleet(prepared),
            runs=runs,
        )

    if (
        core_out["fault_detection_recall"] != 1.0
        or core_out["false_positive_rate"] != 0.0
        or core_out["exact_code_localization_rate"] != 1.0
    ):
        raise RuntimeError(
            "Storage integrity benchmark sanity check failed: expected 1.0 recall, 1.0 localization, 0.0 FPR"
        )
    if core_out["fault_detection_recall"] <= base_out["fault_detection_recall"]:
        raise RuntimeError(
            "Storage integrity benchmark sanity check failed: core did not beat row-count baseline recall"
        )

    return {
        "slug": storage_integrity_verifier.SLUG,
        "runs": runs,
        **core_stats,
        "baseline": {
            "name": "naive_row_count_role_check",
            **base_stats,
            "core_to_baseline_latency_ratio": round(
                core_stats["mean_ms"] / base_stats["mean_ms"], 3
            ),
        },
        "quality_metrics": {
            "sessions_audited": core_out["sessions_audited"],
            "healthy_sessions": core_out["healthy_sessions"],
            "faulty_sessions": core_out["faulty_sessions"],
            "core_fault_detection_precision": core_out["fault_detection_precision"],
            "core_fault_detection_recall": core_out["fault_detection_recall"],
            "core_fault_detection_f1": core_out["fault_detection_f1"],
            "core_false_positive_rate": core_out["false_positive_rate"],
            "core_exact_code_localization_rate": core_out[
                "exact_code_localization_rate"
            ],
            "baseline_fault_detection_recall": base_out["fault_detection_recall"],
            "baseline_false_negatives": base_out["false_negatives"],
            "detection_recall_gain": round(
                core_out["fault_detection_recall"] - base_out["fault_detection_recall"],
                6,
            ),
        },
    }


def run_benchmarks(*, runs: int = 12, seed: int = 42) -> dict[str, Any]:
    """Run all practical use-case benchmarks and return structured metrics."""
    validate_int(runs, "runs", min_value=1, max_value=200)
    validate_int(seed, "seed")

    entries = [
        _bench_compliance_pipeline(runs=runs, seed=seed),
        _bench_context_compaction(runs=runs, seed=seed),
        _bench_storage_integrity(runs=runs, seed=seed),
    ]
    return {
        "seed": seed,
        "runs": runs,
        "benchmarks": entries,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Offline benchmark suite for lossless-transcript-auditor practical use cases.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=12,
        help="Number of timed iterations per benchmark (default: 12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic workload seed (default: 42).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit benchmark measurements as strict ASCII JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.runs < 1 or args.runs > 200:
        parser.error("--runs must be between 1 and 200")

    payload = run_benchmarks(runs=args.runs, seed=args.seed)

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print(
            f"=== Offline Benchmarks (runs={payload['runs']}, seed={payload['seed']}) ==="
        )
        header = (
            f"{'Use Case':<28} {'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} "
            f"{'Ops/s':>9} {'PeakKB':>9} {'Base(ms)':>9}"
        )
        print(header)
        print("-" * len(header))
        for b in payload["benchmarks"]:
            base_ms = b["baseline"]["mean_ms"]
            print(
                f"{b['slug']:<28} {b['mean_ms']:>9.2f} {b['p50_ms']:>9.2f} "
                f"{b['p95_ms']:>9.2f} {b['ops_per_sec']:>9.1f} "
                f"{b['peak_memory_kb']:>9.1f} {base_ms:>9.2f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
