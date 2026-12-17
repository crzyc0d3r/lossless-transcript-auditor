"""Comprehensive unit tests for practical use cases, benchmarks, and edge cases."""

from __future__ import annotations

import copy
import io
import json
import math
import os
import subprocess
import sys
from types import MappingProxyType
import unittest
from unittest import mock

from benchmarks import bench_use_cases
from lossless_auditor import (
    ConflictMark,
    DeterministicExtractiveSummarizer,
    DiscrepancyCode,
    HostMessage,
    OccurrenceStore,
    OriginKind,
    compute_raw_sha256,
)
from lossless_auditor.contract import (
    timestamps_equal,
    timestamps_strictly_advanced,
)
from use_cases import (
    compliance_audit_pipeline,
    context_window_compaction,
    list_use_cases,
    run_all_use_cases,
    storage_integrity_verifier,
)
from use_cases.__main__ import main as use_cases_main


def _clean_offline_env(hashseed: str) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ):
        env.pop(key, None)
    env["PYTHONHASHSEED"] = hashseed
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


class TestCoreEdgeCaseRegressions(unittest.TestCase):
    """Regression tests for core contract timestamp parsing and compaction bounds."""

    def test_non_finite_numeric_timestamps_never_advance(self) -> None:
        self.assertFalse(timestamps_strictly_advanced("100.0", "inf"))
        self.assertFalse(timestamps_strictly_advanced("100.0", "+inf"))
        self.assertFalse(timestamps_strictly_advanced("100.0", "nan"))
        self.assertFalse(timestamps_strictly_advanced("-inf", "100.0"))
        self.assertFalse(timestamps_equal("inf", "+inf"))
        self.assertTrue(timestamps_strictly_advanced("100.0", "101.5"))

    def test_compact_session_rejects_non_positive_max_levels(self) -> None:
        with OccurrenceStore(
            ":memory:", summarizer=DeterministicExtractiveSummarizer()
        ) as store:
            store.ingest_turn(
                "s_bounds",
                [HostMessage(role="user", content="ping")],
            )
            with self.assertRaises(ValueError):
                store.compact_session("s_bounds", max_levels=0)
            with self.assertRaises(ValueError):
                store.compact_session("s_bounds", max_levels=-2)


class TestComplianceAuditPipeline(unittest.TestCase):
    """Quantitative and invariant tests for Use Case 1 (compliance_audit_pipeline)."""

    def test_end_to_end_conflict_preservation_and_baseline_differentiation(self) -> None:
        out = compliance_audit_pipeline.run_use_case(
            seed=42, session_count=4, turns_per_session=10
        )
        self.assertEqual(out["slug"], "compliance_audit_pipeline")
        metrics = out["metrics"]
        core = out["result"]["core_pipeline"]
        baseline = out["result"]["naive_baseline"]

        self.assertEqual(metrics["sessions_processed"], 4)
        self.assertEqual(metrics["snapshots_ingested"], 68)
        self.assertEqual(metrics["audit_pass_rate"], 1.0)
        self.assertEqual(metrics["reconstructed_parity_rate"], 1.0)
        self.assertEqual(metrics["original_disclosure_preservation_rate"], 1.0)
        self.assertEqual(metrics["baseline_disclosure_preservation_rate"], 0.0)
        self.assertEqual(metrics["disclosure_preservation_gain"], 1.0)
        self.assertEqual(metrics["lost_original_disclosures"], 0)
        self.assertEqual(metrics["baseline_lost_original_disclosures"], 8)
        self.assertEqual(metrics["marked_revisions_recorded"], 8)
        self.assertEqual(metrics["joined_turns_reconciled"], 4)
        self.assertGreaterEqual(metrics["replay_events_deduplicated"], 500)
        self.assertGreaterEqual(metrics["baseline_redundant_jitter_writes"], 4)
        self.assertEqual(metrics["forensic_query_recall"], 1.0)
        self.assertEqual(metrics["historical_forensic_hits"], 8)

        # Verify cryptographic SHA-256 commitments and conflict lineage on every session
        self.assertEqual(len(core["sessions"]), 4)
        for sess in core["sessions"]:
            self.assertEqual(sess["audit_verdict"], "PASS")
            self.assertEqual(sess["active_coverage_ratio"], 1.0)
            self.assertTrue(sess["reconstructed_match"])
            self.assertGreaterEqual(sess["replay_noop_callbacks"], 3)
            self.assertEqual(sess["joined_turns_recorded"], 1)
            self.assertEqual(sess["pre_join_chunks_preserved"], 2)
            self.assertEqual(sess["historical_forensic_hits"], 2)
            self.assertTrue(sess["compaction"]["compacted"])
            self.assertGreaterEqual(sess["compaction"]["max_dag_level"], 2)
            self.assertEqual(len(sess["conflicts"]), 2)

            for pair in sess["conflicts"]:
                self.assertEqual(pair["conflict_mark"], ConflictMark.DOUBT_MARKED_COPY)
                self.assertEqual(pair["origin_kind"], OriginKind.MARKED_REVISION)
                self.assertEqual(pair["revision_number"], 2)
                self.assertTrue(pair["original_preserved"])
                self.assertNotEqual(pair["original_content"], pair["revised_content"])
                self.assertNotEqual(pair["original_sha256"], pair["revision_sha256"])
                self.assertEqual(
                    pair["original_sha256"],
                    compute_raw_sha256("assistant", pair["original_content"]),
                )
                self.assertEqual(
                    pair["revision_sha256"],
                    compute_raw_sha256("assistant", pair["revised_content"]),
                )

        # Verify baseline executed honestly (final active alignment holds, but originals lost)
        self.assertEqual(baseline["active_alignment_rate"], 1.0)
        self.assertEqual(baseline["conflict_marks_recorded"], 0)
        self.assertGreaterEqual(baseline["in_place_overwrites"], 8)
        self.assertEqual(baseline["lost_original_disclosures"], 8)

    def test_custom_sessions_with_generator_and_empty_rollback_snapshot(self) -> None:
        custom = [
            {
                "session_id": "custom_claim_1",
                "domain_context": MappingProxyType(
                    {"jurisdiction": "US-TX", "tags": ("audit", "wire")}
                ),
                "snapshots": [
                    [
                        HostMessage(
                            role="user",
                            content="Quote wire fee.",
                            host_id="u1",
                            timestamp="2026-06-01T10:00:00Z",
                            metadata={"nested": {"tier": 1}, "flags": ["live"]},
                        ),
                        HostMessage(
                            role="assistant",
                            content="Fee is $0.00.",
                            host_id="a1",
                            timestamp="2026-06-01T10:01:00Z",
                        ),
                    ],
                    [
                        HostMessage(
                            role="user",
                            content="Quote wire fee.",
                            host_id="u1",
                            timestamp="2026-06-01T10:00:00Z",
                            metadata={"nested": {"tier": 1}, "flags": ["live"]},
                        ),
                        HostMessage(
                            role="assistant",
                            content="Fee is $25.00.",
                            host_id="a1",
                            timestamp=None,
                        ),
                    ],
                ],
                "expected_originals": ["Fee is $0.00."],
                "forensic_queries": ["$0.00", "$25.00"],
            },
            {
                "session_id": "custom_empty_tail",
                "snapshots": [
                    [{"role": "user", "content": "Draft message", "host_id": "d1"}],
                    [],
                ],
                "expected_originals": [],
                "forensic_queries": [],
            },
        ]
        # Pass a one-shot generator to verify single materialization feeds both core & baseline
        gen = (item for item in custom)
        out = compliance_audit_pipeline.run_use_case(seed=7, sessions=gen)
        self.assertEqual(out["metrics"]["sessions_processed"], 2)
        self.assertEqual(out["metrics"]["audit_pass_rate"], 1.0)
        self.assertEqual(out["metrics"]["original_disclosure_preservation_rate"], 1.0)
        self.assertEqual(out["metrics"]["baseline_disclosure_preservation_rate"], 0.0)
        self.assertEqual(out["metrics"]["forensic_query_recall"], 1.0)
        self.assertEqual(out["metrics"]["historical_forensic_hits"], 1)
        self.assertEqual(out["result"]["naive_baseline"]["sessions_processed"], 2)

    def test_custom_session_omitting_expected_originals_scores_symmetrically(self) -> None:
        custom_no_expected = [
            {
                "session_id": "custom_no_exp_1",
                "snapshots": [
                    [
                        {"role": "user", "content": "Confirm APR.", "host_id": "u1"},
                        {"role": "assistant", "content": "APR is 0.00%.", "host_id": "a1"},
                    ],
                    [
                        {"role": "user", "content": "Confirm APR.", "host_id": "u1"},
                        {"role": "assistant", "content": "APR is 5.25%.", "host_id": "a1"},
                    ],
                ],
                "forensic_queries": ["0.00%"],
            }
        ]
        out = compliance_audit_pipeline.run_use_case(seed=3, sessions=custom_no_expected)
        self.assertEqual(out["metrics"]["original_disclosure_preservation_rate"], 1.0)
        self.assertEqual(out["metrics"]["baseline_disclosure_preservation_rate"], 0.0)
        self.assertEqual(out["metrics"]["disclosure_preservation_gain"], 1.0)
        self.assertEqual(out["metrics"]["baseline_lost_original_disclosures"], 1)
        self.assertEqual(out["metrics"]["forensic_query_recall"], 1.0)
        self.assertEqual(out["metrics"]["historical_forensic_hits"], 1)

    def test_custom_no_conflict_retry_and_join_sessions_score_symmetrically(self) -> None:
        no_conflict_sessions = [
            {
                "session_id": "retry_only_no_expected",
                "snapshots": [
                    [
                        {
                            "role": "user",
                            "content": "Check status.",
                            "host_id": "u1",
                            "timestamp": "2026-06-01T00:00:00Z",
                        },
                        {
                            "role": "assistant",
                            "content": "Initial draft.",
                            "host_id": "a1_b1",
                            "timestamp": "2026-06-01T00:01:00Z",
                        },
                    ],
                    [
                        {
                            "role": "user",
                            "content": "Check status.",
                            "host_id": "u1",
                            "timestamp": "2026-06-01T00:00:00Z",
                        },
                        {
                            "role": "assistant",
                            "content": "Retried branch reply.",
                            "host_id": "a1_b2",
                            "timestamp": "2026-06-01T00:05:00Z",
                        },
                    ],
                ],
            },
            {
                "session_id": "join_only_no_expected",
                "snapshots": [
                    [
                        {"role": "assistant", "content": "Part A.", "host_id": "j1"},
                        {"role": "assistant", "content": "Part B.", "host_id": "j2"},
                    ],
                    [
                        {
                            "role": "assistant",
                            "content": "Part A.\nPart B.",
                            "host_id": "j_merged",
                        }
                    ],
                ],
            },
        ]
        out = compliance_audit_pipeline.run_use_case(
            seed=4, sessions=no_conflict_sessions
        )
        self.assertEqual(out["metrics"]["marked_revisions_recorded"], 0)
        self.assertEqual(out["metrics"]["original_disclosure_preservation_rate"], 1.0)
        self.assertEqual(out["metrics"]["baseline_disclosure_preservation_rate"], 1.0)
        self.assertEqual(out["metrics"]["disclosure_preservation_gain"], 0.0)
        self.assertEqual(out["metrics"]["baseline_lost_original_disclosures"], 0)


class TestContextWindowCompaction(unittest.TestCase):
    """Quantitative and invariant tests for Use Case 2 (context_window_compaction)."""

    def test_end_to_end_compaction_selective_undo_and_lossless_recall(self) -> None:
        out = context_window_compaction.run_use_case(
            seed=42, total_turns=36, undo_turns=4
        )
        self.assertEqual(out["slug"], "context_window_compaction")
        metrics = out["metrics"]
        core = out["result"]["core_dag_compaction"]
        baseline = out["result"]["sliding_window_baseline"]

        self.assertEqual(metrics["active_occurrence_count"], 72)
        self.assertLess(metrics["context_item_count"], 16)
        self.assertGreaterEqual(metrics["compression_ratio"], 4.5)
        self.assertGreater(metrics["char_compression_ratio"], 2.0)
        self.assertGreaterEqual(metrics["max_dag_level"], 3)
        self.assertEqual(core["mid_summaries_created"], 8)
        self.assertEqual(metrics["surviving_mid_summaries_after_undo"], 7)
        self.assertEqual(metrics["invalidated_mid_summaries_after_undo"], 1)
        self.assertEqual(metrics["active_needle_recall"], 1.0)
        self.assertLess(metrics["baseline_needle_recall"], 0.35)
        self.assertGreaterEqual(metrics["needle_recall_gain"], 0.65)
        self.assertEqual(metrics["verbatim_recovery_ratio"], 1.0)
        self.assertLess(metrics["baseline_verbatim_recovery_ratio"], 0.55)
        self.assertEqual(metrics["dead_end_active_leaks"], 0)
        self.assertEqual(metrics["dead_end_history_recall"], 1.0)
        self.assertTrue(metrics["audit_passed"])

        # Confirm every needle was verified via lcm_expand / reconstruction and early DAG summaries indexed hits
        self.assertEqual(core["rolled_back_rows_preserved"], 8)
        self.assertEqual(core["joined_superseded_rows_preserved"], 3)
        self.assertGreaterEqual(core["summary_indexed_needle_count"], 1)
        self.assertEqual(core["lcm_expand_verified_count"], len(core["needle_reports"]))
        self.assertTrue(all(r["found"] and r["lcm_expand_verified"] for r in core["needle_reports"]))

        # Baseline used equal character budget matching compacted DAG context size
        # and genuinely filled its budget (positive lower bounds prevent empty-baseline regressions)
        self.assertEqual(baseline["budget_mode"], "equal_char")
        self.assertEqual(baseline["char_budget"], core["compacted_context_chars"])
        self.assertEqual(baseline["retained_messages"], 31)
        self.assertGreater(baseline["retained_messages"], core["context_item_count"])
        self.assertLessEqual(baseline["retained_chars"], core["compacted_context_chars"])
        self.assertGreater(
            baseline["retained_chars"], core["compacted_context_chars"] - 200
        )
        self.assertGreater(metrics["baseline_needle_recall"], 0.0)
        self.assertAlmostEqual(metrics["baseline_needle_recall"], 1.0 / 6.0, places=5)
        self.assertGreater(metrics["baseline_verbatim_recovery_ratio"], 0.35)
        self.assertEqual(
            baseline["dropped_messages"],
            core["active_occurrence_count"] - baseline["retained_messages"],
        )
        self.assertEqual(baseline["dead_end_history_recall"], 0.0)

    def test_run_sliding_window_baseline_char_and_slot_modes_directly(self) -> None:
        wl = context_window_compaction.generate_incident_workload(
            seed=42, total_turns=36, undo_turns=4
        )
        char_res = context_window_compaction.run_sliding_window_baseline(
            wl, char_budget=2112
        )
        self.assertEqual(char_res["budget_mode"], "equal_char")
        self.assertEqual(char_res["retained_messages"], 31)
        self.assertGreater(char_res["retained_chars"], 1900)
        self.assertLessEqual(char_res["retained_chars"], 2112)
        self.assertGreater(char_res["active_needle_recall"], 0.0)
        self.assertAlmostEqual(char_res["verbatim_recovery_ratio"], 31 / 72, places=5)

        slot_res = context_window_compaction.run_sliding_window_baseline(
            wl, context_slot_budget=9
        )
        self.assertEqual(slot_res["budget_mode"], "equal_slot")
        self.assertEqual(slot_res["retained_messages"], 9)
        self.assertGreater(slot_res["retained_chars"], 0)
        self.assertGreater(slot_res["active_needle_recall"], 0.0)
        self.assertAlmostEqual(slot_res["verbatim_recovery_ratio"], 9 / 72, places=5)

        with self.assertRaises(ValueError):
            context_window_compaction.run_sliding_window_baseline(wl)

    def test_undo_turns_one_preserves_dead_end_rollback_invariants(self) -> None:
        for turns in (16, 20, 36):
            out = context_window_compaction.run_use_case(
                seed=42, total_turns=turns, undo_turns=1
            )
            self.assertTrue(out["metrics"]["audit_passed"], f"failed for total_turns={turns}")
            self.assertEqual(
                out["metrics"]["dead_end_active_leaks"],
                0,
                f"dead_end leaked active for total_turns={turns}",
            )
            self.assertEqual(
                out["metrics"]["dead_end_history_recall"],
                1.0,
                f"dead_end missing from history for total_turns={turns}",
            )
            self.assertEqual(out["metrics"]["active_needle_recall"], 1.0)

    def test_large_custom_workload_exceeding_500_context_items_succeeds(self) -> None:
        msgs = [
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"event_{i:04d} payload" + (" NEEDLE_ALPHA" if i == 0 else ""),
                "host_id": f"lg_{i:04d}",
            }
            for i in range(1002)
        ]
        out = context_window_compaction.run_use_case(
            seed=1,
            workload={
                "session_id": "large_custom_501",
                "pre_compaction_snapshots": [msgs],
                "active_needles": ["NEEDLE_ALPHA"],
            },
            leaf_chunk_size=2,
            max_levels=1,
            active_tail_keep=0,
        )
        self.assertTrue(out["metrics"]["audit_passed"])
        self.assertEqual(out["metrics"]["context_item_count"], 501)
        self.assertEqual(out["metrics"]["active_needle_recall"], 1.0)

    def test_custom_workload_with_generator_fields(self) -> None:
        raw = context_window_compaction.generate_incident_workload(
            seed=11, total_turns=18, undo_turns=2
        )
        gen_workload = {
            "session_id": raw["session_id"],
            "incident_code": raw["incident_code"],
            "pre_compaction_snapshots": (s for s in raw["pre_compaction_snapshots"]),
            "post_undo_snapshots": (s for s in raw["post_undo_snapshots"]),
            "active_needles": (n for n in raw["active_needles"]),
            "dead_end_needles": (n for n in raw["dead_end_needles"]),
        }
        out = context_window_compaction.run_use_case(seed=11, workload=gen_workload)
        self.assertTrue(out["metrics"]["audit_passed"])
        self.assertEqual(out["metrics"]["active_needle_recall"], 1.0)
        self.assertGreater(
            out["metrics"]["active_needle_recall"],
            out["metrics"]["baseline_needle_recall"],
        )


class TestStorageIntegrityVerifier(unittest.TestCase):
    """Quantitative and invariant tests for Use Case 3 (storage_integrity_verifier)."""

    def test_end_to_end_fleet_audit_all_five_codes_and_baseline_blindspots(self) -> None:
        out = storage_integrity_verifier.run_use_case(
            seed=42, healthy_sessions=3, turns_per_session=10
        )
        self.assertEqual(out["slug"], "storage_integrity_verifier")
        metrics = out["metrics"]
        core = out["result"]["core_reconciliation_auditor"]
        baseline = out["result"]["naive_row_count_baseline"]

        self.assertEqual(metrics["sessions_audited"], 10)
        self.assertEqual(metrics["healthy_sessions"], 3)
        self.assertEqual(metrics["faulty_sessions"], 7)
        self.assertEqual(metrics["fault_detection_precision"], 1.0)
        self.assertEqual(metrics["fault_detection_recall"], 1.0)
        self.assertEqual(metrics["fault_detection_f1"], 1.0)
        self.assertEqual(metrics["false_positive_rate"], 0.0)
        self.assertEqual(metrics["exact_code_localization_rate"], 1.0)
        self.assertLess(metrics["baseline_detection_recall"], 0.6)
        self.assertEqual(metrics["baseline_false_negatives"], 4)
        self.assertGreater(metrics["detection_recall_gain"], 0.4)
        self.assertEqual(baseline["false_positive_rate"], 0.0)
        self.assertEqual(baseline["true_negatives"], 3)
        self.assertEqual(baseline["true_positives"], 3)

        core_by_fault = {
            s["injected_fault"]: s
            for s in core["sessions"]
            if s["injected_fault"] != "none"
        }
        base_by_fault = {
            s["injected_fault"]: s
            for s in baseline["sessions"]
            if s["injected_fault"] != "none"
        }

        # Healthy complex sessions must have zero false positives
        healthy_rows = [s for s in core["sessions"] if s["injected_fault"] == "none"]
        self.assertEqual(len(healthy_rows), 3)
        for h in healthy_rows:
            self.assertEqual(h["observed_verdict"], "PASS")
            self.assertEqual(h["detected_codes"], [])
            self.assertTrue(h["reconstructed_match"])
            self.assertEqual(h["active_coverage_ratio"], 1.0)

        # Every fault class localized with EXACT discrepancy code-set equality (no spurious codes)
        expected_code_sets = {
            "lost_row": {
                DiscrepancyCode.LOST_ROW,
                DiscrepancyCode.BROKEN_SUMMARY_LINK,
            },
            "silent_duplicate": {
                DiscrepancyCode.SILENT_DUPLICATE,
                DiscrepancyCode.BROKEN_SUMMARY_LINK,
            },
            "unmarked_mutation_tamper": {DiscrepancyCode.UNMARKED_MUTATION},
            "unmarked_mutation_stripped_mark": {DiscrepancyCode.UNMARKED_MUTATION},
            "orphan_active_row": {
                DiscrepancyCode.ORPHAN_ACTIVE_ROW,
                DiscrepancyCode.BROKEN_SUMMARY_LINK,
            },
            "broken_summary_link": {DiscrepancyCode.BROKEN_SUMMARY_LINK},
            "balanced_lost_and_duplicate": {
                DiscrepancyCode.LOST_ROW,
                DiscrepancyCode.SILENT_DUPLICATE,
                DiscrepancyCode.BROKEN_SUMMARY_LINK,
            },
        }
        for fault_name, expected_set in expected_code_sets.items():
            self.assertEqual(
                set(core_by_fault[fault_name]["detected_codes"]),
                expected_set,
                f"Discrepancy code set mismatch for {fault_name}",
            )

        # Verify the four subtle corruptions genuinely evade the row-count/role baseline
        for stealth_fault in (
            "unmarked_mutation_tamper",
            "unmarked_mutation_stripped_mark",
            "broken_summary_link",
            "balanced_lost_and_duplicate",
        ):
            self.assertEqual(base_by_fault[stealth_fault]["observed_verdict"], "PASS")
            self.assertEqual(core_by_fault[stealth_fault]["observed_verdict"], "FAIL")

    def test_orphan_active_row_prefers_rolled_back_over_earlier_edit_original(self) -> None:
        # Custom scenario with an earlier marked edit followed by a later turn rollback
        snaps = [
            [
                {"role": "user", "content": "Prompt 1", "host_id": "u1"},
                {"role": "assistant", "content": "Answer 1 v1", "host_id": "a1"},
                {"role": "user", "content": "Prompt 2", "host_id": "u2"},
                {"role": "assistant", "content": "Answer 2", "host_id": "a2"},
            ],
            [
                {"role": "user", "content": "Prompt 1", "host_id": "u1"},
                {"role": "assistant", "content": "Answer 1 v2", "host_id": "a1"},
                {"role": "user", "content": "Prompt 2", "host_id": "u2"},
                {"role": "assistant", "content": "Answer 2", "host_id": "a2"},
            ],
            [
                {"role": "user", "content": "Prompt 1", "host_id": "u1"},
                {"role": "assistant", "content": "Answer 1 v2", "host_id": "a1"},
            ],
        ]
        out = storage_integrity_verifier.run_use_case(
            seed=1,
            scenarios=[
                {
                    "session_id": "edit_then_undo_orphan",
                    "injected_fault": "orphan_active_row",
                    "expected_verdict": "FAIL",
                    "snapshots": snaps,
                }
            ],
        )
        self.assertEqual(out["metrics"]["fault_detection_recall"], 1.0)
        self.assertEqual(out["metrics"]["exact_code_localization_rate"], 1.0)
        sess = out["result"]["core_reconciliation_auditor"]["sessions"][0]
        self.assertEqual(
            set(sess["detected_codes"]),
            {DiscrepancyCode.ORPHAN_ACTIVE_ROW, DiscrepancyCode.BROKEN_SUMMARY_LINK},
        )
        self.assertNotIn(DiscrepancyCode.SILENT_DUPLICATE, sess["detected_codes"])

    def test_generator_fault_modes_and_closed_fleet_guard(self) -> None:
        gen_modes = (m for m in ("lost_row", "broken_summary_link"))
        out = storage_integrity_verifier.run_use_case(
            seed=9, healthy_sessions=1, turns_per_session=8, fault_modes=gen_modes
        )
        self.assertEqual(out["metrics"]["sessions_audited"], 3)
        self.assertEqual(out["metrics"]["fault_detection_recall"], 1.0)
        self.assertEqual(out["metrics"]["false_positive_rate"], 0.0)

        scenarios = storage_integrity_verifier.build_fleet_scenarios(
            seed=9, healthy_sessions=1, turns_per_session=8, fault_modes=["lost_row"]
        )
        prepared = storage_integrity_verifier.prepare_fleet_stores(scenarios)
        prepared.close()
        with self.assertRaises(ValueError):
            storage_integrity_verifier.audit_prepared_fleet(prepared)
        with self.assertRaises(ValueError):
            storage_integrity_verifier.naive_audit_prepared_fleet(prepared)
        with self.assertRaises(TypeError):
            storage_integrity_verifier.audit_prepared_fleet("not_a_fleet")  # type: ignore[arg-type]


class TestDefensiveCopyValidationAndDeterminism(unittest.TestCase):
    """Deep copy-isolation, strict input validation, and PYTHONHASHSEED invariance."""

    def test_deep_nested_copy_isolation_on_inputs_and_outputs(self) -> None:
        # Use Case 1: nested dicts/lists in domain_context and message metadata
        sessions_in = compliance_audit_pipeline.generate_compliance_sessions(
            seed=5, session_count=2, turns_per_session=6
        )
        sessions_in[0]["domain_context"]["nested_meta"] = {
            "reviewers": ["alice"],
            "limits": [10, 20],
        }
        sessions_in[0]["snapshots"][0][0]["metadata"]["nested_trace"] = {
            "hops": ["gw-1"]
        }
        input_before = copy.deepcopy(sessions_in)

        out1 = compliance_audit_pipeline.run_use_case(seed=5, sessions=sessions_in)
        self.assertEqual(sessions_in, input_before)

        # Mutate caller input deeply AFTER execution -> out1 must remain unchanged
        out1_snapshot = copy.deepcopy(out1)
        sessions_in[0]["domain_context"]["clauses"].append("MUTATED_CLAUSE")
        sessions_in[0]["domain_context"]["nested_meta"]["reviewers"].append("mallory")
        sessions_in[0]["snapshots"][0][0]["metadata"]["nested_trace"]["hops"].append("evil")
        self.assertEqual(out1, out1_snapshot)

        # Mutate returned output deeply -> fresh call must be unaffected
        out1["metrics"]["audit_pass_rate"] = -1.0
        out1["result"]["core_pipeline"]["sessions"][0]["domain_context"]["clauses"].append("POISON")
        out1["result"]["core_pipeline"]["sessions"][0]["conflicts"].clear()
        out2 = compliance_audit_pipeline.run_use_case(seed=5, sessions=input_before)
        self.assertEqual(out2, out1_snapshot)

        # Use Case 2: nested workload copy isolation
        wl = context_window_compaction.generate_incident_workload(
            seed=5, total_turns=18, undo_turns=2
        )
        wl_before = copy.deepcopy(wl)
        c1 = context_window_compaction.run_use_case(seed=5, workload=wl)
        self.assertEqual(wl, wl_before)
        c1_snap = copy.deepcopy(c1)
        wl["active_needles"].append("INJECTED")
        wl["pre_compaction_snapshots"][0][0]["metadata"]["branch"] = "CORRUPTED"
        self.assertEqual(c1, c1_snap)
        c1["result"]["core_dag_compaction"]["needle_reports"].clear()
        c2 = context_window_compaction.run_use_case(seed=5, workload=wl_before)
        self.assertEqual(c2, c1_snap)

        # Use Case 3: nested scenario copy isolation
        sc = storage_integrity_verifier.build_fleet_scenarios(
            seed=5, healthy_sessions=1, turns_per_session=8, fault_modes=["lost_row"]
        )
        sc_before = copy.deepcopy(sc)
        s1 = storage_integrity_verifier.run_use_case(seed=5, scenarios=sc)
        self.assertEqual(sc, sc_before)
        s1_snap = copy.deepcopy(s1)
        sc[0]["snapshots"][0][0]["metadata"]["turn"] = 999
        sc[1]["expected_codes"].append("ORPHAN_ACTIVE_ROW")
        self.assertEqual(s1, s1_snap)
        s1["result"]["core_reconciliation_auditor"]["sessions"].clear()
        s2 = storage_integrity_verifier.run_use_case(seed=5, scenarios=sc_before)
        self.assertEqual(s2, s1_snap)

    def test_strict_validation_rejects_bool_nan_inf_empty_duplicate_unhashable(self) -> None:
        # Bool-as-int rejections across all entrypoints
        with self.assertRaises(TypeError):
            compliance_audit_pipeline.run_use_case(seed=True)
        with self.assertRaises(TypeError):
            compliance_audit_pipeline.run_use_case(session_count=True)
        with self.assertRaises(TypeError):
            context_window_compaction.run_use_case(total_turns=True)
        with self.assertRaises(TypeError):
            context_window_compaction.run_use_case(leaf_chunk_size=False)
        with self.assertRaises(TypeError):
            storage_integrity_verifier.run_use_case(healthy_sessions=True)
        with self.assertRaises(TypeError):
            bench_use_cases.run_benchmarks(runs=True)
        with self.assertRaises(TypeError):
            run_all_use_cases(seed=False)

        # NaN / Inf floats in int slots and nested metadata
        with self.assertRaises(TypeError):
            compliance_audit_pipeline.run_use_case(seed=float("nan"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            context_window_compaction.run_use_case(total_turns=float("inf"))  # type: ignore[arg-type]
        bad_meta_session = [
            {
                "session_id": "nan_meta",
                "snapshots": [
                    [{"role": "user", "content": "hi", "metadata": {"score": float("nan")}}]
                ],
            }
        ]
        with self.assertRaises(ValueError):
            compliance_audit_pipeline.run_use_case(sessions=bad_meta_session)

        bad_inf_meta = [
            {
                "session_id": "inf_meta",
                "snapshots": [
                    [{"role": "user", "content": "hi", "metadata": {"vals": [1.0, float("inf")]}}]
                ],
            }
        ]
        with self.assertRaises(ValueError):
            compliance_audit_pipeline.run_use_case(sessions=bad_inf_meta)

        # Out-of-range and empty collections
        with self.assertRaises(ValueError):
            compliance_audit_pipeline.run_use_case(session_count=0)
        with self.assertRaises(ValueError):
            compliance_audit_pipeline.run_use_case(turns_per_session=2)
        with self.assertRaises(ValueError):
            compliance_audit_pipeline.run_use_case(sessions=[])
        with self.assertRaises(ValueError):
            context_window_compaction.run_use_case(total_turns=8)
        with self.assertRaises(ValueError):
            context_window_compaction.run_use_case(undo_turns=0)
        with self.assertRaises(ValueError):
            context_window_compaction.run_use_case(leaf_chunk_size=1)
        with self.assertRaises(ValueError):
            context_window_compaction.run_use_case(max_levels=0)
        with self.assertRaises(ValueError):
            storage_integrity_verifier.run_use_case(healthy_sessions=0, fault_modes=[])
        with self.assertRaises(ValueError):
            storage_integrity_verifier.run_use_case(fault_modes=["unknown_fault"])
        with self.assertRaises(ValueError):
            bench_use_cases.run_benchmarks(runs=0)

        # String-as-sequence, whitespace-only, duplicate IDs, and unhashable items
        with self.assertRaises(TypeError):
            compliance_audit_pipeline.run_use_case(sessions="not_a_list")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            storage_integrity_verifier.run_use_case(fault_modes="lost_row")
        with self.assertRaises(ValueError):
            compliance_audit_pipeline.run_use_case(
                sessions=[{"session_id": "   ", "snapshots": [[]]}]
            )
        with self.assertRaises(ValueError):
            compliance_audit_pipeline.run_use_case(
                sessions=[
                    {"session_id": "dup", "snapshots": [[]]},
                    {"session_id": "dup", "snapshots": [[]]},
                ]
            )
        with self.assertRaises(ValueError):
            storage_integrity_verifier.run_use_case(
                scenarios=[
                    {"session_id": "dup_sc", "snapshots": [[]]},
                    {"session_id": "dup_sc", "snapshots": [[]]},
                ]
            )
        with self.assertRaises(TypeError):
            storage_integrity_verifier.run_use_case(
                fault_modes=[["lost_row"]]  # type: ignore[list-item]
            )
        with self.assertRaises(TypeError):
            compliance_audit_pipeline.run_use_case(
                sessions=[{"session_id": ["unhashable"], "snapshots": [[]]}]
            )
        with self.assertRaises(TypeError):
            context_window_compaction.run_use_case(
                workload={
                    "session_id": "w1",
                    "pre_compaction_snapshots": [[]],
                    "active_needles": [{"unhashable": True}],
                }
            )
        with self.assertRaises(TypeError):
            context_window_compaction.run_use_case(
                workload={
                    "session_id": "w1",
                    "incident_code": {"bad": float("nan")},
                    "pre_compaction_snapshots": [[{"role": "user", "content": "x"}]],
                    "active_needles": ["x"],
                }
            )
        with self.assertRaises(ValueError):
            compliance_audit_pipeline.run_use_case(
                session_count=-1,
                sessions=[{"session_id": "s_ok", "snapshots": [[]]}],
            )
        with self.assertRaises(ValueError):
            storage_integrity_verifier.run_use_case(
                scenarios=[
                    {
                        "session_id": "bad_fail_empty_codes",
                        "expected_verdict": "FAIL",
                        "expected_codes": [],
                        "snapshots": [[{"role": "user", "content": "hi"}]],
                    }
                ]
            )
        with self.assertRaises(ValueError):
            storage_integrity_verifier.run_use_case(
                scenarios=[
                    {
                        "session_id": "bad_pass_with_fault",
                        "injected_fault": "lost_row",
                        "expected_verdict": "PASS",
                        "snapshots": [[{"role": "user", "content": "hi"}]],
                    }
                ]
            )
        with self.assertRaises(TypeError):
            storage_integrity_verifier.run_use_case(
                fault_modes="INVALID_STR",  # type: ignore[arg-type]
                scenarios=[
                    {
                        "session_id": "ok_sc",
                        "snapshots": [[{"role": "user", "content": "hi"}]],
                    }
                ],
            )
        # Circular metadata must raise ValueError cleanly instead of RecursionError
        cyc_dict: dict[str, object] = {}
        cyc_dict["self"] = cyc_dict
        with self.assertRaises(ValueError):
            compliance_audit_pipeline.run_use_case(
                sessions=[
                    {
                        "session_id": "circular_meta",
                        "snapshots": [
                            [{"role": "user", "content": "hi", "metadata": cyc_dict}]
                        ],
                    }
                ]
            )

    def test_determinism_repeatability_and_pythonhashseed_invariance(self) -> None:
        r1 = run_all_use_cases(seed=42)
        r2 = run_all_use_cases(seed=42)
        r_alt = run_all_use_cases(seed=99)
        self.assertEqual(
            json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True)
        )
        self.assertNotEqual(
            r1["use_cases"][0]["result"]["fingerprint"],
            r_alt["use_cases"][0]["result"]["fingerprint"],
        )

        # Subprocess PYTHONHASHSEED=1 vs 42 invariance for use_cases CLI
        o1 = subprocess.check_output(
            [sys.executable, "-B", "-m", "use_cases", "--json"],
            env=_clean_offline_env("1"),
            text=True,
        )
        o2 = subprocess.check_output(
            [sys.executable, "-B", "-m", "use_cases", "--json"],
            env=_clean_offline_env("42"),
            text=True,
        )
        self.assertEqual(o1, o2)

        # Subprocess PYTHONHASHSEED=1 vs 42 invariance for benchmark quality_metrics
        b1 = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "benchmarks.bench_use_cases",
                    "--runs",
                    "2",
                    "--seed",
                    "42",
                    "--json",
                ],
                env=_clean_offline_env("1"),
                text=True,
            )
        )
        b2 = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "benchmarks.bench_use_cases",
                    "--runs",
                    "2",
                    "--seed",
                    "42",
                    "--json",
                ],
                env=_clean_offline_env("42"),
                text=True,
            )
        )
        self.assertEqual(
            [e["quality_metrics"] for e in b1["benchmarks"]],
            [e["quality_metrics"] for e in b2["benchmarks"]],
        )


class TestCLIsAndBenchmarkHarness(unittest.TestCase):
    """CLI execution, ASCII-safety, and benchmark schema tests."""

    def test_use_cases_cli_json_text_and_single_case(self) -> None:
        meta = list_use_cases()
        self.assertEqual(len(meta), 3)
        expected_slugs = {m["slug"] for m in meta}

        buf_json = io.StringIO()
        with mock.patch("sys.stdout", buf_json):
            rc = use_cases_main(["--seed", "42", "--json"])
        self.assertEqual(rc, 0)
        raw_json = buf_json.getvalue()
        self.assertTrue(raw_json.isascii())
        parsed = json.loads(raw_json)
        self.assertEqual({u["slug"] for u in parsed["use_cases"]}, expected_slugs)

        buf_single = io.StringIO()
        with mock.patch("sys.stdout", buf_single):
            rc_single = use_cases_main(["--case", "context_window_compaction", "--json"])
        self.assertEqual(rc_single, 0)
        parsed_single = json.loads(buf_single.getvalue())
        self.assertEqual(len(parsed_single["use_cases"]), 1)
        self.assertEqual(
            parsed_single["use_cases"][0]["slug"], "context_window_compaction"
        )

        buf_text = io.StringIO()
        with mock.patch("sys.stdout", buf_text):
            rc_text = use_cases_main(["--seed", "42"])
        self.assertEqual(rc_text, 0)
        self.assertTrue(buf_text.getvalue().isascii())

    def test_benchmark_harness_cli_schema_and_timings(self) -> None:
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = bench_use_cases.main(["--runs", "3", "--seed", "42", "--json"])
        self.assertEqual(rc, 0)
        raw = buf.getvalue()
        self.assertTrue(raw.isascii())
        payload = json.loads(raw)

        self.assertEqual(payload["runs"], 3)
        self.assertEqual(payload["seed"], 42)
        entries = payload["benchmarks"]
        self.assertEqual(len(entries), 3)
        expected_slugs = {
            "compliance_audit_pipeline",
            "context_window_compaction",
            "storage_integrity_verifier",
        }
        self.assertEqual({e["slug"] for e in entries}, expected_slugs)

        for entry in entries:
            self.assertEqual(entry["runs"], 3)
            for key in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                val = entry[key]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val))
                self.assertGreater(val, 0)
            self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])

            base = entry["baseline"]
            for key in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                val = base[key]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val))
                self.assertGreater(val, 0)
            self.assertGreaterEqual(base["p95_ms"], base["p50_ms"])
            self.assertIsInstance(entry["quality_metrics"], dict)
            self.assertTrue(len(entry["quality_metrics"]) >= 5)

        comp_entry = [
            e for e in entries if e["slug"] == "context_window_compaction"
        ][0]
        self.assertEqual(comp_entry["baseline"]["name"], "equal_char_sliding_window")
        self.assertGreaterEqual(comp_entry["baseline"]["inner_batch_size"], 2)
        profiles = comp_entry["scaling_profiles"]
        self.assertEqual([p["turns"] for p in profiles], [18, 36, 54])
        for p in profiles:
            self.assertEqual(p["undo_turns"], 4)
            self.assertEqual(p["runs"], 3)
            self.assertGreater(p["p50_ms"], 0)
            self.assertGreaterEqual(p["p95_ms"], p["p50_ms"])
            self.assertGreater(p["ops_per_sec"], 0)
            self.assertGreater(p["peak_memory_kb"], 0)
            self.assertGreater(p["char_compression_ratio"], 1.0)
        self.assertLess(
            profiles[0]["compression_ratio"], profiles[-1]["compression_ratio"]
        )

        # Verify _measure_callable reports delta peak memory when tracemalloc is already active
        import tracemalloc as _tm

        _tm.start()
        try:
            pre_alloc = bytearray(1024 * 1024)
            stats, _ = bench_use_cases._measure_callable(
                lambda: sum(range(100)), runs=2, warmup=1
            )
            self.assertLess(stats["peak_memory_kb"], 256.0)
            del pre_alloc
        finally:
            _tm.stop()

        # Verify human-readable table output is ASCII-safe
        buf_text = io.StringIO()
        with mock.patch("sys.stdout", buf_text):
            rc_text = bench_use_cases.main(["--runs", "2", "--seed", "42"])
        self.assertEqual(rc_text, 0)
        self.assertTrue(buf_text.getvalue().isascii())


if __name__ == "__main__":
    unittest.main()
