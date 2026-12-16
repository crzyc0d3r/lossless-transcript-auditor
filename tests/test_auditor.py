"""Comprehensive unit tests for occurrence contract, DAG store, and auditor."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error

from lossless_auditor import (
    AutoCompactionSummarizer,
    ConflictMark,
    DeterministicExtractiveSummarizer,
    DiscrepancyCode,
    HostMessage,
    LifecycleState,
    OccurrenceStore,
    OriginKind,
    ReconciliationAuditor,
    SummaryDAGError,
)
from lossless_auditor.cli import main as cli_main


def _iso_ts(minute_offset: int) -> str:
    base = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    return (base + timedelta(minutes=minute_offset)).isoformat().replace("+00:00", "Z")


class TestLosslessTranscriptAuditor(unittest.TestCase):
    """Tests covering replay idempotency, timestamp-less edits, DAG compaction, and audit."""

    def test_replay_idempotency_5x_and_genuine_repeated_occurrences(self) -> None:
        """Re-ingesting identical host transcript views 5x produces zero silent duplicates."""
        session_id = "sess_replay_5x"
        host_view = [
            HostMessage(
                role="user",
                content="Check partition 0 replication status.",
                host_id="h_1",
                timestamp=_iso_ts(1),
            ),
            HostMessage(
                role="assistant",
                content="Partition 0 is healthy at commit_index=4102.",
                host_id="h_2",
                timestamp=_iso_ts(2),
            ),
            # Genuine repeated short utterance at distinct occurrence slot
            HostMessage(
                role="user",
                content="ack",
                host_id="h_3",
                timestamp=_iso_ts(3),
            ),
            HostMessage(
                role="assistant",
                content="Standing by for next instruction.",
                host_id="h_4",
                timestamp=_iso_ts(4),
            ),
            HostMessage(
                role="user",
                content="ack",
                host_id="h_5",
                timestamp=_iso_ts(5),
            ),
            HostMessage(
                role="assistant",
                content="Session checkpoint sealed.",
                host_id="h_6",
                timestamp=_iso_ts(6),
            ),
        ]

        auditor = ReconciliationAuditor()
        with OccurrenceStore(":memory:") as store:
            initial = store.ingest_turn(session_id, host_view)
            self.assertEqual(initial.active_count, 6)
            self.assertEqual(initial.raw_total_count, 6)

            # Re-ingest identical snapshot 5 consecutive times
            for replay_idx in range(5):
                receipt = store.ingest_turn(session_id, host_view)
                self.assertEqual(
                    receipt.created_uids,
                    (),
                    f"Replay #{replay_idx + 1} unexpectedly created rows",
                )
                self.assertEqual(receipt.active_count, 6)
                self.assertEqual(receipt.raw_total_count, 6)
                self.assertEqual(receipt.action_counts["REPLAY"], 6)

            # Also verify CRLF line-ending transport jitter still classifies as REPLAY
            crlf_view = [
                HostMessage(
                    role=m.role,
                    content=m.content.replace("\n", "\r\n"),
                    host_id=m.host_id,
                    timestamp=m.timestamp,
                )
                for m in host_view
            ]
            jitter_receipt = store.ingest_turn(session_id, crlf_view)
            self.assertEqual(jitter_receipt.created_uids, ())
            self.assertEqual(jitter_receipt.raw_total_count, 6)

            report = auditor.audit_session(store, session_id, host_view)
            self.assertEqual(report.verdict, "PASS")
            self.assertEqual(report.discrepancies, ())
            self.assertEqual(report.active_coverage_ratio, 1.0)
            self.assertEqual(report.matched_active_count, 6)

    def test_mutation_without_timestamp_preserves_original_and_marks_revision(self) -> None:
        """Timestamp-less mutation preserves immutable original and appends DOUBT_MARKED_COPY."""
        session_id = "sess_ts_less_edit"
        auditor = ReconciliationAuditor()

        initial_view = [
            HostMessage(
                role="user",
                content="What retry backoff should we configure?",
                host_id="u_1",
                timestamp=_iso_ts(1),
            ),
            HostMessage(
                role="assistant",
                content="Set max_backoff_ms=500 with jitter=true.",
                host_id="a_1",
                timestamp=_iso_ts(2),
            ),
            HostMessage(
                role="user",
                content="Confirm deployment region.",
                host_id="u_2",
                timestamp=_iso_ts(3),
            ),
            HostMessage(
                role="assistant",
                content="Deploying to us-east-1 primary.",
                host_id="a_2",
                timestamp=_iso_ts(4),
            ),
        ]

        with OccurrenceStore(":memory:") as store:
            store.ingest_turn(session_id, initial_view)
            original_pos1 = store.get_active_occurrences(session_id)[1]
            original_pos3 = store.get_active_occurrences(session_id)[3]

            # Case A: Tail message mutates WITHOUT an updated timestamp (timestamp=None)
            tail_edited_view = list(initial_view)
            tail_edited_view[3] = HostMessage(
                role="assistant",
                content="Deploying to us-west-2 failover primary.",
                host_id="a_2",
                timestamp=None,
            )
            r1 = store.ingest_turn(session_id, tail_edited_view)
            self.assertEqual(r1.action_counts["MARKED_REVISION"], 1)

            # Case B: Mid-transcript message mutates with frozen timestamp (unchanged ts)
            mid_edited_view = list(tail_edited_view)
            mid_edited_view[1] = HostMessage(
                role="assistant",
                content="Set max_backoff_ms=1250 with jitter=true.",
                host_id=None,
                timestamp=_iso_ts(2),  # Frozen identical timestamp -> doubt favors marked copy
            )
            r2 = store.ingest_turn(session_id, mid_edited_view)
            self.assertEqual(r2.action_counts["MARKED_REVISION"], 1)

            # Verify zero silent data loss: 4 initial + 2 marked revisions = 6 raw rows
            all_rows = store.get_all_occurrences(session_id)
            self.assertEqual(len(all_rows), 6)
            active_rows = store.get_active_occurrences(session_id)
            self.assertEqual(len(active_rows), 4)

            # Original occurrences remain completely intact in SQLite
            fetched_orig_1 = store.get_occurrence_by_uid(original_pos1.occurrence_uid)
            fetched_orig_3 = store.get_occurrence_by_uid(original_pos3.occurrence_uid)
            assert fetched_orig_1 is not None
            assert fetched_orig_3 is not None
            self.assertEqual(
                fetched_orig_1.content, "Set max_backoff_ms=500 with jitter=true."
            )
            self.assertEqual(
                fetched_orig_3.content, "Deploying to us-east-1 primary."
            )
            self.assertTrue(fetched_orig_1.preserved_conflict_original)
            self.assertTrue(fetched_orig_3.preserved_conflict_original)
            self.assertFalse(fetched_orig_1.is_active)
            self.assertFalse(fetched_orig_3.is_active)

            # Active revisions carry explicit DOUBT_MARKED_COPY and link back via revises_uid
            self.assertEqual(active_rows[1].origin_kind, OriginKind.MARKED_REVISION)
            self.assertEqual(
                active_rows[1].conflict_mark, ConflictMark.DOUBT_MARKED_COPY
            )
            self.assertEqual(active_rows[1].revises_uid, original_pos1.occurrence_uid)
            self.assertEqual(active_rows[1].revision_number, 2)

            self.assertEqual(active_rows[3].origin_kind, OriginKind.MARKED_REVISION)
            self.assertEqual(
                active_rows[3].conflict_mark, ConflictMark.DOUBT_MARKED_COPY
            )
            self.assertEqual(active_rows[3].revises_uid, original_pos3.occurrence_uid)

            conflict_pairs = store.get_conflict_pairs(session_id)
            self.assertEqual(len(conflict_pairs), 2)

            report = auditor.audit_session(store, session_id, mid_edited_view)
            self.assertEqual(report.verdict, "PASS")
            self.assertEqual(report.preserved_conflict_count, 2)

    def test_auditor_catches_corrupted_and_unmarked_mutation_stores(self) -> None:
        """Auditor flags UNMARKED_MUTATION on tampered rows, missing conflict marks, or stale ignores."""
        auditor = ReconciliationAuditor()
        base_view = [
            HostMessage(role="user", content="Ping node alpha", host_id="m1", timestamp=_iso_ts(1)),
            HostMessage(role="assistant", content="Latency is 12ms", host_id="m2", timestamp=_iso_ts(2)),
        ]
        edited_view = [
            base_view[0],
            HostMessage(role="assistant", content="Latency is 48ms", host_id="m2", timestamp=None),
        ]

        # Subcase 1: Store silently ignored the timestamp-less edit (stale content at slot 1)
        with OccurrenceStore(":memory:") as stale_store:
            stale_store.ingest_turn("s_stale", base_view)
            rep_stale = auditor.audit_session(stale_store, "s_stale", edited_view)
            self.assertEqual(rep_stale.verdict, "FAIL")
            self.assertGreaterEqual(
                rep_stale.counts_by_code()[DiscrepancyCode.UNMARKED_MUTATION], 1
            )

        # Subcase 2: Store overwrote raw SQLite row in place without marking or updating commitment
        with OccurrenceStore(":memory:") as tamper_store:
            tamper_store.ingest_turn("s_tamper", base_view)
            active = tamper_store.get_active_occurrences("s_tamper")
            with tamper_store.conn:
                tamper_store.conn.execute(
                    "UPDATE occurrences SET content = 'Latency is 48ms' WHERE occurrence_uid = ?",
                    (active[1].occurrence_uid,),
                )
            rep_tamper = auditor.audit_session(tamper_store, "s_tamper", edited_view)
            self.assertEqual(rep_tamper.verdict, "FAIL")
            self.assertGreaterEqual(
                rep_tamper.counts_by_code()[DiscrepancyCode.UNMARKED_MUTATION], 1
            )

        # Subcase 3: Store created a revision row but stripped DOUBT_MARKED_COPY conflict_mark
        with OccurrenceStore(":memory:") as unmarked_store:
            unmarked_store.ingest_turn("s_unmarked", base_view)
            unmarked_store.ingest_turn("s_unmarked", edited_view)
            active = unmarked_store.get_active_occurrences("s_unmarked")
            with unmarked_store.conn:
                unmarked_store.conn.execute(
                    "UPDATE occurrences SET conflict_mark = NULL WHERE occurrence_uid = ?",
                    (active[1].occurrence_uid,),
                )
            rep_unmarked = auditor.audit_session(
                unmarked_store, "s_unmarked", edited_view
            )
            self.assertEqual(rep_unmarked.verdict, "FAIL")
            self.assertGreaterEqual(
                rep_unmarked.counts_by_code()[DiscrepancyCode.UNMARKED_MUTATION], 1
            )

    def test_40_turn_compaction_lcm_expand_undo_joined_turns_and_grep(self) -> None:
        """Compact 40 turns into multi-level DAG, handle undo & joins, and verify 100% lcm_expand."""
        session_id = "sess_40_turns"
        auditor = ReconciliationAuditor()

        with OccurrenceStore(
            ":memory:", summarizer=DeterministicExtractiveSummarizer()
        ) as store:
            host_view: list[HostMessage] = []

            # Ingest turns 1..18 (36 messages)
            for t in range(1, 19):
                host_view.append(
                    HostMessage(
                        role="user",
                        content=f"Turn {t} b1 query: inspect checkpoint_{t:03d}",
                        host_id=f"u_{t}_b1",
                        timestamp=_iso_ts(t * 2),
                    )
                )
                host_view.append(
                    HostMessage(
                        role="assistant",
                        content=f"Turn {t} b1 reply: checkpoint_{t:03d} verified ok",
                        host_id=f"a_{t}_b1",
                        timestamp=_iso_ts(t * 2 + 1),
                    )
                )
                store.ingest_turn(session_id, host_view)

            # Compact mid-session before undo!
            mid_comp = store.compact_session(
                session_id, leaf_chunk_size=6, fanout=2, active_tail_keep=4, max_levels=3
            )
            self.assertGreaterEqual(mid_comp.max_dag_level, 2)

            # Undo turns 15..18 (8 messages rolled back, reaching inside a compacted summary!)
            # and branch turns 15..25 on b2
            host_view = host_view[: 14 * 2]
            for offset, t in enumerate(range(15, 26)):
                host_view.append(
                    HostMessage(
                        role="user",
                        content=f"Turn {t} b2 retry query: rebuild index_{t:03d}",
                        host_id=f"u_{t}_b2",
                        timestamp=_iso_ts(60 + offset * 2),
                    )
                )
                host_view.append(
                    HostMessage(
                        role="assistant",
                        content=f"Turn {t} b2 retry reply: index_{t:03d} online",
                        host_id=f"a_{t}_b2",
                        timestamp=_iso_ts(61 + offset * 2),
                    )
                )
                store.ingest_turn(session_id, host_view)

            # Verify rolled-back rows remain in immutable raw history with is_active=False
            rolled_back = [
                r
                for r in store.get_all_occurrences(session_id)
                if r.lifecycle_state
                in (LifecycleState.ROLLED_BACK, LifecycleState.SUPERSEDED_RETRY)
            ]
            self.assertEqual(len(rolled_back), 8)
            self.assertTrue(all(not r.is_active for r in rolled_back))

            # Turn 26: streamed as 2 assistant chunks, then coalesced into 1 joined turn
            u26 = HostMessage(
                role="user",
                content="Turn 26 b2 query: dump consensus metrics",
                host_id="u_26_b2",
                timestamp=_iso_ts(90),
            )
            a26_p1 = HostMessage(
                role="assistant",
                content="Consensus dump header: term=19 leader=node_b.",
                host_id="a_26_p1",
                timestamp=_iso_ts(91),
            )
            a26_p2 = HostMessage(
                role="assistant",
                content="Follower commit lag: 0 entries across quorum.",
                host_id="a_26_p2",
                timestamp=_iso_ts(91),
            )
            host_view.extend([u26, a26_p1, a26_p2])
            store.ingest_turn(session_id, host_view)

            a26_merged = HostMessage(
                role="assistant",
                content=f"{a26_p1.content}\n\n{a26_p2.content}",
                host_id="a_26_merged",
                timestamp=_iso_ts(91),
            )
            host_view = host_view[:-2] + [a26_merged]
            join_receipt = store.ingest_turn(session_id, host_view)
            self.assertEqual(join_receipt.action_counts["JOINED_TURN"], 1)

            # Append turns 27..40 to reach 40 full user+assistant turns (80 active messages)
            for offset, t in enumerate(range(27, 41)):
                host_view.append(
                    HostMessage(
                        role="user",
                        content=f"Turn {t} b2 query: finalize shard_{t:03d} seal",
                        host_id=f"u_{t}_b2",
                        timestamp=_iso_ts(100 + offset * 2),
                    )
                )
                host_view.append(
                    HostMessage(
                        role="assistant",
                        content=f"Turn {t} b2 reply: shard_{t:03d} sealed cleanly",
                        host_id=f"a_{t}_b2",
                        timestamp=_iso_ts(101 + offset * 2),
                    )
                )
                store.ingest_turn(session_id, host_view)

            self.assertEqual(len(host_view), 80)

            # Multi-level hierarchical DAG compaction over the 80 active messages
            comp = store.compact_session(
                session_id,
                leaf_chunk_size=6,
                fanout=2,
                active_tail_keep=8,
                max_levels=4,
            )
            self.assertGreaterEqual(comp.max_dag_level, 3)
            self.assertLess(comp.context_item_count, 20)

            # Verify recursive lcm_expand + active tail recovers 100% of active occurrences in order
            reconstructed = store.reconstruct_active_transcript(session_id)
            self.assertEqual(len(reconstructed), 80)
            for idx, (rec, expected_msg) in enumerate(zip(reconstructed, host_view)):
                self.assertEqual(rec.role, expected_msg.role, f"Role mismatch at {idx}")
                self.assertEqual(
                    rec.content, expected_msg.content, f"Content mismatch at {idx}"
                )
                self.assertEqual(rec.active_position, idx)

            # Verify grep across summaries and raw occurrences (including rolled-back history)
            active_grep = store.grep(
                session_id, "Consensus dump header", regex=False, scope="all", active_only=True
            )
            self.assertGreaterEqual(len(active_grep), 1)
            for hit in active_grep:
                self.assertTrue(len(hit.source_occurrence_uids) >= 1)

            rolled_back_grep = store.grep(
                session_id,
                r"checkpoint_017",
                regex=True,
                scope="raw",
                active_only=False,
            )
            self.assertEqual(len(rolled_back_grep), 2)
            self.assertTrue(all(not h.is_active for h in rolled_back_grep))

            report = auditor.audit_session(store, session_id, host_view)
            self.assertEqual(report.verdict, "PASS")
            self.assertEqual(report.host_message_count, 80)
            self.assertEqual(report.active_store_count, 80)
            self.assertEqual(report.active_coverage_ratio, 1.0)
            self.assertTrue(report.reconstructed_match)

    def test_auditor_detects_injected_faults_lost_duplicate_orphan_and_broken_dag(self) -> None:
        """Verify auditor catches LOST_ROW, SILENT_DUPLICATE, ORPHAN_ACTIVE_ROW, BROKEN_SUMMARY_LINK."""
        auditor = ReconciliationAuditor()

        def build_compacted_store() -> tuple[OccurrenceStore, str, list[HostMessage]]:
            sid = "sess_fault_check"
            st = OccurrenceStore(
                ":memory:", summarizer=DeterministicExtractiveSummarizer()
            )
            view: list[HostMessage] = []
            for t in range(1, 13):
                view.append(
                    HostMessage(
                        role="user",
                        content=f"User prompt {t} payload",
                        host_id=f"uf_{t}",
                        timestamp=_iso_ts(t * 2),
                    )
                )
                view.append(
                    HostMessage(
                        role="assistant",
                        content=f"Assistant response {t} payload",
                        host_id=f"af_{t}",
                        timestamp=_iso_ts(t * 2 + 1),
                    )
                )
            st.ingest_turn(sid, view)
            st.compact_session(sid, leaf_chunk_size=4, fanout=2, active_tail_keep=4, max_levels=3)
            return st, sid, view

        # 1. LOST_ROW fault injection
        store_lost, sid, view = build_compacted_store()
        with store_lost:
            victim = store_lost.get_active_occurrences(sid)[7]
            with store_lost.conn:
                store_lost.conn.execute(
                    "UPDATE active_projection SET is_active = 0, active_position = NULL WHERE occurrence_uid = ?",
                    (victim.occurrence_uid,),
                )
            rep_lost = auditor.audit_session(store_lost, sid, view)
            self.assertEqual(rep_lost.verdict, "FAIL")
            self.assertGreaterEqual(
                rep_lost.counts_by_code()[DiscrepancyCode.LOST_ROW], 1
            )

        # 2. SILENT_DUPLICATE fault injection (phantom duplicate active row)
        store_dup, sid, view = build_compacted_store()
        with store_dup:
            target = store_dup.get_active_occurrences(sid)[3]
            dup_uid = f"{target.occurrence_uid}_dup"
            with store_dup.conn:
                store_dup.conn.execute(
                    """
                    INSERT INTO occurrences (
                        occurrence_uid, session_id, seq_num, ack_epoch_created,
                        observed_position, role, content, host_id, host_timestamp,
                        raw_sha256, canonical_sha256, origin_kind, conflict_mark,
                        revises_uid, parent_uids_json, revision_number, metadata_json
                    )
                    SELECT ?, session_id, 999, ack_epoch_created,
                           observed_position, role, content, host_id, host_timestamp,
                           raw_sha256, canonical_sha256, origin_kind, conflict_mark,
                           revises_uid, parent_uids_json, revision_number, metadata_json
                    FROM occurrences WHERE occurrence_uid = ?
                    """,
                    (dup_uid, target.occurrence_uid),
                )
                store_dup.conn.execute(
                    """
                    INSERT INTO active_projection (
                        occurrence_uid, session_id, is_active, active_position,
                        lifecycle_state, superseded_by_uid, preserved_conflict_original,
                        updated_ack_epoch
                    ) VALUES (?, ?, 1, 3, 'active', NULL, 0, 99)
                    """,
                    (dup_uid, sid),
                )
            rep_dup = auditor.audit_session(store_dup, sid, view)
            self.assertEqual(rep_dup.verdict, "FAIL")
            self.assertGreaterEqual(
                rep_dup.counts_by_code()[DiscrepancyCode.SILENT_DUPLICATE], 1
            )

        # 3. ORPHAN_ACTIVE_ROW fault injection (rolled-back turn left active)
        store_orphan, sid, view = build_compacted_store()
        with store_orphan:
            truncated_view = view[:-4]
            store_orphan.ingest_turn(sid, truncated_view)
            inactive_rows = [
                r for r in store_orphan.get_all_occurrences(sid) if not r.is_active
            ]
            self.assertEqual(len(inactive_rows), 4)
            with store_orphan.conn:
                store_orphan.conn.execute(
                    "UPDATE active_projection SET is_active = 1, active_position = 88 WHERE occurrence_uid = ?",
                    (inactive_rows[0].occurrence_uid,),
                )
            rep_orphan = auditor.audit_session(store_orphan, sid, truncated_view)
            self.assertEqual(rep_orphan.verdict, "FAIL")
            self.assertGreaterEqual(
                rep_orphan.counts_by_code()[DiscrepancyCode.ORPHAN_ACTIVE_ROW], 1
            )

        # 4. BROKEN_SUMMARY_LINK fault injection (corrupted summary edge to nonexistent UID)
        store_dag, sid, view = build_compacted_store()
        with store_dag:
            l1_nodes = [
                s
                for s in store_dag.get_summary_nodes(sid, active_only=True)
                if s.level == 1
            ]
            self.assertTrue(len(l1_nodes) >= 1)
            with store_dag.conn:
                store_dag.conn.execute(
                    "UPDATE summary_edges SET target_id = 'occ_missing_ghost_000' WHERE parent_summary_id = ? AND ord = 0",
                    (l1_nodes[0].summary_id,),
                )
            with self.assertRaises(SummaryDAGError):
                store_dag.lcm_expand(l1_nodes[0].summary_id)

            rep_dag = auditor.audit_session(store_dag, sid, view)
            self.assertEqual(rep_dag.verdict, "FAIL")
            self.assertGreaterEqual(
                rep_dag.counts_by_code()[DiscrepancyCode.BROKEN_SUMMARY_LINK], 1
            )

    def test_tempdir_sqlite_persistence_and_cli_runner(self) -> None:
        """Verify temp-dir SQLite persistence across reconnects and CLI JSON exit codes."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_file = Path(tmp_dir) / "session_audit.db"
            view = [
                HostMessage(role="user", content="Open transaction tx_9", host_id="t1"),
                HostMessage(role="assistant", content="tx_9 committed", host_id="t2"),
            ]
            with OccurrenceStore(db_file) as store_writer:
                store_writer.ingest_turn("persisted_sess", view)

            with OccurrenceStore(db_file) as store_reader:
                report = ReconciliationAuditor().audit_session(
                    store_reader, "persisted_sess", view
                )
                self.assertEqual(report.verdict, "PASS")
                self.assertEqual(report.matched_active_count, 2)

        buf_ok = io.StringIO()
        with mock.patch("sys.stdout", buf_ok):
            code_ok = cli_main(["--turns", "40", "--json"])
        self.assertEqual(code_ok, 0)
        parsed_ok = json.loads(buf_ok.getvalue())
        self.assertEqual(parsed_ok["audit_report"]["verdict"], "PASS")
        self.assertEqual(parsed_ok["audit_report"]["host_message_count"], 80)

        buf_fail = io.StringIO()
        with mock.patch("sys.stdout", buf_fail):
            code_fail = cli_main(
                ["--turns", "40", "--inject-fault", "broken_summary_link", "--json"]
            )
        self.assertEqual(code_fail, 1)
        parsed_fail = json.loads(buf_fail.getvalue())
        self.assertEqual(parsed_fail["audit_report"]["verdict"], "FAIL")
        self.assertGreaterEqual(
            parsed_fail["audit_report"]["discrepancy_counts"]["BROKEN_SUMMARY_LINK"],
            1,
        )

    def test_llm_adapter_mocked_remote_and_network_fallback(self) -> None:
        """Verify OpenAI/Anthropic urllib adapters and deterministic fallback on failure."""
        with OccurrenceStore(":memory:") as store:
            store.ingest_turn(
                "s_llm",
                [
                    HostMessage(role="user", content="Inspect memory pool fragmentation"),
                    HostMessage(role="assistant", content="Fragmentation ratio is 0.04"),
                ],
            )
            occs = store.get_active_occurrences("s_llm")

        summarizer = AutoCompactionSummarizer(allow_remote=True)

        # Mock OpenAI response
        openai_payload = json.dumps(
            {"choices": [{"message": {"content": "Pool fragmentation steady at 0.04."}}]}
        ).encode("utf-8")
        mock_resp = mock.MagicMock()
        mock_resp.read.return_value = openai_payload
        mock_resp.__enter__.return_value = mock_resp

        with mock.patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-openai-key", "ANTHROPIC_API_KEY": ""},
            clear=False,
        ):
            with mock.patch("urllib.request.urlopen", return_value=mock_resp):
                summary_oa = summarizer.summarize_occurrences(occs)
                self.assertIn("Pool fragmentation steady at 0.04.", summary_oa)

        # Mock Anthropic response with explicit ANTHROPIC_MODEL from env
        anthropic_payload = json.dumps(
            {"content": [{"type": "text", "text": "Anthropic digest: ratio=0.04."}]}
        ).encode("utf-8")
        mock_anth_resp = mock.MagicMock()
        mock_anth_resp.read.return_value = anthropic_payload
        mock_anth_resp.__enter__.return_value = mock_anth_resp

        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "",
                "ANTHROPIC_API_KEY": "test-anth-key",
                "ANTHROPIC_MODEL": "provider-model-v1",
            },
            clear=False,
        ):
            with mock.patch("urllib.request.urlopen", return_value=mock_anth_resp):
                summary_anth = summarizer.summarize_occurrences(occs)
                self.assertIn("Anthropic digest: ratio=0.04.", summary_anth)

            # Verify URLError falls back deterministically without raising
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=urllib.error.URLError("offline"),
            ):
                fallback_summary = summarizer.summarize_occurrences(occs)
                self.assertIn("[L1 Summary | 2 occurrences", fallback_summary)
                self.assertIn("0.04", fallback_summary)


if __name__ == "__main__":
    unittest.main()
