"""CLI simulation and reconciliation runner for lossless-transcript-auditor.

Simulates a 40-turn host-agent session subjected to:
1. Repeated host transcript replays (idempotency under duplicate callbacks)
2. Mid-session undo / truncation and fresh branch retry
3. Coalesced (joined) multi-chunk assistant turns
4. Timestamp-less in-place message edit (doubt-favors-marked-copy preservation)
5. Multi-level hierarchical summary DAG compaction, regex grep, recursive
   lcm_expand reconstruction, and deterministic host-vs-store audit.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import sys
from typing import Any, Optional, Sequence

from .audit import AuditReport, ReconciliationAuditor
from .contract import HostMessage
from .llm_adapter import AutoCompactionSummarizer, DeterministicExtractiveSummarizer
from .store import CompactionReceipt, OccurrenceStore, SummaryDAGError


def _ts(base: datetime, minutes: int) -> str:
    return (base + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")


def _make_turn_pair(
    turn_num: int,
    base_time: datetime,
    *,
    branch_tag: str = "b1",
    minute_offset: Optional[int] = None,
) -> tuple[HostMessage, HostMessage]:
    m_off = (turn_num * 2) if minute_offset is None else minute_offset
    topics = (
        ("wal_segment_bytes", "67108864"),
        ("fsync_batch_window_ms", "4"),
        ("snapshot_interval_entries", "10000"),
        ("raft_lease_timeout_ms", "1500"),
        ("compaction_fanout_degree", "2"),
        ("checksum_algorithm", "crc32c"),
        ("read_quorum_mode", "lease_read"),
        ("backpressure_buffer_cap", "4096"),
    )
    param_name, param_val = topics[(turn_num - 1) % len(topics)]
    user_msg = HostMessage(
        role="user",
        content=(
            f"Turn {turn_num} ({branch_tag}): verify subsystem parameter "
            f"{param_name} target={param_val} for shard_{(turn_num % 4) + 1}."
        ),
        host_id=f"msg_u_{turn_num:02d}_{branch_tag}",
        timestamp=_ts(base_time, m_off),
    )
    assistant_msg = HostMessage(
        role="assistant",
        content=(
            f"Turn {turn_num} ({branch_tag}) ack: confirmed {param_name}={param_val} "
            f"on shard_{(turn_num % 4) + 1}; replication lag nominal."
        ),
        host_id=f"msg_a_{turn_num:02d}_{branch_tag}",
        timestamp=_ts(base_time, m_off + 1),
    )
    return user_msg, assistant_msg


def _inject_demo_fault(
    store: OccurrenceStore, session_id: str, fault: str
) -> None:
    if fault == "none":
        return
    active = store.get_active_occurrences(session_id)
    if fault == "lost_row" and active:
        victim = active[len(active) // 2]
        with store.conn:
            store.conn.execute(
                "UPDATE active_projection SET is_active = 0, active_position = NULL WHERE occurrence_uid = ?",
                (victim.occurrence_uid,),
            )
    elif fault == "silent_duplicate" and active:
        src = active[0]
        dup_uid = f"{src.occurrence_uid}_phantom_dup"
        with store.conn:
            store.conn.execute(
                """
                INSERT INTO occurrences (
                    occurrence_uid, session_id, seq_num, ack_epoch_created,
                    observed_position, role, content, host_id, host_timestamp,
                    raw_sha256, canonical_sha256, origin_kind, conflict_mark,
                    revises_uid, parent_uids_json, revision_number, metadata_json
                )
                SELECT ?, session_id, seq_num + 9000, ack_epoch_created,
                       observed_position, role, content, host_id, host_timestamp,
                       raw_sha256, canonical_sha256, origin_kind, conflict_mark,
                       revises_uid, parent_uids_json, revision_number, metadata_json
                FROM occurrences WHERE occurrence_uid = ?
                """,
                (dup_uid, src.occurrence_uid),
            )
            store.conn.execute(
                """
                INSERT INTO active_projection (
                    occurrence_uid, session_id, is_active, active_position,
                    lifecycle_state, superseded_by_uid, preserved_conflict_original,
                    updated_ack_epoch
                ) VALUES (?, ?, 1, 0, 'active', NULL, 0, 999)
                """,
                (dup_uid, session_id),
            )
    elif fault == "unmarked_mutation" and active:
        victim = active[2]
        with store.conn:
            store.conn.execute(
                "UPDATE occurrences SET content = content || ' [SILENT_TAMPER]' WHERE occurrence_uid = ?",
                (victim.occurrence_uid,),
            )
    elif fault == "orphan_active_row":
        all_occs = store.get_all_occurrences(session_id)
        inactive = [o for o in all_occs if not o.is_active]
        if inactive:
            with store.conn:
                store.conn.execute(
                    "UPDATE active_projection SET is_active = 1, active_position = 999 WHERE occurrence_uid = ?",
                    (inactive[0].occurrence_uid,),
                )
    elif fault == "broken_summary_link":
        summaries = store.get_summary_nodes(session_id, active_only=True)
        if summaries:
            with store.conn:
                store.conn.execute(
                    "UPDATE summary_edges SET target_id = 'occ_nonexistent_broken_999' WHERE parent_summary_id = ? AND ord = 0",
                    (summaries[0].summary_id,),
                )
    else:
        raise ValueError(f"Unsupported fault mode: {fault}")


def run_simulation(
    *,
    turns: int = 40,
    use_remote_llm: bool = False,
    inject_fault: str = "none",
) -> dict[str, Any]:
    """Execute the full multi-anomaly session simulation and reconciliation audit."""
    if turns < 20:
        raise ValueError("turns must be >= 20 to exercise all lifecycle stages")

    session_id = "sim_40turn"
    base_time = datetime(2026, 4, 10, 9, 0, 0, tzinfo=timezone.utc)
    summarizer = (
        AutoCompactionSummarizer(allow_remote=True)
        if use_remote_llm
        else DeterministicExtractiveSummarizer()
    )

    undo_from_turn = 14
    initial_peak_turn = 16
    join_turn = 24
    edit_turn = min(28, turns - 4)

    with OccurrenceStore(":memory:", summarizer=summarizer) as store:
        host_view: list[HostMessage] = []
        replay_noop_checks = 0

        # Phase 1: Turns 1..16 + duplicate host replay callbacks + mid-session compaction
        for t in range(1, initial_peak_turn + 1):
            u_msg, a_msg = _make_turn_pair(t, base_time, branch_tag="b1")
            host_view.extend([u_msg, a_msg])
            store.ingest_turn(session_id, host_view)

            if t in (8, initial_peak_turn):
                before_cnt = len(store.get_all_occurrences(session_id))
                for _ in range(3):
                    receipt = store.ingest_turn(session_id, host_view)
                    replay_noop_checks += 1
                    assert receipt.created_uids == ()
                after_cnt = len(store.get_all_occurrences(session_id))
                assert before_cnt == after_cnt

        mid_compaction: CompactionReceipt = store.compact_session(
            session_id,
            leaf_chunk_size=6,
            fanout=2,
            active_tail_keep=6,
            max_levels=3,
        )

        # Phase 2: Mid-session undo (roll back turns 14..16) and branch retry 14'..23
        keep_messages = (undo_from_turn - 1) * 2
        host_view = host_view[:keep_messages]
        for idx, t in enumerate(range(undo_from_turn, join_turn)):
            u_msg, a_msg = _make_turn_pair(
                t,
                base_time,
                branch_tag="b2_retry",
                minute_offset=60 + idx * 2,
            )
            host_view.extend([u_msg, a_msg])
            store.ingest_turn(session_id, host_view)

        # Phase 3: Joined assistant turn at join_turn (streamed as 3 chunks, then merged)
        u_join, _ = _make_turn_pair(
            join_turn, base_time, branch_tag="b2_retry", minute_offset=90
        )
        chunk_1 = HostMessage(
            role="assistant",
            content=f"Turn {join_turn} streamed part 1: inspecting raft quorum health.",
            host_id=f"msg_a_{join_turn:02d}_part1",
            timestamp=_ts(base_time, 91),
        )
        chunk_2 = HostMessage(
            role="assistant",
            content="Part 2: verified leader lease stability across all 3 availability zones.",
            host_id=f"msg_a_{join_turn:02d}_part2",
            timestamp=_ts(base_time, 91),
        )
        chunk_3 = HostMessage(
            role="assistant",
            content="Part 3: committed merged checkpoint manifest without packet loss.",
            host_id=f"msg_a_{join_turn:02d}_part3",
            timestamp=_ts(base_time, 91),
        )
        host_view.extend([u_join, chunk_1, chunk_2, chunk_3])
        store.ingest_turn(session_id, host_view)

        # Coalesce the 3 assistant chunks into 1 joined assistant row on next callback
        merged_assistant = HostMessage(
            role="assistant",
            content=f"{chunk_1.content}\n{chunk_2.content}\n{chunk_3.content}",
            host_id=f"msg_a_{join_turn:02d}_joined",
            timestamp=_ts(base_time, 91),
        )
        host_view = host_view[:-3] + [merged_assistant]
        store.ingest_turn(session_id, host_view)

        # Continue turns join_turn+1 .. turns
        for idx, t in enumerate(range(join_turn + 1, turns + 1)):
            u_msg, a_msg = _make_turn_pair(
                t,
                base_time,
                branch_tag="b2_retry",
                minute_offset=100 + idx * 2,
            )
            host_view.extend([u_msg, a_msg])
            store.ingest_turn(session_id, host_view)

        # Phase 4: Timestamp-less in-place mutation at edit_turn assistant slot
        edit_slot = (edit_turn - 1) * 2 + 1
        original_target = host_view[edit_slot]
        mutated_without_ts = HostMessage(
            role=original_target.role,
            content=(
                original_target.content
                + " [HOTFIX_EDIT: elevated raft_lease_timeout_ms=2500 under cross-AZ jitter]"
            ),
            host_id=original_target.host_id,
            timestamp=None,  # Omitted timestamp forces doubt-favors-marked-copy
        )
        host_view[edit_slot] = mutated_without_ts
        mutation_receipt = store.ingest_turn(session_id, host_view)

        # Phase 5: Multi-level DAG compaction, grep, recursive lcm_expand, and audit
        final_compaction: CompactionReceipt = store.compact_session(
            session_id,
            leaf_chunk_size=6,
            fanout=2,
            active_tail_keep=8,
            max_levels=4,
        )

        if inject_fault != "none":
            _inject_demo_fault(store, session_id, inject_fault)

        try:
            reconstructed = store.reconstruct_active_transcript(session_id)
        except SummaryDAGError:
            reconstructed = []
        grep_hits = store.grep(
            session_id, r"HOTFIX_EDIT|raft_lease_timeout_ms", regex=True, scope="all"
        )
        conflicts = store.get_conflict_pairs(session_id)

        auditor = ReconciliationAuditor()
        report: AuditReport = auditor.audit_session(store, session_id, host_view)

        return {
            "turns_simulated": turns,
            "replay_noop_callbacks": replay_noop_checks,
            "mid_compaction_created": len(mid_compaction.created_summary_ids),
            "final_compaction": {
                "created_summaries": len(final_compaction.created_summary_ids),
                "levels_created": final_compaction.levels_created,
                "context_item_count": final_compaction.context_item_count,
                "active_occurrence_count": final_compaction.active_occurrence_count,
                "max_dag_level": final_compaction.max_dag_level,
            },
            "conflict_pairs_preserved": len(conflicts),
            "mutation_epoch": mutation_receipt.ack_epoch,
            "grep_hit_count": len(grep_hits),
            "reconstructed_count": len(reconstructed),
            "audit_report": report,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lossless_auditor",
        description=(
            "Occurrence-Contract Enforcer and Storage Auditor for Agent Memory"
        ),
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=40,
        help="Number of conversational user/assistant turns to simulate (default: 40).",
    )
    parser.add_argument(
        "--remote-llm",
        action="store_true",
        help="Enable optional OPENAI_API_KEY / ANTHROPIC_API_KEY summarizer if set.",
    )
    parser.add_argument(
        "--inject-fault",
        choices=(
            "none",
            "lost_row",
            "silent_duplicate",
            "unmarked_mutation",
            "orphan_active_row",
            "broken_summary_link",
        ),
        default="none",
        help="Optionally inject a storage corruption fault before auditing.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full simulation and audit output as JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = run_simulation(
        turns=args.turns,
        use_remote_llm=args.remote_llm,
        inject_fault=args.inject_fault,
    )
    report: AuditReport = result["audit_report"]

    if args.json:
        serializable = dict(result)
        serializable["audit_report"] = report.to_dict()
        print(json.dumps(serializable, indent=2))
    else:
        fc = result["final_compaction"]
        print("=== Lossless Transcript Auditor: 40-Turn Session Simulation ===")
        print(
            f"Simulated Turns: {result['turns_simulated']} "
            f"({report.host_message_count} active host messages)"
        )
        print(
            f"Replay Idempotency Callbacks Verified: {result['replay_noop_callbacks']}"
        )
        print(
            f"Conflict Pairs Preserved (Doubt-Favors-Marked-Copy): "
            f"{result['conflict_pairs_preserved']}"
        )
        print(
            f"Compaction Window Compression: {fc['active_occurrence_count']} active occurrences "
            f"-> {fc['context_item_count']} context items (max DAG level L{fc['max_dag_level']})"
        )
        print(
            f"Lossless lcm_expand Reconstruction Count: {result['reconstructed_count']}/"
            f"{report.host_message_count} | Grep Hits: {result['grep_hit_count']}"
        )
        print()
        print(report.format_summary())

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
