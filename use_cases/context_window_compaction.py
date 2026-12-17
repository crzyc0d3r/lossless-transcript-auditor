"""Use Case 2: Long-Horizon Incident Agent Context Compaction & Lossless Recall.

Models autonomous SRE/incident-response agent sessions spanning dozens of turns
with mid-session DAG compaction, dead-end debugging branch rollbacks (undo +
fresh retry), multi-chunk streamed diagnostic coalescing, and final hierarchical
compaction.

Demonstrates:
- Selective DAG summary invalidation (unaffected earlier summaries survive undo)
- Bounded context-window compression via multi-level summary DAGs
- 100% lossless needle recall via ``grep()`` + recursive ``lcm_expand()``
- Side-by-side comparison against a fair equal-character-budget sliding-window baseline.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
import hashlib
import random
from typing import Any, Optional

from lossless_auditor import (
    DeterministicExtractiveSummarizer,
    HostMessage,
    LifecycleState,
    OccurrenceStore,
    ReconciliationAuditor,
)
from ._validation import (
    coerce_host_message,
    host_message_to_dict,
    materialize_sequence,
    validate_int,
    validate_non_empty_str,
)

SLUG = "context_window_compaction"
TITLE = "Long-Horizon Incident Agent Context Compaction & Lossless Recall"
SUMMARY = (
    "Compacts multi-turn incident-response transcripts with dead-end branch "
    "rollbacks into a hierarchical summary DAG, preserving unaffected summaries "
    "and recovering early technical needles losslessly via grep and lcm_expand."
)

_SUBSYSTEMS: tuple[str, ...] = (
    "pg_wal_archiver",
    "envoy_tls_sds",
    "raft_quorum_lease",
    "kafka_isr_broker",
    "redis_sentinel_pool",
    "grpc_auth_proxy",
)


def _iso_ts(base: datetime, minutes: int) -> str:
    return (base + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")


def generate_incident_workload(
    seed: int = 42,
    total_turns: int = 36,
    undo_turns: int = 4,
) -> dict[str, Any]:
    """Deterministically generate a long-horizon SRE incident transcript workload."""
    validate_int(seed, "seed")
    validate_int(total_turns, "total_turns", min_value=16, max_value=120)
    max_undo = max(1, (total_turns - 10) // 2)
    validate_int(undo_turns, "undo_turns", min_value=1, max_value=max_undo)

    rng = random.Random(seed)
    base_time = datetime(2026, 7, 15, 14, 0, 0, tzinfo=timezone.utc)
    session_id = f"incident_{seed}_{total_turns}t"

    mid_peak_turn = max(undo_turns + 6, total_turns // 2)
    if mid_peak_turn > total_turns - 4:
        mid_peak_turn = total_turns - 4
    undo_from_turn = mid_peak_turn - undo_turns + 1
    dead_end_turn = max(undo_from_turn, mid_peak_turn - 1)
    join_turn = min(total_turns - 2, mid_peak_turn + 2)

    inc_code = f"INC-{1000 + (seed % 8999)}"
    early_commit = f"sha_{rng.randint(100000, 999999):06x}"
    early_cert = f"cert_serial_{rng.randint(1000, 9999)}"
    early_lock_param = f"lock_wait_ms={200 + rng.randint(10, 90)}"
    dead_end_token = f"DEADEND_DNS_HYPOTHESIS_{rng.randint(100, 999)}"
    retry_fix_token = f"FIX_TLS_ROTATION_{rng.randint(100, 999)}"
    join_diag_token = f"QUORUM_EPOCH_{rng.randint(10, 99)}"
    tail_verify_token = f"SLO_RECOVERY_{rng.randint(1000, 9999)}"

    pre_compaction_snapshots: list[list[dict[str, Any]]] = []
    post_undo_snapshots: list[list[dict[str, Any]]] = []
    host_view: list[HostMessage] = []
    minute_cursor = 0

    needle_turns = {
        2: f"Root artifact {inc_code}: culprit commit {early_commit} triggered connection starvation.",
        5: f"TLS audit {inc_code}: expired leaf {early_cert} observed on edge ingress cluster.",
        min(8, undo_from_turn - 1): (
            f"Storage telemetry {inc_code}: primary pool threshold breached at {early_lock_param}."
        ),
    }

    # Phase A: Turns 1..mid_peak_turn (branch b1) leading up to mid-session compaction
    for turn in range(1, mid_peak_turn + 1):
        minute_cursor += 2
        subsys = _SUBSYSTEMS[(turn + rng.randint(0, 5)) % len(_SUBSYSTEMS)]
        u_content = (
            f"Turn {turn} ({inc_code}): inspect {subsys} latency spikes and error budget."
        )
        if turn in needle_turns:
            a_content = needle_turns[turn]
        elif turn == dead_end_turn:
            a_content = (
                f"Turn {turn} ({inc_code}): testing unverified {dead_end_token} on {subsys}; "
                "packet captures inconclusive."
            )
        else:
            p99 = 40 + rng.randint(5, 180)
            a_content = (
                f"Turn {turn} ({inc_code}): {subsys} p99={p99}ms; "
                f"queue_depth={rng.randint(1, 64)} nominal."
            )

        host_view.append(
            HostMessage(
                role="user",
                content=u_content,
                host_id=f"{session_id}_b1_u_{turn:03d}",
                timestamp=_iso_ts(base_time, minute_cursor),
                metadata={"branch": "b1", "turn": turn, "subsystem": subsys},
            )
        )
        host_view.append(
            HostMessage(
                role="assistant",
                content=a_content,
                host_id=f"{session_id}_b1_a_{turn:03d}",
                timestamp=_iso_ts(base_time, minute_cursor + 1),
                metadata={"branch": "b1", "turn": turn, "subsystem": subsys},
            )
        )
        pre_compaction_snapshots.append([host_message_to_dict(m) for m in host_view])

    # Phase B: Undo turns undo_from_turn..mid_peak_turn and branch retry b2_fix
    keep_messages = (undo_from_turn - 1) * 2
    host_view = host_view[:keep_messages]
    minute_cursor += 30

    for turn in range(undo_from_turn, total_turns + 1):
        minute_cursor += 2
        subsys = _SUBSYSTEMS[(turn + rng.randint(0, 5)) % len(_SUBSYSTEMS)]

        if turn == join_turn:
            u_msg = HostMessage(
                role="user",
                content=f"Turn {turn} ({inc_code}): stream full quorum and ingress diagnostics.",
                host_id=f"{session_id}_b2_u_{turn:03d}",
                timestamp=_iso_ts(base_time, minute_cursor),
                metadata={"branch": "b2_fix", "turn": turn},
            )
            c1 = HostMessage(
                role="assistant",
                content=f"Stream 1 ({inc_code}): quorum check {join_diag_token} leader stable.",
                host_id=f"{session_id}_b2_a_{turn:03d}_p1",
                timestamp=_iso_ts(base_time, minute_cursor + 1),
                metadata={"branch": "b2_fix", "turn": turn, "chunk": 1},
            )
            c2 = HostMessage(
                role="assistant",
                content=f"Stream 2 ({inc_code}): rotated {early_cert} across all ingress pods.",
                host_id=f"{session_id}_b2_a_{turn:03d}_p2",
                timestamp=_iso_ts(base_time, minute_cursor + 1),
                metadata={"branch": "b2_fix", "turn": turn, "chunk": 2},
            )
            c3 = HostMessage(
                role="assistant",
                content=f"Stream 3 ({inc_code}): drained stale lock queues without dropped writes.",
                host_id=f"{session_id}_b2_a_{turn:03d}_p3",
                timestamp=_iso_ts(base_time, minute_cursor + 1),
                metadata={"branch": "b2_fix", "turn": turn, "chunk": 3},
            )
            host_view.extend([u_msg, c1, c2, c3])
            post_undo_snapshots.append([host_message_to_dict(m) for m in host_view])

            merged = HostMessage(
                role="assistant",
                content=f"{c1.content}\n{c2.content}\n{c3.content}",
                host_id=f"{session_id}_b2_a_{turn:03d}_joined",
                timestamp=_iso_ts(base_time, minute_cursor + 1),
                metadata={"branch": "b2_fix", "turn": turn, "joined": True},
            )
            host_view = host_view[:-3] + [merged]
            post_undo_snapshots.append([host_message_to_dict(m) for m in host_view])
            continue

        u_content = f"Turn {turn} ({inc_code}, b2): apply remediation check on {subsys}."
        if turn == undo_from_turn:
            a_content = (
                f"Turn {turn} ({inc_code}, b2): abandoned dead-end DNS path; "
                f"applied {retry_fix_token} and pinned {early_commit}."
            )
        elif turn == total_turns - 1:
            a_content = (
                f"Turn {turn} ({inc_code}, b2): confirmed {tail_verify_token} "
                "with 0.00% 5xx error rate across all regions."
            )
        else:
            a_content = (
                f"Turn {turn} ({inc_code}, b2): {subsys} healthy; "
                f"latency_ms={12 + rng.randint(1, 25)}."
            )

        host_view.append(
            HostMessage(
                role="user",
                content=u_content,
                host_id=f"{session_id}_b2_u_{turn:03d}",
                timestamp=_iso_ts(base_time, minute_cursor),
                metadata={"branch": "b2_fix", "turn": turn, "subsystem": subsys},
            )
        )
        host_view.append(
            HostMessage(
                role="assistant",
                content=a_content,
                host_id=f"{session_id}_b2_a_{turn:03d}",
                timestamp=_iso_ts(base_time, minute_cursor + 1),
                metadata={"branch": "b2_fix", "turn": turn, "subsystem": subsys},
            )
        )
        post_undo_snapshots.append([host_message_to_dict(m) for m in host_view])

    active_needles = [
        early_commit,
        early_cert,
        early_lock_param,
        retry_fix_token,
        join_diag_token,
        tail_verify_token,
    ]
    dead_end_needles = [dead_end_token]

    return {
        "session_id": session_id,
        "incident_code": inc_code,
        "total_turns": total_turns,
        "undo_turns": undo_turns,
        "mid_peak_turn": mid_peak_turn,
        "undo_from_turn": undo_from_turn,
        "pre_compaction_snapshots": pre_compaction_snapshots,
        "post_undo_snapshots": post_undo_snapshots,
        "active_needles": active_needles,
        "dead_end_needles": dead_end_needles,
    }


def _normalize_workload(workload: Any) -> dict[str, Any]:
    if not isinstance(workload, Mapping):
        raise TypeError(
            f"workload must be a mapping, got {type(workload).__name__}"
        )
    for req_key in ("session_id", "pre_compaction_snapshots", "active_needles"):
        if req_key not in workload:
            raise ValueError(f"workload missing required key '{req_key}'")

    sid = validate_non_empty_str(workload["session_id"], "workload.session_id")
    pre_raw = materialize_sequence(
        workload["pre_compaction_snapshots"],
        "workload.pre_compaction_snapshots",
        allow_empty=False,
    )
    post_raw = materialize_sequence(
        workload.get("post_undo_snapshots", ()),
        "workload.post_undo_snapshots",
        allow_empty=True,
    )

    def _coerce_snaps(snaps: list[Any], prefix: str) -> list[list[HostMessage]]:
        out: list[list[HostMessage]] = []
        for idx, snap in enumerate(snaps):
            msgs = materialize_sequence(snap, f"{prefix}[{idx}]", allow_empty=True)
            out.append(
                [
                    coerce_host_message(m, f"{prefix}[{idx}][{m_idx}]")
                    for m_idx, m in enumerate(msgs)
                ]
            )
        return out

    pre_snaps = _coerce_snaps(pre_raw, "workload.pre_compaction_snapshots")
    post_snaps = _coerce_snaps(post_raw, "workload.post_undo_snapshots")

    active_needles_raw = materialize_sequence(
        workload["active_needles"], "workload.active_needles", allow_empty=False
    )
    active_needles: list[str] = []
    seen_active: set[str] = set()
    for idx, q in enumerate(active_needles_raw):
        val = validate_non_empty_str(q, f"workload.active_needles[{idx}]")
        if val not in seen_active:
            seen_active.add(val)
            active_needles.append(val)

    dead_raw = materialize_sequence(
        workload.get("dead_end_needles", ()),
        "workload.dead_end_needles",
        allow_empty=True,
    )
    dead_needles: list[str] = []
    seen_dead: set[str] = set()
    for idx, q in enumerate(dead_raw):
        val = validate_non_empty_str(q, f"workload.dead_end_needles[{idx}]")
        if val not in seen_dead:
            seen_dead.add(val)
            dead_needles.append(val)

    raw_incident_code = workload.get("incident_code")
    incident_code = (
        sid
        if raw_incident_code is None
        else validate_non_empty_str(raw_incident_code, "workload.incident_code")
    )

    return {
        "session_id": sid,
        "incident_code": incident_code,
        "pre_compaction_snapshots": pre_snaps,
        "post_undo_snapshots": post_snaps,
        "active_needles": active_needles,
        "dead_end_needles": dead_needles,
    }


def _execute_core_compaction_pipeline(
    norm: dict[str, Any],
    *,
    leaf_chunk_size: int = 6,
    fanout: int = 2,
    active_tail_keep: int = 6,
    max_levels: int = 4,
) -> dict[str, Any]:
    sid = norm["session_id"]
    pre_snaps: list[list[HostMessage]] = norm["pre_compaction_snapshots"]
    post_snaps: list[list[HostMessage]] = norm["post_undo_snapshots"]
    active_needles: list[str] = norm["active_needles"]
    dead_needles: list[str] = norm["dead_end_needles"]

    auditor = ReconciliationAuditor()

    with OccurrenceStore(
        ":memory:", summarizer=DeterministicExtractiveSummarizer()
    ) as store:
        for snap in pre_snaps:
            store.ingest_turn(sid, snap)

        mid_comp = store.compact_session(
            sid,
            leaf_chunk_size=leaf_chunk_size,
            fanout=fanout,
            active_tail_keep=min(active_tail_keep, 4),
            max_levels=max_levels,
        )
        mid_active_ids = {
            s.summary_id for s in store.get_summary_nodes(sid, active_only=True)
        }

        for snap in post_snaps:
            store.ingest_turn(sid, snap)

        post_undo_nodes = store.get_summary_nodes(sid, active_only=False)
        surviving_mid_summaries = sum(
            1
            for s in post_undo_nodes
            if s.summary_id in mid_active_ids and s.status == "active"
        )
        invalidated_mid_summaries = sum(
            1
            for s in post_undo_nodes
            if s.summary_id in mid_active_ids and s.status == "superseded"
        )

        final_comp = store.compact_session(
            sid,
            leaf_chunk_size=leaf_chunk_size,
            fanout=fanout,
            active_tail_keep=active_tail_keep,
            max_levels=max_levels,
        )

        final_view = post_snaps[-1] if post_snaps else pre_snaps[-1]
        reconstructed = store.reconstruct_active_transcript(sid)
        audit = auditor.audit_session(store, sid, final_view)

        active_needle_reports: list[dict[str, Any]] = []
        active_needles_found = 0
        summary_indexed_needles = 0
        expanded_verified_needles = 0

        for needle in active_needles:
            hits = store.grep(sid, needle, regex=False, scope="all", active_only=True)
            summary_hits = [h for h in hits if h.match_kind == "summary"]
            raw_hits = [h for h in hits if h.match_kind == "occurrence"]

            expanded_verified = False
            for sh in summary_hits:
                expanded_rows = store.lcm_expand(sh.item_id)
                if any(needle.lower() in r.content.lower() for r in expanded_rows):
                    expanded_verified = True
                    break
            if not expanded_verified and raw_hits:
                # Verify needle is also present in full DAG reconstructed transcript
                expanded_verified = any(
                    needle.lower() in r.content.lower() for r in reconstructed
                )

            found = bool(hits) and expanded_verified
            if found:
                active_needles_found += 1
            if summary_hits:
                summary_indexed_needles += 1
            if expanded_verified:
                expanded_verified_needles += 1

            active_needle_reports.append(
                {
                    "needle": needle,
                    "found": found,
                    "summary_hit_count": len(summary_hits),
                    "raw_hit_count": len(raw_hits),
                    "lcm_expand_verified": expanded_verified,
                }
            )

        dead_end_active_leaks = 0
        dead_end_history_recovered = 0
        for d_needle in dead_needles:
            active_hits = store.grep(
                sid, d_needle, regex=False, scope="all", active_only=True
            )
            all_hits = store.grep(
                sid, d_needle, regex=False, scope="raw", active_only=False
            )
            if active_hits:
                dead_end_active_leaks += 1
            if any(not h.is_active for h in all_hits):
                dead_end_history_recovered += 1

        all_occs = store.get_all_occurrences(sid)
        active_occs = store.get_active_occurrences(sid)
        occ_by_uid = {r.occurrence_uid: r for r in active_occs}
        summary_by_id = {
            s.summary_id: s for s in store.get_summary_nodes(sid, active_only=True)
        }
        ctx_items = store.get_context_items(sid)
        raw_active_chars = sum(len(r.content) for r in active_occs)
        if ctx_items:
            compacted_context_chars = sum(
                len(summary_by_id[it.item_id].summary_text)
                if it.item_kind == "summary" and it.item_id in summary_by_id
                else (
                    len(occ_by_uid[it.item_id].content)
                    if it.item_id in occ_by_uid
                    else 0
                )
                for it in ctx_items
            )
        else:
            compacted_context_chars = raw_active_chars
        rolled_back_rows = sum(
            1
            for r in all_occs
            if r.lifecycle_state
            in (LifecycleState.ROLLED_BACK, LifecycleState.SUPERSEDED_RETRY)
        )
        joined_superseded_rows = sum(
            1
            for r in all_occs
            if r.lifecycle_state == LifecycleState.SUPERSEDED_JOIN
        )

    active_count = final_comp.active_occurrence_count
    ctx_count = final_comp.context_item_count
    compression_ratio = (
        round(active_count / ctx_count, 4) if ctx_count > 0 else 1.0
    )
    char_compression_ratio = (
        round(raw_active_chars / compacted_context_chars, 4)
        if compacted_context_chars > 0
        else 1.0
    )
    needle_recall = round(active_needles_found / len(active_needles), 6)
    dead_end_recall = (
        round(dead_end_history_recovered / len(dead_needles), 6)
        if dead_needles
        else 1.0
    )
    verbatim_recovery_ratio = (
        round(len(reconstructed) / len(final_view), 6)
        if final_view and audit.reconstructed_match
        else (1.0 if not final_view and not reconstructed else 0.0)
    )

    return {
        "session_id": sid,
        "incident_code": norm["incident_code"],
        "active_occurrence_count": active_count,
        "context_item_count": ctx_count,
        "compression_ratio": compression_ratio,
        "raw_active_chars": raw_active_chars,
        "compacted_context_chars": compacted_context_chars,
        "char_compression_ratio": char_compression_ratio,
        "max_dag_level": final_comp.max_dag_level,
        "mid_summaries_created": len(mid_comp.created_summary_ids),
        "surviving_mid_summaries_after_undo": surviving_mid_summaries,
        "invalidated_mid_summaries_after_undo": invalidated_mid_summaries,
        "rolled_back_rows_preserved": rolled_back_rows,
        "joined_superseded_rows_preserved": joined_superseded_rows,
        "active_needle_recall": needle_recall,
        "summary_indexed_needle_count": summary_indexed_needles,
        "lcm_expand_verified_count": expanded_verified_needles,
        "dead_end_active_leaks": dead_end_active_leaks,
        "dead_end_history_recall": dead_end_recall,
        "verbatim_recovery_ratio": verbatim_recovery_ratio,
        "reconstructed_match": audit.reconstructed_match,
        "audit_verdict": audit.verdict,
        "needle_reports": active_needle_reports,
    }


def run_core_compaction_pipeline(
    workload: dict[str, Any],
    *,
    leaf_chunk_size: int = 6,
    fanout: int = 2,
    active_tail_keep: int = 6,
    max_levels: int = 4,
) -> dict[str, Any]:
    """Run hierarchical summary DAG compaction, undo invalidation, and lossless recall."""
    validate_int(leaf_chunk_size, "leaf_chunk_size", min_value=2, max_value=32)
    validate_int(fanout, "fanout", min_value=2, max_value=8)
    validate_int(active_tail_keep, "active_tail_keep", min_value=0, max_value=64)
    validate_int(max_levels, "max_levels", min_value=1, max_value=8)

    norm = _normalize_workload(workload)
    return _execute_core_compaction_pipeline(
        norm,
        leaf_chunk_size=leaf_chunk_size,
        fanout=fanout,
        active_tail_keep=active_tail_keep,
        max_levels=max_levels,
    )


def _slice_trailing_by_char_budget(
    snap: list[HostMessage], char_budget: int
) -> list[HostMessage]:
    if not snap:
        return []
    kept: list[HostMessage] = []
    used = 0
    for msg in reversed(snap):
        msg_len = len(msg.content)
        if kept and used + msg_len > char_budget:
            break
        kept.append(msg)
        used += msg_len
    kept.reverse()
    return kept


def _execute_sliding_window_baseline(
    norm: dict[str, Any],
    *,
    context_slot_budget: Optional[int] = None,
    char_budget: Optional[int] = None,
) -> dict[str, Any]:
    all_snaps = norm["pre_compaction_snapshots"] + norm["post_undo_snapshots"]
    active_needles: list[str] = norm["active_needles"]
    dead_needles: list[str] = norm["dead_end_needles"]

    window: list[HostMessage] = []
    if char_budget is not None:
        budget_mode = "equal_char"
        for snap in all_snaps:
            window = _slice_trailing_by_char_budget(snap, char_budget)
    else:
        assert context_slot_budget is not None
        budget_mode = "equal_slot"
        for snap in all_snaps:
            window = list(snap[-context_slot_budget:])

    final_snap = all_snaps[-1]
    dropped_messages = max(0, len(final_snap) - len(window))
    retained_chars = sum(len(m.content) for m in window)

    found_active = 0
    window_lower = [m.content.lower() for m in window]
    for needle in active_needles:
        n_low = needle.lower()
        if any(n_low in text for text in window_lower):
            found_active += 1

    dead_recovered = 0
    for d_needle in dead_needles:
        d_low = d_needle.lower()
        if any(d_low in text for text in window_lower):
            dead_recovered += 1

    needle_recall = round(found_active / len(active_needles), 6)
    verbatim_recovery_ratio = (
        round(len(window) / len(final_snap), 6) if final_snap else 1.0
    )
    dead_recall = (
        round(dead_recovered / len(dead_needles), 6) if dead_needles else 1.0
    )

    return {
        "budget_mode": budget_mode,
        "context_slot_budget": context_slot_budget,
        "char_budget": char_budget,
        "retained_messages": len(window),
        "retained_chars": retained_chars,
        "dropped_messages": dropped_messages,
        "active_needle_recall": needle_recall,
        "dead_end_history_recall": dead_recall,
        "verbatim_recovery_ratio": verbatim_recovery_ratio,
    }


def run_sliding_window_baseline(
    workload: dict[str, Any],
    *,
    context_slot_budget: Optional[int] = None,
    char_budget: Optional[int] = None,
) -> dict[str, Any]:
    """Fair sliding-window baseline under an equal-character or equal-slot budget.

    Processes the identical snapshot stream, keeping only the trailing raw
    messages that fit within ``char_budget`` (or ``context_slot_budget`` when
    ``char_budget`` is omitted), evicting older turns and rolled-back branches.
    """
    if context_slot_budget is None and char_budget is None:
        raise ValueError(
            "Either context_slot_budget or char_budget must be provided"
        )
    if context_slot_budget is not None:
        validate_int(context_slot_budget, "context_slot_budget", min_value=1)
    if char_budget is not None:
        validate_int(char_budget, "char_budget", min_value=1)
    norm = _normalize_workload(workload)
    return _execute_sliding_window_baseline(
        norm,
        context_slot_budget=context_slot_budget,
        char_budget=char_budget,
    )


def run_use_case(
    seed: int = 42,
    *,
    total_turns: int = 36,
    undo_turns: int = 4,
    leaf_chunk_size: int = 6,
    fanout: int = 2,
    active_tail_keep: int = 6,
    max_levels: int = 4,
    workload: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Execute long-horizon DAG compaction and compare against sliding-window memory."""
    validate_int(seed, "seed")
    validate_int(total_turns, "total_turns", min_value=16, max_value=120)
    max_undo = max(1, (total_turns - 10) // 2)
    validate_int(undo_turns, "undo_turns", min_value=1, max_value=max_undo)
    validate_int(leaf_chunk_size, "leaf_chunk_size", min_value=2, max_value=32)
    validate_int(fanout, "fanout", min_value=2, max_value=8)
    validate_int(active_tail_keep, "active_tail_keep", min_value=0, max_value=64)
    validate_int(max_levels, "max_levels", min_value=1, max_value=8)

    if workload is None:
        prepared = _normalize_workload(
            generate_incident_workload(
                seed=seed, total_turns=total_turns, undo_turns=undo_turns
            )
        )
    else:
        prepared = _normalize_workload(workload)

    core_result = _execute_core_compaction_pipeline(
        prepared,
        leaf_chunk_size=leaf_chunk_size,
        fanout=fanout,
        active_tail_keep=active_tail_keep,
        max_levels=max_levels,
    )
    char_budget = max(1, core_result["compacted_context_chars"])
    baseline_result = _execute_sliding_window_baseline(
        prepared,
        context_slot_budget=max(1, core_result["context_item_count"]),
        char_budget=char_budget,
    )

    recall_gain = round(
        core_result["active_needle_recall"] - baseline_result["active_needle_recall"],
        6,
    )
    recovery_gain = round(
        core_result["verbatim_recovery_ratio"]
        - baseline_result["verbatim_recovery_ratio"],
        6,
    )

    metrics = {
        "active_occurrence_count": core_result["active_occurrence_count"],
        "context_item_count": core_result["context_item_count"],
        "compression_ratio": core_result["compression_ratio"],
        "raw_active_chars": core_result["raw_active_chars"],
        "compacted_context_chars": core_result["compacted_context_chars"],
        "char_compression_ratio": core_result["char_compression_ratio"],
        "max_dag_level": core_result["max_dag_level"],
        "surviving_mid_summaries_after_undo": core_result[
            "surviving_mid_summaries_after_undo"
        ],
        "invalidated_mid_summaries_after_undo": core_result[
            "invalidated_mid_summaries_after_undo"
        ],
        "active_needle_recall": core_result["active_needle_recall"],
        "baseline_needle_recall": baseline_result["active_needle_recall"],
        "needle_recall_gain": recall_gain,
        "verbatim_recovery_ratio": core_result["verbatim_recovery_ratio"],
        "baseline_verbatim_recovery_ratio": baseline_result[
            "verbatim_recovery_ratio"
        ],
        "verbatim_recovery_gain": recovery_gain,
        "dead_end_active_leaks": core_result["dead_end_active_leaks"],
        "dead_end_history_recall": core_result["dead_end_history_recall"],
        "audit_passed": core_result["audit_verdict"] == "PASS",
    }

    fp_str = (
        f"{core_result['session_id']}:{core_result['active_occurrence_count']}:"
        f"{core_result['context_item_count']}:{core_result['max_dag_level']}:"
        f"{core_result['active_needle_recall']}:{baseline_result['active_needle_recall']}"
    )
    fingerprint = hashlib.sha256(fp_str.encode("utf-8")).hexdigest()[:16]

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "seed": seed,
            "fingerprint": fingerprint,
            "core_dag_compaction": core_result,
            "sliding_window_baseline": baseline_result,
        },
    }
