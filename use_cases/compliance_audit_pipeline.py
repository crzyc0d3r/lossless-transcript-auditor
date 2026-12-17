"""Use Case 1: Regulated Support Transcript Compliance & Conflict Forensics.

Models regulated financial and insurance advisory chat pipelines where host
webhook layers replay callbacks (including CRLF/Unicode NFD transport jitter),
coalesce streamed assistant disclosures into joined turns, and occasionally
apply timestamp-less post-hoc edits to previously acknowledged disclosures.

Compares ``OccurrenceStore`` + ``ReconciliationAuditor`` (which enforce formal
occurrence identity and doubt-favors-marked-copy preservation) against a fair
SQLite slot-overwrite baseline that reflects standard key/slot memory plugins.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import random
import sqlite3
from typing import Any, Optional
import unicodedata

from lossless_auditor import (
    DeterministicExtractiveSummarizer,
    EventClassification,
    HostMessage,
    LifecycleState,
    OccurrenceStore,
    OriginKind,
    ReconciliationAuditor,
    compute_raw_sha256,
)
from ._validation import (
    coerce_host_message,
    host_message_to_dict,
    materialize_sequence,
    validate_bool,
    validate_int,
    validate_metadata,
    validate_non_empty_str,
)

SLUG = "compliance_audit_pipeline"
TITLE = "Regulated Support Transcript Compliance & Conflict Forensics"
SUMMARY = (
    "Reconciles noisy multi-session webhook transcripts with replays, coalesced "
    "agent turns, and timestamp-less post-hoc edits into tamper-evident conflict "
    "dossiers audited against naive slot-overwrite memory."
)

_DISCLOSURE_SCENARIOS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "apr_fee_waiver",
        "Confirm wire transfer fee and introductory APR terms for account {acct}.",
        "Disclosure for {acct}: wire fee is $0.00 waived and intro APR is 0.00% for 12 months (ref={ref}).",
        "Disclosure for {acct}: wire fee is $35.00 standard and intro APR is 4.99% for 6 months (ref={ref}).",
        "$0.00 waived",
    ),
    (
        "claim_deductible_rider",
        "Does policy {acct} cover water-backup remediation without a sub-limit?",
        "Coverage note {acct}: water-backup remediation is covered up to $50,000 with $0 deductible under Tier-1 (ref={ref}).",
        "Coverage note {acct}: water-backup remediation is capped at $5,000 with $2,500 deductible pending rider (ref={ref}).",
        "$0 deductible under Tier-1",
    ),
    (
        "wire_settlement_cutoff",
        "What is the same-day settlement cutoff for institutional transfer {acct}?",
        "Settlement notice {acct}: transfers submitted before 17:30 ET settle same-day with zero holdback (ref={ref}).",
        "Settlement notice {acct}: transfers submitted before 14:00 ET settle T+2 with 5% compliance holdback (ref={ref}).",
        "before 17:30 ET",
    ),
    (
        "margin_maintenance_floor",
        "State the margin maintenance threshold and liquidation grace window for {acct}.",
        "Risk disclosure {acct}: maintenance floor is 25% equity with a 48-hour cure window before liquidation (ref={ref}).",
        "Risk disclosure {acct}: maintenance floor is 35% equity with immediate automated liquidation (ref={ref}).",
        "48-hour cure window",
    ),
)

_JURISDICTIONS: tuple[str, ...] = ("US-NY", "US-CA", "UK-FCA", "EU-ESMA")


def _iso_ts(base: datetime, minutes: int) -> str:
    return (base + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")


def generate_compliance_sessions(
    seed: int = 42,
    session_count: int = 4,
    turns_per_session: int = 10,
) -> list[dict[str, Any]]:
    """Deterministically generate multi-session regulated webhook transcript streams.

    Each session contains:
    - Regular user/assistant advisory turns
    - Identical webhook replays plus CRLF/Unicode NFD transport jitter replays
    - A streamed 2-chunk assistant disclosure coalesced into a single JOINED_TURN
    - Two post-hoc edits without fresh retry evidence (one mid-history with frozen
      timestamp and one tail edit with timestamp=None) that require
      DOUBT_MARKED_COPY preservation.
    """
    validate_int(seed, "seed")
    validate_int(session_count, "session_count", min_value=1, max_value=50)
    validate_int(turns_per_session, "turns_per_session", min_value=6, max_value=60)

    rng = random.Random(seed)
    base_time = datetime(2026, 6, 1, 9, 0, 0, tzinfo=timezone.utc)
    sessions: list[dict[str, Any]] = []

    for s_idx in range(session_count):
        session_id = f"comp_{seed}_{s_idx + 1:03d}"
        acct = f"ACCT-{1000 + rng.randint(100, 899)}-{s_idx + 1:02d}"
        jurisdiction = _JURISDICTIONS[(s_idx + rng.randint(0, 3)) % len(_JURISDICTIONS)]
        scenario_a = _DISCLOSURE_SCENARIOS[s_idx % len(_DISCLOSURE_SCENARIOS)]
        scenario_b = _DISCLOSURE_SCENARIOS[(s_idx + 1) % len(_DISCLOSURE_SCENARIOS)]
        ref_a = f"D{seed % 997:03d}A{s_idx + 1:02d}"
        ref_b = f"D{seed % 997:03d}B{s_idx + 1:02d}"

        snapshots: list[list[dict[str, Any]]] = []
        view: list[HostMessage] = []
        minute_cursor = s_idx * 40

        mid_edit_turn = 3
        join_turn = max(4, turns_per_session // 2)
        tail_edit_turn = turns_per_session
        expected_originals: list[str] = []
        forensic_queries: list[str] = [scenario_a[4], scenario_b[4]]

        for turn in range(1, turns_per_session + 1):
            minute_cursor += 2
            if turn == mid_edit_turn:
                u_text = scenario_a[1].format(acct=acct)
                a_text = scenario_a[2].format(acct=acct, ref=ref_a)
                expected_originals.append(a_text)
                view.append(
                    HostMessage(
                        role="user",
                        content=u_text,
                        host_id=f"{session_id}_u_{turn:02d}",
                        timestamp=_iso_ts(base_time, minute_cursor),
                        metadata={"turn": turn, "tags": ["disclosure", jurisdiction]},
                    )
                )
                view.append(
                    HostMessage(
                        role="assistant",
                        content=a_text,
                        host_id=f"{session_id}_a_{turn:02d}",
                        timestamp=_iso_ts(base_time, minute_cursor + 1),
                        metadata={"turn": turn, "clause": scenario_a[0]},
                    )
                )
                snapshots.append([host_message_to_dict(m) for m in view])
                continue

            if turn == join_turn:
                u_msg = HostMessage(
                    role="user",
                    content=f"Summarize regulatory disclosures for {acct} under {jurisdiction}.",
                    host_id=f"{session_id}_u_{turn:02d}",
                    timestamp=_iso_ts(base_time, minute_cursor),
                    metadata={"turn": turn, "tags": ["summary_request"]},
                )
                part1 = HostMessage(
                    role="assistant",
                    content=f"Part 1 ({jurisdiction}): logged client acknowledgment for {acct}.",
                    host_id=f"{session_id}_a_{turn:02d}_p1",
                    timestamp=_iso_ts(base_time, minute_cursor + 1),
                    metadata={"turn": turn, "stream_chunk": 1},
                )
                part2 = HostMessage(
                    role="assistant",
                    content=f"Part 2 ({jurisdiction}): archived disclosure caf\u00e9 receipt ref={ref_a}.",
                    host_id=f"{session_id}_a_{turn:02d}_p2",
                    timestamp=_iso_ts(base_time, minute_cursor + 1),
                    metadata={"turn": turn, "stream_chunk": 2},
                )
                view.extend([u_msg, part1, part2])
                snapshots.append([host_message_to_dict(m) for m in view])

                # Coalesce the two streamed chunks into one joined turn on next callback
                joined = HostMessage(
                    role="assistant",
                    content=f"{part1.content}\n{part2.content}",
                    host_id=f"{session_id}_a_{turn:02d}_joined",
                    timestamp=_iso_ts(base_time, minute_cursor + 1),
                    metadata={"turn": turn, "coalesced": True},
                )
                view = view[:-2] + [joined]
                snapshots.append([host_message_to_dict(m) for m in view])

                # Webhook retry with CRLF line-endings + NFD Unicode decomposition jitter
                jitter_view = [
                    HostMessage(
                        role=m.role.upper() if idx == len(view) - 1 else m.role,
                        content=unicodedata.normalize(
                            "NFD", m.content.replace("\n", "\r\n")
                        ),
                        host_id=m.host_id,
                        timestamp=m.timestamp,
                        metadata=copy.deepcopy(m.metadata),
                    )
                    for idx, m in enumerate(view)
                ]
                snapshots.append([host_message_to_dict(m) for m in jitter_view])
                # Exact duplicate webhook replay
                snapshots.append([host_message_to_dict(m) for m in view])
                continue

            if turn == tail_edit_turn:
                u_text = scenario_b[1].format(acct=acct)
                a_text = scenario_b[2].format(acct=acct, ref=ref_b)
                expected_originals.append(a_text)
                view.append(
                    HostMessage(
                        role="user",
                        content=u_text,
                        host_id=f"{session_id}_u_{turn:02d}",
                        timestamp=_iso_ts(base_time, minute_cursor),
                        metadata={"turn": turn, "tags": ["final_disclosure"]},
                    )
                )
                view.append(
                    HostMessage(
                        role="assistant",
                        content=a_text,
                        host_id=f"{session_id}_a_{turn:02d}",
                        timestamp=_iso_ts(base_time, minute_cursor + 1),
                        metadata={"turn": turn, "clause": scenario_b[0]},
                    )
                )
                snapshots.append([host_message_to_dict(m) for m in view])
                continue

            ticket_code = f"TKT-{rng.randint(10000, 99999)}"
            view.append(
                HostMessage(
                    role="user",
                    content=f"Turn {turn} inquiry for {acct} ({ticket_code}): verify audit trail status.",
                    host_id=f"{session_id}_u_{turn:02d}",
                    timestamp=_iso_ts(base_time, minute_cursor),
                    metadata={"turn": turn, "ticket": ticket_code},
                )
            )
            view.append(
                HostMessage(
                    role="assistant",
                    content=f"Turn {turn} confirmation for {acct} ({ticket_code}): checkpoint recorded.",
                    host_id=f"{session_id}_a_{turn:02d}",
                    timestamp=_iso_ts(base_time, minute_cursor + 1),
                    metadata={"turn": turn, "ticket": ticket_code},
                )
            )
            snapshots.append([host_message_to_dict(m) for m in view])

            if turn == 2:
                # Duplicate webhook replay early in session
                snapshots.append([host_message_to_dict(m) for m in view])

        # Post-hoc Edit 1: Mid-history disclosure modified with frozen timestamp
        mid_slot = (mid_edit_turn - 1) * 2 + 1
        orig_mid = view[mid_slot]
        view[mid_slot] = HostMessage(
            role=orig_mid.role,
            content=scenario_a[3].format(acct=acct, ref=ref_a),
            host_id=orig_mid.host_id,
            timestamp=orig_mid.timestamp,
            metadata={"turn": mid_edit_turn, "clause": scenario_a[0], "post_hoc": True},
        )
        snapshots.append([host_message_to_dict(m) for m in view])

        # Post-hoc Edit 2: Tail disclosure modified with timestamp=None (same host_id)
        tail_slot = len(view) - 1
        orig_tail = view[tail_slot]
        view[tail_slot] = HostMessage(
            role=orig_tail.role,
            content=scenario_b[3].format(acct=acct, ref=ref_b),
            host_id=orig_tail.host_id,
            timestamp=None,
            metadata={"turn": tail_edit_turn, "clause": scenario_b[0], "post_hoc": True},
        )
        snapshots.append([host_message_to_dict(m) for m in view])

        # Final duplicate webhook replay after edits
        snapshots.append([host_message_to_dict(m) for m in view])

        sessions.append(
            {
                "session_id": session_id,
                "domain_context": {
                    "account_id": acct,
                    "jurisdiction": jurisdiction,
                    "clauses": [scenario_a[0], scenario_b[0]],
                },
                "snapshots": snapshots,
                "expected_originals": expected_originals,
                "forensic_queries": forensic_queries,
            }
        )

    return sessions


def _normalize_sessions_input(sessions: Iterable[Any]) -> list[dict[str, Any]]:
    raw_sessions = materialize_sequence(sessions, "sessions", allow_empty=False)
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for s_idx, raw_sess in enumerate(raw_sessions):
        if not isinstance(raw_sess, Mapping):
            raise TypeError(
                f"sessions[{s_idx}] must be a mapping, got {type(raw_sess).__name__}"
            )
        if "session_id" not in raw_sess or "snapshots" not in raw_sess:
            raise ValueError(
                f"sessions[{s_idx}] must contain 'session_id' and 'snapshots'"
            )
        sid = validate_non_empty_str(
            raw_sess["session_id"], f"sessions[{s_idx}].session_id"
        )
        if sid in seen_ids:
            raise ValueError(f"Duplicate session_id detected: {sid!r}")
        seen_ids.add(sid)

        raw_snaps = materialize_sequence(
            raw_sess["snapshots"], f"sessions[{s_idx}].snapshots", allow_empty=False
        )
        coerced_snaps: list[list[HostMessage]] = []
        for snap_idx, snap in enumerate(raw_snaps):
            raw_msgs = materialize_sequence(
                snap,
                f"sessions[{s_idx}].snapshots[{snap_idx}]",
                allow_empty=True,
            )
            coerced_snaps.append(
                [
                    coerce_host_message(
                        m, f"sessions[{s_idx}].snapshots[{snap_idx}][{m_idx}]"
                    )
                    for m_idx, m in enumerate(raw_msgs)
                ]
            )

        domain_ctx = validate_metadata(
            raw_sess.get("domain_context"), f"sessions[{s_idx}].domain_context"
        )

        expected_originals_raw = raw_sess.get("expected_originals", ())
        expected_originals_seq = materialize_sequence(
            expected_originals_raw,
            f"sessions[{s_idx}].expected_originals",
            allow_empty=True,
        )
        expected_originals = [
            validate_non_empty_str(
                text, f"sessions[{s_idx}].expected_originals[{idx}]"
            )
            for idx, text in enumerate(expected_originals_seq)
        ]

        queries_raw = raw_sess.get("forensic_queries", ())
        queries_seq = materialize_sequence(
            queries_raw, f"sessions[{s_idx}].forensic_queries", allow_empty=True
        )
        forensic_queries = [
            validate_non_empty_str(q, f"sessions[{s_idx}].forensic_queries[{idx}]")
            for idx, q in enumerate(queries_seq)
        ]

        normalized.append(
            {
                "session_id": sid,
                "domain_context": domain_ctx,
                "snapshots": coerced_snaps,
                "expected_originals": expected_originals,
                "forensic_queries": forensic_queries,
            }
        )

    return normalized


def _execute_core_compliance_pipeline(
    normalized: list[dict[str, Any]],
    *,
    compact: bool = True,
) -> dict[str, Any]:
    auditor = ReconciliationAuditor()
    session_reports: list[dict[str, Any]] = []
    total_snapshots = 0
    total_replays = 0
    total_joined_turns = 0
    total_marked_revisions = 0
    total_preserved_originals = 0
    total_expected_originals = 0
    total_expected_originals_recovered = 0
    total_audit_pass = 0
    total_reconstructed_match = 0
    total_forensic_queries = 0
    total_forensic_hits = 0
    total_historical_forensic_hits = 0

    with OccurrenceStore(
        ":memory:", summarizer=DeterministicExtractiveSummarizer()
    ) as store:
        for sess in normalized:
            sid = sess["session_id"]
            snapshots: list[list[HostMessage]] = sess["snapshots"]
            sess_replays = 0
            sess_joins = 0
            sess_marked = 0
            replay_noop_callbacks = 0

            for snap in snapshots:
                total_snapshots += 1
                receipt = store.ingest_turn(sid, snap)
                sess_replays += receipt.action_counts[EventClassification.REPLAY]
                sess_joins += receipt.action_counts[EventClassification.JOINED_TURN]
                sess_marked += receipt.action_counts[EventClassification.MARKED_REVISION]
                if (
                    receipt.created_uids == ()
                    and receipt.superseded_uids == ()
                    and receipt.host_view_length > 0
                ):
                    replay_noop_callbacks += 1

            compaction_info: dict[str, Any] = {
                "compacted": False,
                "context_item_count": len(store.get_active_occurrences(sid)),
                "max_dag_level": 0,
            }
            if compact and len(store.get_active_occurrences(sid)) >= 8:
                comp = store.compact_session(
                    sid,
                    leaf_chunk_size=4,
                    fanout=2,
                    active_tail_keep=4,
                    max_levels=3,
                )
                compaction_info = {
                    "compacted": True,
                    "context_item_count": comp.context_item_count,
                    "max_dag_level": comp.max_dag_level,
                    "summaries_created": len(comp.created_summary_ids),
                }

            final_view = snapshots[-1]
            audit = auditor.audit_session(store, sid, final_view)
            conflict_pairs = store.get_conflict_pairs(sid)
            all_rows = store.get_all_occurrences(sid)
            stored_contents = {r.content for r in all_rows}
            preserved_contents = {
                r.content for r in all_rows if r.preserved_conflict_original
            }

            expected_origs = sess["expected_originals"]
            recovered_origs = sum(
                1 for txt in expected_origs if txt in preserved_contents
            )
            if not expected_origs:
                # For caller-supplied sessions without explicit expected_originals,
                # check that every marked revision preserved its original occurrence.
                recovered_origs = sum(
                    1 for orig, _ in conflict_pairs if orig.preserved_conflict_original
                )
                expected_count = sess_marked
            else:
                expected_count = len(expected_origs)

            query_hits = 0
            historical_query_hits = 0
            for q in sess["forensic_queries"]:
                hits = store.grep(sid, q, regex=False, scope="all", active_only=False)
                if hits:
                    query_hits += 1
                    if any(not h.is_active for h in hits):
                        historical_query_hits += 1

            conflict_dossier = [
                {
                    "original_uid": orig.occurrence_uid,
                    "revision_uid": rev.occurrence_uid,
                    "original_sha256": orig.raw_sha256,
                    "revision_sha256": rev.raw_sha256,
                    "conflict_mark": rev.conflict_mark,
                    "origin_kind": rev.origin_kind,
                    "revision_number": rev.revision_number,
                    "original_preserved": orig.preserved_conflict_original,
                    "original_content": orig.content,
                    "revised_content": rev.content,
                }
                for orig, rev in conflict_pairs
            ]

            joined_superseded = sum(
                1
                for r in all_rows
                if r.lifecycle_state == LifecycleState.SUPERSEDED_JOIN
            )
            joined_active = sum(
                1
                for r in all_rows
                if r.origin_kind == OriginKind.JOINED_TURN and r.is_active
            )

            total_replays += sess_replays
            total_joined_turns += sess_joins
            total_marked_revisions += sess_marked
            total_preserved_originals += len(conflict_pairs)
            total_expected_originals += expected_count
            total_expected_originals_recovered += recovered_origs
            total_audit_pass += 1 if audit.passed else 0
            total_reconstructed_match += 1 if audit.reconstructed_match else 0
            total_forensic_queries += len(sess["forensic_queries"])
            total_forensic_hits += query_hits
            total_historical_forensic_hits += historical_query_hits

            session_reports.append(
                {
                    "session_id": sid,
                    "domain_context": copy.deepcopy(sess["domain_context"]),
                    "snapshots_ingested": len(snapshots),
                    "replay_noop_callbacks": replay_noop_callbacks,
                    "joined_turns_recorded": joined_active,
                    "pre_join_chunks_preserved": joined_superseded,
                    "marked_revisions": sess_marked,
                    "audit_verdict": audit.verdict,
                    "active_coverage_ratio": round(audit.active_coverage_ratio, 6),
                    "reconstructed_match": audit.reconstructed_match,
                    "raw_occurrence_count": audit.raw_occurrence_count,
                    "active_store_count": audit.active_store_count,
                    "stored_unique_messages": len(stored_contents),
                    "historical_forensic_hits": historical_query_hits,
                    "compaction": compaction_info,
                    "conflicts": conflict_dossier,
                }
            )

    n_sessions = len(normalized)
    preservation_rate = (
        round(total_expected_originals_recovered / total_expected_originals, 6)
        if total_expected_originals > 0
        else 1.0
    )
    forensic_recall = (
        round(total_forensic_hits / total_forensic_queries, 6)
        if total_forensic_queries > 0
        else 1.0
    )

    return {
        "sessions_processed": n_sessions,
        "snapshots_ingested": total_snapshots,
        "audit_pass_rate": round(total_audit_pass / n_sessions, 6),
        "reconstructed_parity_rate": round(total_reconstructed_match / n_sessions, 6),
        "replay_events_deduplicated": total_replays,
        "joined_turns_reconciled": total_joined_turns,
        "marked_revisions_recorded": total_marked_revisions,
        "preserved_conflict_originals": total_preserved_originals,
        "original_disclosure_preservation_rate": preservation_rate,
        "lost_original_disclosures": max(
            0, total_expected_originals - total_expected_originals_recovered
        ),
        "forensic_query_recall": forensic_recall,
        "historical_forensic_hits": total_historical_forensic_hits,
        "sessions": session_reports,
    }


def run_core_compliance_pipeline(
    sessions: Iterable[dict[str, Any]],
    *,
    compact: bool = True,
) -> dict[str, Any]:
    """Run the formal OccurrenceStore + ReconciliationAuditor compliance pipeline."""
    validate_bool(compact, "compact")
    normalized = _normalize_sessions_input(sessions)
    return _execute_core_compliance_pipeline(normalized, compact=compact)


def _execute_naive_slot_overwrite_baseline(
    normalized: list[dict[str, Any]],
    *,
    use_overwritten_fallback: bool = True,
) -> dict[str, Any]:
    total_expected_originals = 0
    total_preserved_originals = 0
    total_redundant_jitter_writes = 0
    total_slot_overwrites = 0
    total_active_matches = 0
    session_summaries: list[dict[str, Any]] = []

    conn = sqlite3.connect(":memory:")
    try:
        conn.row_factory = sqlite3.Row
        with conn:
            conn.execute(
                """
                CREATE TABLE naive_slots (
                    session_id TEXT NOT NULL,
                    slot_idx INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    raw_sha256 TEXT NOT NULL,
                    PRIMARY KEY (session_id, slot_idx)
                )
                """
            )

        for sess in normalized:
            sid = sess["session_id"]
            snapshots: list[list[HostMessage]] = sess["snapshots"]
            sess_overwrites = 0
            sess_jitter_writes = 0
            overwritten_originals: list[str] = []

            for snap in snapshots:
                with conn:
                    existing_rows = {
                        int(r["slot_idx"]): (
                            str(r["role"]),
                            str(r["content"]),
                            str(r["raw_sha256"]),
                        )
                        for r in conn.execute(
                            "SELECT slot_idx, role, content, raw_sha256 FROM naive_slots WHERE session_id = ?",
                            (sid,),
                        ).fetchall()
                    }
                    # Truncate extra slots when host view shrinks (e.g. join/undo)
                    if len(existing_rows) > len(snap):
                        conn.execute(
                            "DELETE FROM naive_slots WHERE session_id = ? AND slot_idx >= ?",
                            (sid, len(snap)),
                        )
                    for pos, msg in enumerate(snap):
                        raw_sha = compute_raw_sha256(msg.role, msg.content)
                        prev = existing_rows.get(pos)
                        if prev is None:
                            conn.execute(
                                "INSERT INTO naive_slots (session_id, slot_idx, role, content, raw_sha256) VALUES (?, ?, ?, ?, ?)",
                                (sid, pos, msg.role, msg.content, raw_sha),
                            )
                        elif prev[2] != raw_sha:
                            # Detect whether rewrite was merely CRLF/NFD/case jitter
                            prev_norm = unicodedata.normalize(
                                "NFC", prev[1].replace("\r\n", "\n").replace("\r", "\n")
                            )
                            cur_norm = unicodedata.normalize(
                                "NFC", msg.content.replace("\r\n", "\n").replace("\r", "\n")
                            )
                            if (
                                prev[0].strip().lower() == msg.role.strip().lower()
                                and prev_norm == cur_norm
                            ):
                                sess_jitter_writes += 1
                            else:
                                sess_overwrites += 1
                                if prev[1] not in overwritten_originals:
                                    overwritten_originals.append(prev[1])
                            conn.execute(
                                "INSERT OR REPLACE INTO naive_slots (session_id, slot_idx, role, content, raw_sha256) VALUES (?, ?, ?, ?, ?)",
                                (sid, pos, msg.role, msg.content, raw_sha),
                            )

            final_rows = conn.execute(
                "SELECT role, content FROM naive_slots WHERE session_id = ? ORDER BY slot_idx ASC",
                (sid,),
            ).fetchall()
            stored_texts = {str(r["content"]) for r in final_rows}
            final_snap = snapshots[-1]
            active_aligned = len(final_rows) == len(final_snap) and all(
                str(r["content"]) == m.content
                for r, m in zip(final_rows, final_snap)
            )
            if active_aligned:
                total_active_matches += 1

            expected_origs = (
                sess["expected_originals"]
                if (sess["expected_originals"] or not use_overwritten_fallback)
                else overwritten_originals
            )
            kept = sum(1 for txt in expected_origs if txt in stored_texts)
            total_expected_originals += len(expected_origs)
            total_preserved_originals += kept
            total_slot_overwrites += sess_overwrites
            total_redundant_jitter_writes += sess_jitter_writes

            session_summaries.append(
                {
                    "session_id": sid,
                    "active_rows": len(final_rows),
                    "active_aligned": active_aligned,
                    "in_place_overwrites": sess_overwrites,
                    "redundant_jitter_writes": sess_jitter_writes,
                    "preserved_originals": kept,
                    "lost_originals": len(expected_origs) - kept,
                    "conflict_marks_recorded": 0,
                }
            )
    finally:
        conn.close()

    n_sessions = len(normalized)
    preservation_rate = (
        round(total_preserved_originals / total_expected_originals, 6)
        if total_expected_originals > 0
        else 1.0
    )
    return {
        "sessions_processed": n_sessions,
        "active_alignment_rate": round(total_active_matches / n_sessions, 6),
        "preserved_conflict_originals": total_preserved_originals,
        "original_disclosure_preservation_rate": preservation_rate,
        "lost_original_disclosures": max(
            0, total_expected_originals - total_preserved_originals
        ),
        "in_place_overwrites": total_slot_overwrites,
        "redundant_jitter_writes": total_redundant_jitter_writes,
        "conflict_marks_recorded": 0,
        "sessions": session_summaries,
    }


def run_naive_slot_overwrite_baseline(
    sessions: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Fair SQLite slot-overwrite baseline mirroring standard naive memory plugins.

    Persists the latest host snapshot per session by slot index using exact raw
    SHA-256 comparison and ``INSERT OR REPLACE`` overwrites. Achieves final active
    view alignment, but permanently overwrites pre-edit disclosures, drops
    pre-join raw chunks, records zero conflict marks, and triggers redundant
    database writes on CRLF/Unicode NFD transport jitter.
    """
    normalized = _normalize_sessions_input(sessions)
    return _execute_naive_slot_overwrite_baseline(normalized)


def run_use_case(
    seed: int = 42,
    *,
    session_count: int = 4,
    turns_per_session: int = 10,
    sessions: Optional[Iterable[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Execute the compliance forensics pipeline and compare against the naive baseline."""
    validate_int(seed, "seed")
    validate_int(session_count, "session_count", min_value=1, max_value=50)
    validate_int(turns_per_session, "turns_per_session", min_value=6, max_value=60)
    if sessions is None:
        workload = generate_compliance_sessions(
            seed=seed,
            session_count=session_count,
            turns_per_session=turns_per_session,
        )
        normalized = _normalize_sessions_input(workload)
    else:
        normalized = _normalize_sessions_input(sessions)

    core_result = _execute_core_compliance_pipeline(normalized, compact=True)
    # Keep custom-session baseline evaluation symmetric when expected_originals is omitted
    baseline_input = normalized
    if any(not s["expected_originals"] for s in normalized):
        conflicts_by_sid = {
            s["session_id"]: [c["original_content"] for c in s["conflicts"]]
            for s in core_result["sessions"]
        }
        baseline_input = [
            {
                **s,
                "expected_originals": (
                    s["expected_originals"]
                    if s["expected_originals"]
                    else conflicts_by_sid.get(s["session_id"], [])
                ),
            }
            for s in normalized
        ]
    baseline_result = _execute_naive_slot_overwrite_baseline(
        baseline_input, use_overwritten_fallback=False
    )

    preservation_gain = round(
        core_result["original_disclosure_preservation_rate"]
        - baseline_result["original_disclosure_preservation_rate"],
        6,
    )

    metrics = {
        "sessions_processed": core_result["sessions_processed"],
        "snapshots_ingested": core_result["snapshots_ingested"],
        "audit_pass_rate": core_result["audit_pass_rate"],
        "reconstructed_parity_rate": core_result["reconstructed_parity_rate"],
        "original_disclosure_preservation_rate": core_result[
            "original_disclosure_preservation_rate"
        ],
        "baseline_disclosure_preservation_rate": baseline_result[
            "original_disclosure_preservation_rate"
        ],
        "disclosure_preservation_gain": preservation_gain,
        "lost_original_disclosures": core_result["lost_original_disclosures"],
        "baseline_lost_original_disclosures": baseline_result[
            "lost_original_disclosures"
        ],
        "marked_revisions_recorded": core_result["marked_revisions_recorded"],
        "joined_turns_reconciled": core_result["joined_turns_reconciled"],
        "replay_events_deduplicated": core_result["replay_events_deduplicated"],
        "baseline_redundant_jitter_writes": baseline_result["redundant_jitter_writes"],
        "forensic_query_recall": core_result["forensic_query_recall"],
        "historical_forensic_hits": core_result["historical_forensic_hits"],
    }

    digest_payload = "|".join(
        f"{s['session_id']}:{s['audit_verdict']}:{len(s['conflicts'])}:{s['raw_occurrence_count']}"
        for s in core_result["sessions"]
    )
    deterministic_fingerprint = hashlib.sha256(
        digest_payload.encode("utf-8")
    ).hexdigest()[:16]

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "seed": seed,
            "fingerprint": deterministic_fingerprint,
            "core_pipeline": core_result,
            "naive_baseline": baseline_result,
        },
    }
