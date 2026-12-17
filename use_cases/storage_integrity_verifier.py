"""Use Case 3: Multi-Session Storage Integrity Triage & Fault Localization.

Audits a fleet of compacted agent-memory sessions combining healthy complex
histories (replays, joined turns, undo/retry branches, marked revisions, and
multi-level DAG compaction) with persisted storage corruptions across all five
canonical discrepancy classes—including same-length silent overwrites, stripped
conflict marks, broken summary edges, and count-balanced lost+duplicate faults.

Compares ``ReconciliationAuditor`` against a realistic lightweight row-count /
position / role-sequence health checker to quantify detection recall, exact
discrepancy-code localization, and zero false-positive rate.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta, timezone
import hashlib
import random
from typing import Any, Optional

from lossless_auditor import (
    DeterministicExtractiveSummarizer,
    DiscrepancyCode,
    HostMessage,
    LifecycleState,
    OccurrenceStore,
    ReconciliationAuditor,
    canonical_role,
)
from ._validation import (
    coerce_host_message,
    host_message_to_dict,
    materialize_sequence,
    validate_int,
    validate_non_empty_str,
)

SLUG = "storage_integrity_verifier"
TITLE = "Multi-Session Storage Integrity Triage & Fault Localization"
SUMMARY = (
    "Audits a fleet of compacted agent-memory sessions to localize all five "
    "discrepancy classes, including count-balanced and same-length corruptions "
    "missed by row-count checks, with zero false positives on healthy histories."
)

SUPPORTED_FAULT_MODES: tuple[str, ...] = (
    "lost_row",
    "silent_duplicate",
    "unmarked_mutation_tamper",
    "unmarked_mutation_stripped_mark",
    "orphan_active_row",
    "broken_summary_link",
    "balanced_lost_and_duplicate",
)

# Exact discrepancy code sets emitted on OccurrenceStore sessions (out-of-band
# active_projection corruptions also invalidate context_items manifest parity).
FAULT_EXPECTED_CODES: dict[str, tuple[str, ...]] = {
    "none": (),
    "lost_row": (DiscrepancyCode.LOST_ROW, DiscrepancyCode.BROKEN_SUMMARY_LINK),
    "silent_duplicate": (
        DiscrepancyCode.SILENT_DUPLICATE,
        DiscrepancyCode.BROKEN_SUMMARY_LINK,
    ),
    "unmarked_mutation_tamper": (DiscrepancyCode.UNMARKED_MUTATION,),
    "unmarked_mutation_stripped_mark": (DiscrepancyCode.UNMARKED_MUTATION,),
    "orphan_active_row": (
        DiscrepancyCode.ORPHAN_ACTIVE_ROW,
        DiscrepancyCode.BROKEN_SUMMARY_LINK,
    ),
    "broken_summary_link": (DiscrepancyCode.BROKEN_SUMMARY_LINK,),
    "balanced_lost_and_duplicate": (
        DiscrepancyCode.LOST_ROW,
        DiscrepancyCode.SILENT_DUPLICATE,
        DiscrepancyCode.BROKEN_SUMMARY_LINK,
    ),
}


def _iso_ts(base: datetime, minutes: int) -> str:
    return (base + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")


def _build_session_snapshots(
    session_id: str,
    *,
    turns: int,
    rng: random.Random,
    base_time: datetime,
    include_edit: bool,
    include_undo: bool,
    include_join: bool,
) -> list[list[dict[str, Any]]]:
    snapshots: list[list[dict[str, Any]]] = []
    view: list[HostMessage] = []
    minute_cursor = 0

    for t in range(1, turns + 1):
        minute_cursor += 2
        val = 100 + rng.randint(10, 899)
        u_msg = HostMessage(
            role="user",
            content=f"Session {session_id} turn {t}: verify shard_{t % 4} quota={val}.",
            host_id=f"{session_id}_u_{t:02d}",
            timestamp=_iso_ts(base_time, minute_cursor),
            metadata={"turn": t},
        )
        a_msg = HostMessage(
            role="assistant",
            content=f"Session {session_id} turn {t}: shard_{t % 4} quota={val} state=OK01.",
            host_id=f"{session_id}_a_{t:02d}",
            timestamp=_iso_ts(base_time, minute_cursor + 1),
            metadata={"turn": t},
        )
        view.extend([u_msg, a_msg])
        snapshots.append([host_message_to_dict(m) for m in view])

        if t == 2:
            # Legitimate replay callback
            snapshots.append([host_message_to_dict(m) for m in view])

    if include_join:
        minute_cursor += 2
        u_j = HostMessage(
            role="user",
            content=f"Session {session_id}: emit two-part replica health report.",
            host_id=f"{session_id}_u_join",
            timestamp=_iso_ts(base_time, minute_cursor),
        )
        p1 = HostMessage(
            role="assistant",
            content=f"Replica A ({session_id}): checksum verified clean.",
            host_id=f"{session_id}_a_join_p1",
            timestamp=_iso_ts(base_time, minute_cursor + 1),
        )
        p2 = HostMessage(
            role="assistant",
            content=f"Replica B ({session_id}): wal lag 0ms.",
            host_id=f"{session_id}_a_join_p2",
            timestamp=_iso_ts(base_time, minute_cursor + 1),
        )
        view.extend([u_j, p1, p2])
        snapshots.append([host_message_to_dict(m) for m in view])

        joined = HostMessage(
            role="assistant",
            content=f"{p1.content}\n{p2.content}",
            host_id=f"{session_id}_a_join_merged",
            timestamp=_iso_ts(base_time, minute_cursor + 1),
        )
        view = view[:-2] + [joined]
        snapshots.append([host_message_to_dict(m) for m in view])

    if include_undo:
        # Roll back last turn (2 messages) and append a fresh retried turn
        minute_cursor += 10
        view = view[:-2]
        snapshots.append([host_message_to_dict(m) for m in view])
        view.append(
            HostMessage(
                role="user",
                content=f"Session {session_id} retry: re-check sealed snapshot manifest.",
                host_id=f"{session_id}_u_retry",
                timestamp=_iso_ts(base_time, minute_cursor),
            )
        )
        view.append(
            HostMessage(
                role="assistant",
                content=f"Session {session_id} retry: manifest sealed state=OK02.",
                host_id=f"{session_id}_a_retry",
                timestamp=_iso_ts(base_time, minute_cursor + 1),
            )
        )
        snapshots.append([host_message_to_dict(m) for m in view])

    if include_edit and len(view) >= 4:
        edit_idx = 3
        orig = view[edit_idx]
        view[edit_idx] = HostMessage(
            role=orig.role,
            content=orig.content.replace("state=OK01", "state=ED01")
            if "state=OK01" in orig.content
            else orig.content + " [REV]",
            host_id=orig.host_id,
            timestamp=None,
            metadata={"edited": True},
        )
        snapshots.append([host_message_to_dict(m) for m in view])

    return snapshots


def build_fleet_scenarios(
    seed: int = 42,
    healthy_sessions: int = 3,
    turns_per_session: int = 10,
    fault_modes: Optional[Iterable[str]] = None,
) -> list[dict[str, Any]]:
    """Build deterministic multi-session fleet audit scenarios (healthy + faulty)."""
    validate_int(seed, "seed")
    validate_int(healthy_sessions, "healthy_sessions", min_value=0, max_value=30)
    validate_int(turns_per_session, "turns_per_session", min_value=6, max_value=40)

    if fault_modes is None:
        resolved_faults = list(SUPPORTED_FAULT_MODES)
    else:
        raw_modes = materialize_sequence(fault_modes, "fault_modes", allow_empty=True)
        resolved_faults = []
        for idx, mode in enumerate(raw_modes):
            m_str = validate_non_empty_str(mode, f"fault_modes[{idx}]")
            if m_str not in SUPPORTED_FAULT_MODES:
                raise ValueError(
                    f"Unsupported fault mode {m_str!r}; expected one of {SUPPORTED_FAULT_MODES}"
                )
            resolved_faults.append(m_str)

    if healthy_sessions == 0 and not resolved_faults:
        raise ValueError(
            "Fleet must contain at least one healthy session or at least one fault mode"
        )

    rng = random.Random(seed)
    base_time = datetime(2026, 8, 1, 8, 0, 0, tzinfo=timezone.utc)
    scenarios: list[dict[str, Any]] = []

    for h_idx in range(healthy_sessions):
        sid = f"healthy_{seed}_{h_idx + 1:02d}"
        snaps = _build_session_snapshots(
            sid,
            turns=turns_per_session,
            rng=rng,
            base_time=base_time + timedelta(hours=h_idx),
            include_edit=True,
            include_undo=True,
            include_join=True,
        )
        scenarios.append(
            {
                "session_id": sid,
                "injected_fault": "none",
                "expected_verdict": "PASS",
                "expected_codes": [],
                "snapshots": snaps,
            }
        )

    for f_idx, fault in enumerate(resolved_faults):
        sid = f"fault_{seed}_{f_idx + 1:02d}_{fault}"
        snaps = _build_session_snapshots(
            sid,
            turns=turns_per_session,
            rng=rng,
            base_time=base_time + timedelta(hours=healthy_sessions + f_idx + 1),
            include_edit=(fault == "unmarked_mutation_stripped_mark"),
            include_undo=(fault == "orphan_active_row"),
            include_join=False,
        )
        scenarios.append(
            {
                "session_id": sid,
                "injected_fault": fault,
                "expected_verdict": "FAIL",
                "expected_codes": list(FAULT_EXPECTED_CODES[fault]),
                "snapshots": snaps,
            }
        )

    return scenarios


def _normalize_scenarios(scenarios: Iterable[Any]) -> list[dict[str, Any]]:
    raw_list = materialize_sequence(scenarios, "scenarios", allow_empty=False)
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(raw_list):
        if not isinstance(item, Mapping):
            raise TypeError(
                f"scenarios[{idx}] must be a mapping, got {type(item).__name__}"
            )
        if "session_id" not in item or "snapshots" not in item:
            raise ValueError(
                f"scenarios[{idx}] must include 'session_id' and 'snapshots'"
            )
        sid = validate_non_empty_str(
            item["session_id"], f"scenarios[{idx}].session_id"
        )
        if sid in seen_ids:
            raise ValueError(f"Duplicate session_id in scenarios: {sid!r}")
        seen_ids.add(sid)

        fault = item.get("injected_fault", "none")
        fault_str = validate_non_empty_str(
            fault, f"scenarios[{idx}].injected_fault"
        )
        if fault_str != "none" and fault_str not in SUPPORTED_FAULT_MODES:
            raise ValueError(
                f"scenarios[{idx}].injected_fault {fault_str!r} unsupported"
            )

        raw_snaps = materialize_sequence(
            item["snapshots"], f"scenarios[{idx}].snapshots", allow_empty=False
        )
        coerced_snaps: list[list[HostMessage]] = []
        for s_i, snap in enumerate(raw_snaps):
            msgs = materialize_sequence(
                snap, f"scenarios[{idx}].snapshots[{s_i}]", allow_empty=True
            )
            coerced_snaps.append(
                [
                    coerce_host_message(
                        m, f"scenarios[{idx}].snapshots[{s_i}][{m_i}]"
                    )
                    for m_i, m in enumerate(msgs)
                ]
            )

        expected_verdict = item.get(
            "expected_verdict", "PASS" if fault_str == "none" else "FAIL"
        )
        verdict_str = validate_non_empty_str(
            expected_verdict, f"scenarios[{idx}].expected_verdict"
        )
        if verdict_str not in ("PASS", "FAIL"):
            raise ValueError(
                f"scenarios[{idx}].expected_verdict must be 'PASS' or 'FAIL', got {verdict_str!r}"
            )

        raw_codes = item.get("expected_codes", FAULT_EXPECTED_CODES[fault_str])
        codes_seq = materialize_sequence(
            raw_codes, f"scenarios[{idx}].expected_codes", allow_empty=True
        )
        expected_codes: list[str] = []
        for c_i, code in enumerate(codes_seq):
            c_str = validate_non_empty_str(
                code, f"scenarios[{idx}].expected_codes[{c_i}]"
            )
            if c_str not in DiscrepancyCode.ALL:
                raise ValueError(
                    f"scenarios[{idx}].expected_codes[{c_i}] {c_str!r} is not a valid DiscrepancyCode"
                )
            if c_str not in expected_codes:
                expected_codes.append(c_str)
        if verdict_str == "FAIL" and not expected_codes:
            raise ValueError(
                f"scenarios[{idx}].expected_codes must be non-empty when expected_verdict is 'FAIL'"
            )
        if verdict_str == "PASS" and (fault_str != "none" or expected_codes):
            raise ValueError(
                f"scenarios[{idx}].expected_verdict cannot be 'PASS' when injected_fault != 'none' or expected_codes is non-empty"
            )

        normalized.append(
            {
                "session_id": sid,
                "injected_fault": fault_str,
                "expected_verdict": verdict_str,
                "expected_codes": expected_codes,
                "snapshots": coerced_snaps,
            }
        )
    return normalized


def _apply_storage_fault(
    store: OccurrenceStore, session_id: str, fault: str
) -> None:
    if fault == "none":
        return

    active = store.get_active_occurrences(session_id)
    if not active:
        raise ValueError(
            f"Cannot inject fault {fault!r} into session {session_id!r} with 0 active rows"
        )

    if fault == "lost_row":
        victim = active[len(active) // 2]
        with store.conn:
            store.conn.execute(
                "UPDATE active_projection SET is_active = 0, active_position = NULL WHERE occurrence_uid = ?",
                (victim.occurrence_uid,),
            )
        return

    if fault == "silent_duplicate":
        src = active[1 if len(active) > 1 else 0]
        dup_uid = f"{src.occurrence_uid}_phantom"
        with store.conn:
            next_seq = int(
                store.conn.execute(
                    "SELECT COALESCE(MAX(seq_num), 0) + 1 FROM occurrences WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]
            )
            store.conn.execute(
                """
                INSERT INTO occurrences (
                    occurrence_uid, session_id, seq_num, ack_epoch_created,
                    observed_position, role, content, host_id, host_timestamp,
                    raw_sha256, canonical_sha256, origin_kind, conflict_mark,
                    revises_uid, parent_uids_json, revision_number, metadata_json
                )
                SELECT ?, session_id, ?, ack_epoch_created,
                       observed_position, role, content, host_id, host_timestamp,
                       raw_sha256, canonical_sha256, origin_kind, conflict_mark,
                       revises_uid, parent_uids_json, revision_number, metadata_json
                FROM occurrences WHERE occurrence_uid = ?
                """,
                (dup_uid, next_seq, src.occurrence_uid),
            )
            store.conn.execute(
                """
                INSERT INTO active_projection (
                    occurrence_uid, session_id, is_active, active_position,
                    lifecycle_state, superseded_by_uid, preserved_conflict_original,
                    updated_ack_epoch
                ) VALUES (?, ?, 1, ?, 'active', NULL, 0, 999)
                """,
                (dup_uid, session_id, src.active_position),
            )
        return

    if fault == "unmarked_mutation_tamper":
        # Same-length in-place tamper: keeps row count, positions, roles, and byte length identical
        victim = active[min(3, len(active) - 1)]
        if "OK01" in victim.content:
            tampered = victim.content.replace("OK01", "XX99", 1)
        elif victim.content:
            replacement_ch = "Z" if victim.content[0] != "Z" else "Y"
            tampered = replacement_ch + victim.content[1:]
        else:
            tampered = "X"
        with store.conn:
            store.conn.execute(
                "UPDATE occurrences SET content = ? WHERE occurrence_uid = ?",
                (tampered, victim.occurrence_uid),
            )
        return

    if fault == "unmarked_mutation_stripped_mark":
        marked = [r for r in active if r.conflict_mark is not None]
        target = marked[0] if marked else active[min(3, len(active) - 1)]
        with store.conn:
            if marked:
                store.conn.execute(
                    "UPDATE occurrences SET conflict_mark = NULL WHERE occurrence_uid = ?",
                    (target.occurrence_uid,),
                )
            else:
                store.conn.execute(
                    "UPDATE occurrences SET origin_kind = 'MARKED_REVISION', conflict_mark = NULL WHERE occurrence_uid = ?",
                    (target.occurrence_uid,),
                )
        return

    if fault == "orphan_active_row":
        all_rows = store.get_all_occurrences(session_id)
        inactive = [r for r in all_rows if not r.is_active]
        if not inactive:
            raise ValueError(
                f"Session {session_id!r} has no inactive rows for orphan_active_row fault"
            )
        active_host_ids = {r.host_id for r in active if r.host_id is not None}
        rolled_back_distinct = [
            r
            for r in inactive
            if r.lifecycle_state
            in (LifecycleState.ROLLED_BACK, LifecycleState.SUPERSEDED_RETRY)
            and (r.host_id is None or r.host_id not in active_host_ids)
        ]
        rolled_back_any = [
            r
            for r in inactive
            if r.lifecycle_state
            in (LifecycleState.ROLLED_BACK, LifecycleState.SUPERSEDED_RETRY)
        ]
        non_colliding = [
            r
            for r in inactive
            if r.host_id is None or r.host_id not in active_host_ids
        ]
        target = (
            rolled_back_distinct[0]
            if rolled_back_distinct
            else (
                rolled_back_any[0]
                if rolled_back_any
                else (non_colliding[0] if non_colliding else inactive[0])
            )
        )
        with store.conn:
            store.conn.execute(
                "UPDATE active_projection SET is_active = 1, active_position = ? WHERE occurrence_uid = ?",
                (len(active), target.occurrence_uid),
            )
        return

    if fault == "broken_summary_link":
        l1_nodes = [
            s
            for s in store.get_summary_nodes(session_id, active_only=True)
            if s.level == 1
        ]
        if not l1_nodes:
            raise ValueError(
                f"Session {session_id!r} has no active summary nodes for broken_summary_link fault"
            )
        with store.conn:
            store.conn.execute(
                "UPDATE summary_edges SET target_id = 'occ_dangling_missing_999' WHERE parent_summary_id = ? AND ord = 0",
                (l1_nodes[0].summary_id,),
            )
        return

    if fault == "balanced_lost_and_duplicate":
        # Deactivate an active assistant row at slot k and place a phantom copy of
        # an earlier assistant row at slot k: preserves row count, contiguous
        # active_positions 0..N-1, and exact role sequence!
        assistant_rows = [
            r for r in active if canonical_role(r.role) == "assistant"
        ]
        if len(assistant_rows) < 2:
            raise ValueError(
                f"Session {session_id!r} needs >= 2 assistant rows for balanced_lost_and_duplicate"
            )
        src = assistant_rows[0]
        victim = assistant_rows[-1]
        dup_uid = f"{src.occurrence_uid}_balanced_dup"
        with store.conn:
            next_seq = int(
                store.conn.execute(
                    "SELECT COALESCE(MAX(seq_num), 0) + 1 FROM occurrences WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]
            )
            store.conn.execute(
                "UPDATE active_projection SET is_active = 0, active_position = NULL WHERE occurrence_uid = ?",
                (victim.occurrence_uid,),
            )
            store.conn.execute(
                """
                INSERT INTO occurrences (
                    occurrence_uid, session_id, seq_num, ack_epoch_created,
                    observed_position, role, content, host_id, host_timestamp,
                    raw_sha256, canonical_sha256, origin_kind, conflict_mark,
                    revises_uid, parent_uids_json, revision_number, metadata_json
                )
                SELECT ?, session_id, ?, ack_epoch_created,
                       ?, role, content, host_id, host_timestamp,
                       raw_sha256, canonical_sha256, origin_kind, conflict_mark,
                       revises_uid, parent_uids_json, revision_number, metadata_json
                FROM occurrences WHERE occurrence_uid = ?
                """,
                (dup_uid, next_seq, victim.active_position, src.occurrence_uid),
            )
            store.conn.execute(
                """
                INSERT INTO active_projection (
                    occurrence_uid, session_id, is_active, active_position,
                    lifecycle_state, superseded_by_uid, preserved_conflict_original,
                    updated_ack_epoch
                ) VALUES (?, ?, 1, ?, 'active', NULL, 0, 999)
                """,
                (dup_uid, session_id, victim.active_position),
            )
        return

    raise ValueError(f"Unsupported fault mode: {fault!r}")


class PreparedFleet:
    """Populated in-memory OccurrenceStore fleet ready for repeated read-only audits."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self.entries = entries

    def close(self) -> None:
        for entry in self.entries:
            store = entry.get("store")
            if store is not None:
                store.close()
                entry["store"] = None

    def __enter__(self) -> "PreparedFleet":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def prepare_fleet_stores(scenarios: Iterable[dict[str, Any]]) -> PreparedFleet:
    """Ingest, compact, and inject declared faults into isolated OccurrenceStores."""
    normalized = _normalize_scenarios(scenarios)
    entries: list[dict[str, Any]] = []
    try:
        for sc in normalized:
            sid = sc["session_id"]
            store = OccurrenceStore(
                ":memory:", summarizer=DeterministicExtractiveSummarizer()
            )
            for snap in sc["snapshots"]:
                store.ingest_turn(sid, snap)
            if len(store.get_active_occurrences(sid)) >= 8:
                store.compact_session(
                    sid,
                    leaf_chunk_size=4,
                    fanout=2,
                    active_tail_keep=4,
                    max_levels=3,
                )
            _apply_storage_fault(store, sid, sc["injected_fault"])
            entries.append(
                {
                    "session_id": sid,
                    "injected_fault": sc["injected_fault"],
                    "expected_verdict": sc["expected_verdict"],
                    "expected_codes": list(sc["expected_codes"]),
                    "final_host_view": list(sc["snapshots"][-1]),
                    "store": store,
                }
            )
    except Exception:
        for entry in entries:
            if entry.get("store") is not None:
                entry["store"].close()
        raise
    return PreparedFleet(entries)


def _compute_fleet_classification_metrics(
    per_session: list[dict[str, Any]],
) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    exact_code_hits = 0
    faulty_total = 0

    for row in per_session:
        expected_fail = row["expected_verdict"] == "FAIL"
        observed_fail = row["observed_verdict"] == "FAIL"
        if expected_fail:
            faulty_total += 1
            if observed_fail:
                tp += 1
            else:
                fn += 1
            expected_set = set(row["expected_codes"])
            observed_set = set(row["detected_codes"])
            if observed_fail and expected_set and expected_set == observed_set:
                exact_code_hits += 1
        else:
            if observed_fail:
                fp += 1
            else:
                tn += 1

    precision = round(tp / (tp + fp), 6) if (tp + fp) > 0 else 1.0
    recall = round(tp / (tp + fn), 6) if (tp + fn) > 0 else 1.0
    f1 = (
        round((2.0 * precision * recall) / (precision + recall), 6)
        if (precision + recall) > 0
        else 0.0
    )
    fpr = round(fp / (fp + tn), 6) if (fp + tn) > 0 else 0.0
    exact_localization = (
        round(exact_code_hits / faulty_total, 6) if faulty_total > 0 else 1.0
    )

    return {
        "sessions_audited": len(per_session),
        "healthy_sessions": tn + fp,
        "faulty_sessions": faulty_total,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "fault_detection_precision": precision,
        "fault_detection_recall": recall,
        "fault_detection_f1": f1,
        "false_positive_rate": fpr,
        "exact_code_localization_rate": exact_localization,
    }


def audit_prepared_fleet(prepared: PreparedFleet) -> dict[str, Any]:
    """Run ReconciliationAuditor across every populated session in PreparedFleet."""
    if not isinstance(prepared, PreparedFleet):
        raise TypeError(
            f"prepared must be a PreparedFleet, got {type(prepared).__name__}"
        )
    auditor = ReconciliationAuditor()
    per_session: list[dict[str, Any]] = []
    taxonomy_totals: dict[str, int] = {code: 0 for code in DiscrepancyCode.ALL}

    for entry in prepared.entries:
        store: Optional[OccurrenceStore] = entry["store"]
        if store is None:
            raise ValueError("PreparedFleet has been closed and cannot be audited")
        sid: str = entry["session_id"]
        final_view: list[HostMessage] = entry["final_host_view"]
        report = auditor.audit_session(store, sid, final_view)
        code_counts = report.counts_by_code()
        detected_codes = [c for c in DiscrepancyCode.ALL if code_counts[c] > 0]
        for code, cnt in code_counts.items():
            taxonomy_totals[code] += cnt

        per_session.append(
            {
                "session_id": sid,
                "injected_fault": entry["injected_fault"],
                "expected_verdict": entry["expected_verdict"],
                "observed_verdict": report.verdict,
                "expected_codes": list(entry["expected_codes"]),
                "detected_codes": detected_codes,
                "discrepancy_counts": code_counts,
                "active_coverage_ratio": round(report.active_coverage_ratio, 6),
                "reconstructed_match": report.reconstructed_match,
            }
        )

    summary = _compute_fleet_classification_metrics(per_session)
    summary["taxonomy_totals"] = taxonomy_totals
    summary["sessions"] = per_session
    return summary


def naive_audit_prepared_fleet(prepared: PreparedFleet) -> dict[str, Any]:
    """Fair lightweight baseline checking active row counts, slots, roles, and summary presence."""
    if not isinstance(prepared, PreparedFleet):
        raise TypeError(
            f"prepared must be a PreparedFleet, got {type(prepared).__name__}"
        )
    per_session: list[dict[str, Any]] = []

    for entry in prepared.entries:
        store: Optional[OccurrenceStore] = entry["store"]
        if store is None:
            raise ValueError("PreparedFleet has been closed and cannot be audited")
        sid: str = entry["session_id"]
        host_msgs: list[HostMessage] = entry["final_host_view"]

        rows = store.conn.execute(
            """
            SELECT p.active_position, o.role
            FROM active_projection p
            JOIN occurrences o ON o.occurrence_uid = p.occurrence_uid
            WHERE p.session_id = ? AND p.is_active = 1
            ORDER BY p.active_position ASC, o.seq_num ASC
            """,
            (sid,),
        ).fetchall()

        issues: list[str] = []
        if len(rows) != len(host_msgs):
            issues.append("ROW_COUNT_MISMATCH")
        else:
            for expected_pos, (row, h_msg) in enumerate(zip(rows, host_msgs)):
                if row["active_position"] != expected_pos:
                    issues.append("POSITION_MISMATCH")
                    break
                if canonical_role(str(row["role"])) != canonical_role(h_msg.role):
                    issues.append("ROLE_MISMATCH")
                    break

        active_sum_row = store.conn.execute(
            "SELECT COALESCE(MIN(leaf_count), 1) AS min_leaves FROM summary_nodes WHERE session_id = ? AND status = 'active'",
            (sid,),
        ).fetchone()
        if int(active_sum_row["min_leaves"]) <= 0:
            issues.append("EMPTY_SUMMARY_NODE")

        verdict = "PASS" if not issues else "FAIL"
        per_session.append(
            {
                "session_id": sid,
                "injected_fault": entry["injected_fault"],
                "expected_verdict": entry["expected_verdict"],
                "observed_verdict": verdict,
                "expected_codes": list(entry["expected_codes"]),
                "detected_codes": issues,
            }
        )

    summary = _compute_fleet_classification_metrics(per_session)
    summary["sessions"] = per_session
    return summary


def run_use_case(
    seed: int = 42,
    *,
    healthy_sessions: int = 3,
    turns_per_session: int = 10,
    fault_modes: Optional[Iterable[str]] = None,
    scenarios: Optional[Iterable[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Build and audit a multi-session memory fleet against the row-count baseline."""
    validate_int(seed, "seed")
    validate_int(healthy_sessions, "healthy_sessions", min_value=0, max_value=30)
    validate_int(turns_per_session, "turns_per_session", min_value=6, max_value=40)
    validated_fault_modes: Optional[list[str]] = None
    if fault_modes is not None:
        raw_modes = materialize_sequence(fault_modes, "fault_modes", allow_empty=True)
        validated_fault_modes = []
        for idx, mode in enumerate(raw_modes):
            m_str = validate_non_empty_str(mode, f"fault_modes[{idx}]")
            if m_str not in SUPPORTED_FAULT_MODES:
                raise ValueError(
                    f"Unsupported fault mode {m_str!r}; expected one of {SUPPORTED_FAULT_MODES}"
                )
            validated_fault_modes.append(m_str)

    if scenarios is None:
        fleet_scenarios = build_fleet_scenarios(
            seed=seed,
            healthy_sessions=healthy_sessions,
            turns_per_session=turns_per_session,
            fault_modes=validated_fault_modes,
        )
    else:
        fleet_scenarios = _normalize_scenarios(scenarios)

    with prepare_fleet_stores(fleet_scenarios) as prepared:
        core_audit = audit_prepared_fleet(prepared)
        baseline_audit = naive_audit_prepared_fleet(prepared)

    recall_gain = round(
        core_audit["fault_detection_recall"]
        - baseline_audit["fault_detection_recall"],
        6,
    )

    metrics = {
        "sessions_audited": core_audit["sessions_audited"],
        "healthy_sessions": core_audit["healthy_sessions"],
        "faulty_sessions": core_audit["faulty_sessions"],
        "fault_detection_precision": core_audit["fault_detection_precision"],
        "fault_detection_recall": core_audit["fault_detection_recall"],
        "fault_detection_f1": core_audit["fault_detection_f1"],
        "false_positive_rate": core_audit["false_positive_rate"],
        "exact_code_localization_rate": core_audit["exact_code_localization_rate"],
        "baseline_detection_recall": baseline_audit["fault_detection_recall"],
        "baseline_false_negatives": baseline_audit["false_negatives"],
        "detection_recall_gain": recall_gain,
    }

    fp_parts = [
        f"{s['session_id']}:{s['observed_verdict']}:{','.join(s['detected_codes'])}"
        for s in core_audit["sessions"]
    ]
    fingerprint = hashlib.sha256("|".join(fp_parts).encode("utf-8")).hexdigest()[:16]

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "seed": seed,
            "fingerprint": fingerprint,
            "core_reconciliation_auditor": core_audit,
            "naive_row_count_baseline": baseline_audit,
        },
    }
