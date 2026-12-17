"""Deterministic host-transcript vs memory-store reconciliation auditor.

Verifies 1-to-1 active occurrence coverage, immutable hash commitments,
doubt-favors-marked-copy conflict preservation, rollback hygiene, and
hierarchical summary compaction DAG ``lcm_expand`` integrity.

Discrepancy taxonomy:
- ``LOST_ROW``: host transcript message missing from active store projection
- ``SILENT_DUPLICATE``: duplicate active rows mapped to a single host occurrence
- ``UNMARKED_MUTATION``: in-place content tamper, stale unedited slot, missing
  ``DOUBT_MARKED_COPY`` tag, or missing preserved original occurrence
- ``ORPHAN_ACTIVE_ROW``: active store row absent from host view (e.g. un-rolled-back undo)
- ``BROKEN_SUMMARY_LINK``: missing/cyclic/corrupted summary DAG edge or context manifest
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .contract import (
    ConflictMark,
    HostMessage,
    LifecycleState,
    OccurrenceRecord,
    OriginKind,
    canonical_role,
    compute_canonical_sha256,
    compute_lcs_anchors,
    compute_raw_sha256,
    compute_uid_list_digest,
)
from .store import OccurrenceStore, SummaryDAGError


class DiscrepancyCode:
    """Canonical audit discrepancy taxonomy codes."""

    LOST_ROW = "LOST_ROW"
    SILENT_DUPLICATE = "SILENT_DUPLICATE"
    UNMARKED_MUTATION = "UNMARKED_MUTATION"
    ORPHAN_ACTIVE_ROW = "ORPHAN_ACTIVE_ROW"
    BROKEN_SUMMARY_LINK = "BROKEN_SUMMARY_LINK"

    ALL: tuple[str, ...] = (
        LOST_ROW,
        SILENT_DUPLICATE,
        UNMARKED_MUTATION,
        ORPHAN_ACTIVE_ROW,
        BROKEN_SUMMARY_LINK,
    )


@dataclass(frozen=True)
class AuditDiscrepancy:
    """Single discrepancy detected between host transcript and memory store."""

    code: str
    message: str
    host_position: Optional[int] = None
    occurrence_uid: Optional[str] = None
    summary_id: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AuditReport:
    """Structured session reconciliation report with PASS/FAIL verdict."""

    session_id: str
    verdict: str
    host_message_count: int
    active_store_count: int
    raw_occurrence_count: int
    matched_active_count: int
    active_coverage_ratio: float
    preserved_conflict_count: int
    rolled_back_count: int
    joined_superseded_count: int
    active_summary_node_count: int
    max_summary_dag_depth: int
    reconstructed_match: bool
    discrepancies: tuple[AuditDiscrepancy, ...]

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS"

    def counts_by_code(self) -> dict[str, int]:
        counts = {code: 0 for code in DiscrepancyCode.ALL}
        for disc in self.discrepancies:
            counts[disc.code] = counts.get(disc.code, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "verdict": self.verdict,
            "host_message_count": self.host_message_count,
            "active_store_count": self.active_store_count,
            "raw_occurrence_count": self.raw_occurrence_count,
            "matched_active_count": self.matched_active_count,
            "active_coverage_ratio": round(self.active_coverage_ratio, 6),
            "preserved_conflict_count": self.preserved_conflict_count,
            "rolled_back_count": self.rolled_back_count,
            "joined_superseded_count": self.joined_superseded_count,
            "active_summary_node_count": self.active_summary_node_count,
            "max_summary_dag_depth": self.max_summary_dag_depth,
            "reconstructed_match": self.reconstructed_match,
            "discrepancy_counts": self.counts_by_code(),
            "discrepancies": [
                {
                    "code": d.code,
                    "message": d.message,
                    "host_position": d.host_position,
                    "occurrence_uid": d.occurrence_uid,
                    "summary_id": d.summary_id,
                    "details": d.details,
                }
                for d in self.discrepancies
            ],
        }

    def format_summary(self) -> str:
        lines = [
            f"Audit Report for session '{self.session_id}': {self.verdict}",
            (
                f"  Host Messages: {self.host_message_count} | "
                f"Active Store Rows: {self.active_store_count} | "
                f"Raw Immutable Rows: {self.raw_occurrence_count}"
            ),
            (
                f"  1-to-1 Coverage: {self.matched_active_count}/{self.host_message_count} "
                f"({self.active_coverage_ratio * 100.0:.1f}%) | "
                f"LCM Reconstructed Parity: {self.reconstructed_match}"
            ),
            (
                f"  History Breakdown: preserved_conflicts={self.preserved_conflict_count}, "
                f"rolled_back={self.rolled_back_count}, "
                f"joined_superseded={self.joined_superseded_count}"
            ),
            (
                f"  Compaction DAG: active_summaries={self.active_summary_node_count}, "
                f"max_depth={self.max_summary_dag_depth}"
            ),
        ]
        if not self.discrepancies:
            lines.append("  Discrepancies: 0 (all occurrence & DAG invariants verified)")
        else:
            lines.append(f"  Discrepancies ({len(self.discrepancies)}):")
            for d in self.discrepancies:
                loc_parts = []
                if d.host_position is not None:
                    loc_parts.append(f"pos={d.host_position}")
                if d.occurrence_uid is not None:
                    loc_parts.append(f"uid={d.occurrence_uid}")
                if d.summary_id is not None:
                    loc_parts.append(f"summary={d.summary_id}")
                loc = f" [{', '.join(loc_parts)}]" if loc_parts else ""
                lines.append(f"    - {d.code}{loc}: {d.message}")
        return "\n".join(lines)


class ReconciliationAuditor:
    """Deterministic auditor reconciling host transcripts against an OccurrenceStore."""

    def audit_session(
        self,
        store: OccurrenceStore,
        session_id: str,
        host_messages: Sequence[HostMessage],
    ) -> AuditReport:
        discrepancies: list[AuditDiscrepancy] = []

        all_occurrences = store.get_all_occurrences(session_id)
        all_by_uid = {rec.occurrence_uid: rec for rec in all_occurrences}

        # ------------------------------------------------------------------
        # 1. Raw Occurrence Log Integrity & Conflict-Tagging Invariants
        # ------------------------------------------------------------------
        by_host_id: dict[str, list[OccurrenceRecord]] = {}
        for rec in all_occurrences:
            expected_raw = compute_raw_sha256(rec.role, rec.content)
            expected_canon = compute_canonical_sha256(rec.role, rec.content)
            if rec.raw_sha256 != expected_raw or rec.canonical_sha256 != expected_canon:
                discrepancies.append(
                    AuditDiscrepancy(
                        code=DiscrepancyCode.UNMARKED_MUTATION,
                        occurrence_uid=rec.occurrence_uid,
                        host_position=rec.active_position,
                        message=(
                            "Stored content no longer matches immutable SHA-256 commitment "
                            "(in-place overwrite detected)."
                        ),
                        details={
                            "stored_raw_sha256": rec.raw_sha256,
                            "computed_raw_sha256": expected_raw,
                        },
                    )
                )

            if rec.origin_kind == OriginKind.MARKED_REVISION or rec.revises_uid is not None:
                if rec.conflict_mark != ConflictMark.DOUBT_MARKED_COPY:
                    discrepancies.append(
                        AuditDiscrepancy(
                            code=DiscrepancyCode.UNMARKED_MUTATION,
                            occurrence_uid=rec.occurrence_uid,
                            host_position=rec.active_position,
                            message=(
                                "Revision occurrence is missing mandatory "
                                f"'{ConflictMark.DOUBT_MARKED_COPY}' conflict_mark."
                            ),
                        )
                    )
                if rec.revises_uid is None or rec.revises_uid not in all_by_uid:
                    discrepancies.append(
                        AuditDiscrepancy(
                            code=DiscrepancyCode.UNMARKED_MUTATION,
                            occurrence_uid=rec.occurrence_uid,
                            host_position=rec.active_position,
                            message=(
                                "Revision occurrence lacks a preserved original occurrence "
                                f"(revises_uid={rec.revises_uid!r} missing)."
                            ),
                        )
                    )
                else:
                    orig = all_by_uid[rec.revises_uid]
                    if not orig.preserved_conflict_original:
                        discrepancies.append(
                            AuditDiscrepancy(
                                code=DiscrepancyCode.UNMARKED_MUTATION,
                                occurrence_uid=orig.occurrence_uid,
                                message=(
                                    "Original occurrence superseded by revision is not flagged "
                                    "as preserved_conflict_original=1."
                                ),
                            )
                        )

            if rec.lifecycle_state == LifecycleState.SUPERSEDED_MUTATION:
                if (
                    rec.superseded_by_uid is None
                    or rec.superseded_by_uid not in all_by_uid
                ):
                    discrepancies.append(
                        AuditDiscrepancy(
                            code=DiscrepancyCode.UNMARKED_MUTATION,
                            occurrence_uid=rec.occurrence_uid,
                            message="Mutated original points to missing replacement occurrence.",
                        )
                    )
                else:
                    rep = all_by_uid[rec.superseded_by_uid]
                    if rep.conflict_mark != ConflictMark.DOUBT_MARKED_COPY:
                        discrepancies.append(
                            AuditDiscrepancy(
                                code=DiscrepancyCode.UNMARKED_MUTATION,
                                occurrence_uid=rep.occurrence_uid,
                                host_position=rep.active_position,
                                message=(
                                    "Replacement of mutated occurrence was recorded without "
                                    f"'{ConflictMark.DOUBT_MARKED_COPY}' conflict_mark."
                                ),
                            )
                        )

            if rec.host_id is not None:
                by_host_id.setdefault(rec.host_id, []).append(rec)

        for hid, group in by_host_id.items():
            if len(group) > 1:
                distinct_digests = {g.canonical_sha256 for g in group}
                if len(distinct_digests) > 1:
                    ordered_group = sorted(group, key=lambda r: r.seq_num)
                    for later in ordered_group[1:]:
                        if (
                            later.canonical_sha256 != ordered_group[0].canonical_sha256
                            and later.conflict_mark != ConflictMark.DOUBT_MARKED_COPY
                        ):
                            discrepancies.append(
                                AuditDiscrepancy(
                                    code=DiscrepancyCode.UNMARKED_MUTATION,
                                    occurrence_uid=later.occurrence_uid,
                                    host_position=later.active_position,
                                    message=(
                                        f"Host ID '{hid}' mutated across occurrences without "
                                        f"'{ConflictMark.DOUBT_MARKED_COPY}' conflict tag."
                                    ),
                                )
                            )

        # ------------------------------------------------------------------
        # 2. Active Projection vs Host Transcript 1-to-1 Coverage Check
        # ------------------------------------------------------------------
        dangling_proj_rows = store.conn.execute(
            """
            SELECT p.occurrence_uid, p.active_position
            FROM active_projection p
            LEFT JOIN occurrences o ON o.occurrence_uid = p.occurrence_uid
            WHERE p.session_id = ? AND p.is_active = 1 AND o.occurrence_uid IS NULL
            ORDER BY p.active_position ASC, p.occurrence_uid ASC
            """,
            (session_id,),
        ).fetchall()
        for d_row in dangling_proj_rows:
            discrepancies.append(
                AuditDiscrepancy(
                    code=DiscrepancyCode.LOST_ROW,
                    occurrence_uid=str(d_row["occurrence_uid"]),
                    host_position=(
                        int(d_row["active_position"])
                        if d_row["active_position"] is not None
                        else None
                    ),
                    message="Active projection entry references deleted raw occurrence.",
                )
            )

        active_records = store.get_active_occurrences(session_id)

        # 2a. Detect duplicate active rows claiming the exact same active_position
        by_pos: dict[int, list[OccurrenceRecord]] = {}
        unpositioned_active: list[OccurrenceRecord] = []
        for rec in active_records:
            if rec.active_position is None:
                unpositioned_active.append(rec)
            else:
                by_pos.setdefault(rec.active_position, []).append(rec)

        deduped_active: list[OccurrenceRecord] = []
        for pos in sorted(by_pos.keys()):
            slot_group = by_pos[pos]
            if len(slot_group) == 1:
                deduped_active.append(slot_group[0])
                continue

            # Keep primary match if host has a matching message at pos, else earliest seq_num
            chosen_idx = 0
            if 0 <= pos < len(host_messages):
                h_target = host_messages[pos]
                h_canon = compute_canonical_sha256(h_target.role, h_target.content)
                for idx, cand in enumerate(slot_group):
                    if (
                        canonical_role(cand.role) == canonical_role(h_target.role)
                        and cand.canonical_sha256 == h_canon
                    ):
                        chosen_idx = idx
                        break

            deduped_active.append(slot_group[chosen_idx])
            for idx, dup in enumerate(slot_group):
                if idx != chosen_idx:
                    discrepancies.append(
                        AuditDiscrepancy(
                            code=DiscrepancyCode.SILENT_DUPLICATE,
                            host_position=pos,
                            occurrence_uid=dup.occurrence_uid,
                            message=(
                                f"Multiple active occurrences assigned to active_position={pos}."
                            ),
                            details={
                                "primary_uid": slot_group[chosen_idx].occurrence_uid
                            },
                        )
                    )

        deduped_active.extend(unpositioned_active)

        # 2b. Check duplicate non-null host_id multiplicity among remaining active rows
        host_id_counts_in_host: Counter[str] = Counter(
            h.host_id for h in host_messages if h.host_id is not None
        )
        seen_active_host_ids: Counter[str] = Counter()
        filtered_active: list[OccurrenceRecord] = []
        for rec in deduped_active:
            if rec.host_id is not None and host_id_counts_in_host.get(rec.host_id, 0) > 0:
                seen_active_host_ids[rec.host_id] += 1
                if seen_active_host_ids[rec.host_id] > host_id_counts_in_host[rec.host_id]:
                    discrepancies.append(
                        AuditDiscrepancy(
                            code=DiscrepancyCode.SILENT_DUPLICATE,
                            host_position=rec.active_position,
                            occurrence_uid=rec.occurrence_uid,
                            message=(
                                f"Duplicate active occurrence for host_id='{rec.host_id}' "
                                "exceeds host transcript multiplicity."
                            ),
                        )
                    )
                    continue
            filtered_active.append(rec)

        # 2c. Order-preserving LCS alignment between filtered_active and host_messages
        anchors = compute_lcs_anchors(filtered_active, host_messages)
        matched_active_count = len(anchors)

        host_fingerprints: set[tuple[str, str]] = {
            (canonical_role(h.role), compute_canonical_sha256(h.role, h.content))
            for h in host_messages
        }
        host_ids_present: set[str] = {
            h.host_id for h in host_messages if h.host_id is not None
        }

        prev_ai = 0
        prev_hj = 0
        for anchor_ai, anchor_hj in anchors:
            if anchor_ai > prev_ai or anchor_hj > prev_hj:
                self._classify_audit_gap(
                    discrepancies=discrepancies,
                    active_gap=filtered_active[prev_ai:anchor_ai],
                    host_gap=host_messages[prev_hj:anchor_hj],
                    host_offset=prev_hj,
                    host_fingerprints=host_fingerprints,
                    host_ids_present=host_ids_present,
                )
            prev_ai = anchor_ai + 1
            prev_hj = anchor_hj + 1

        if prev_ai < len(filtered_active) or prev_hj < len(host_messages):
            self._classify_audit_gap(
                discrepancies=discrepancies,
                active_gap=filtered_active[prev_ai:],
                host_gap=host_messages[prev_hj:],
                host_offset=prev_hj,
                host_fingerprints=host_fingerprints,
                host_ids_present=host_ids_present,
            )

        # If every active item matched 1-to-1 with zero structural gaps, verify slot numbering
        if (
            matched_active_count == len(host_messages) == len(active_records)
            and not discrepancies
        ):
            for expected_pos, rec in enumerate(active_records):
                if rec.active_position != expected_pos:
                    discrepancies.append(
                        AuditDiscrepancy(
                            code=DiscrepancyCode.ORPHAN_ACTIVE_ROW,
                            host_position=expected_pos,
                            occurrence_uid=rec.occurrence_uid,
                            message=(
                                f"Active occurrence position metadata mismatch "
                                f"(expected {expected_pos}, found {rec.active_position})."
                            ),
                        )
                    )

        # ------------------------------------------------------------------
        # 3. Summary Compaction DAG & lcm_expand Integrity Audit
        # ------------------------------------------------------------------
        all_summaries = store.get_summary_nodes(session_id, active_only=False)
        summaries_by_id = {s.summary_id: s for s in all_summaries}
        active_summaries = [s for s in all_summaries if s.status == "active"]
        max_dag_depth = max((s.level for s in active_summaries), default=0)

        for node in all_summaries:
            edges = store.conn.execute(
                """
                SELECT ord, target_kind, target_id
                FROM summary_edges
                WHERE parent_summary_id = ?
                ORDER BY ord ASC
                """,
                (node.summary_id,),
            ).fetchall()

            if not edges:
                discrepancies.append(
                    AuditDiscrepancy(
                        code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                        summary_id=node.summary_id,
                        message=f"Summary node '{node.summary_id}' has zero outgoing edges.",
                    )
                )
                continue

            expected_ords = list(range(len(edges)))
            actual_ords = [int(e["ord"]) for e in edges]
            if actual_ords != expected_ords:
                discrepancies.append(
                    AuditDiscrepancy(
                        code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                        summary_id=node.summary_id,
                        message=(
                            f"Summary node '{node.summary_id}' has non-contiguous edge "
                            f"ordinals {actual_ords}."
                        ),
                    )
                )

            edge_broken = False
            for edge in edges:
                t_kind = str(edge["target_kind"])
                t_id = str(edge["target_id"])
                if node.level == 1 and t_kind != "occurrence":
                    discrepancies.append(
                        AuditDiscrepancy(
                            code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                            summary_id=node.summary_id,
                            message=(
                                f"Level-1 summary '{node.summary_id}' has non-occurrence "
                                f"edge kind '{t_kind}'."
                            ),
                        )
                    )
                    edge_broken = True
                elif node.level > 1 and t_kind != "summary":
                    discrepancies.append(
                        AuditDiscrepancy(
                            code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                            summary_id=node.summary_id,
                            message=(
                                f"Level-{node.level} summary '{node.summary_id}' has "
                                f"non-summary edge kind '{t_kind}'."
                            ),
                        )
                    )
                    edge_broken = True

                if t_kind == "occurrence":
                    if t_id not in all_by_uid:
                        discrepancies.append(
                            AuditDiscrepancy(
                                code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                                summary_id=node.summary_id,
                                occurrence_uid=t_id,
                                message=(
                                    f"Summary '{node.summary_id}' points to missing "
                                    f"occurrence '{t_id}'."
                                ),
                            )
                        )
                        edge_broken = True
                elif t_kind == "summary":
                    if t_id not in summaries_by_id:
                        discrepancies.append(
                            AuditDiscrepancy(
                                code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                                summary_id=node.summary_id,
                                message=(
                                    f"Summary '{node.summary_id}' points to missing "
                                    f"child summary '{t_id}'."
                                ),
                            )
                        )
                        edge_broken = True
                    elif summaries_by_id[t_id].level >= node.level:
                        discrepancies.append(
                            AuditDiscrepancy(
                                code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                                summary_id=node.summary_id,
                                message=(
                                    f"Summary '{node.summary_id}' (L{node.level}) links "
                                    f"non-lower child '{t_id}' (L{summaries_by_id[t_id].level})."
                                ),
                            )
                        )
                        edge_broken = True

            if not edge_broken:
                try:
                    expanded = store.lcm_expand(node.summary_id)
                    expanded_uids = [o.occurrence_uid for o in expanded]
                    actual_digest = compute_uid_list_digest(expanded_uids)
                    if (
                        len(expanded_uids) != node.leaf_count
                        or actual_digest != node.source_uid_digest
                    ):
                        discrepancies.append(
                            AuditDiscrepancy(
                                code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                                summary_id=node.summary_id,
                                message=(
                                    f"Summary '{node.summary_id}' lcm_expand leaf UIDs "
                                    "do not match committed source_uid_digest/leaf_count."
                                ),
                                details={
                                    "expected_leaf_count": node.leaf_count,
                                    "actual_leaf_count": len(expanded_uids),
                                },
                            )
                        )
                except SummaryDAGError as exc:
                    discrepancies.append(
                        AuditDiscrepancy(
                            code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                            summary_id=node.summary_id,
                            message=str(exc),
                        )
                    )

        # Verify context_items and full active reconstruction parity
        context_items = store.get_context_items(session_id)
        reconstructed_match = False
        if context_items or active_summaries:
            manifest_valid = True
            for item in context_items:
                if item.item_kind == "summary":
                    s_node = summaries_by_id.get(item.item_id)
                    if s_node is None or s_node.status != "active":
                        discrepancies.append(
                            AuditDiscrepancy(
                                code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                                summary_id=item.item_id,
                                message=(
                                    f"Active context_items references missing or inactive "
                                    f"summary '{item.item_id}'."
                                ),
                            )
                        )
                        manifest_valid = False
                elif item.item_kind == "occurrence":
                    o_rec = all_by_uid.get(item.item_id)
                    if o_rec is None or not o_rec.is_active:
                        discrepancies.append(
                            AuditDiscrepancy(
                                code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                                occurrence_uid=item.item_id,
                                message=(
                                    f"Active context_items references missing or inactive "
                                    f"occurrence '{item.item_id}'."
                                ),
                            )
                        )
                        manifest_valid = False
                else:
                    discrepancies.append(
                        AuditDiscrepancy(
                            code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                            message=f"Unknown context_items kind '{item.item_kind}'.",
                        )
                    )
                    manifest_valid = False

            if manifest_valid:
                try:
                    reconstructed = store.reconstruct_active_transcript(session_id)
                    active_uids = [r.occurrence_uid for r in active_records]
                    recon_uids = [r.occurrence_uid for r in reconstructed]
                    if recon_uids != active_uids:
                        discrepancies.append(
                            AuditDiscrepancy(
                                code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                                message=(
                                    "Recursive lcm_expand over context_items failed to "
                                    "reproduce exact ordered active occurrence sequence."
                                ),
                                details={
                                    "expected_active_len": len(active_uids),
                                    "reconstructed_len": len(recon_uids),
                                },
                            )
                        )
                    else:
                        reconstructed_match = self._matches_host_1_to_1(
                            reconstructed, host_messages
                        )
                except SummaryDAGError as exc:
                    discrepancies.append(
                        AuditDiscrepancy(
                            code=DiscrepancyCode.BROKEN_SUMMARY_LINK,
                            message=str(exc),
                        )
                    )
        else:
            reconstructed_match = self._matches_host_1_to_1(
                active_records, host_messages
            )

        # Compute summary counts and coverage ratio
        host_count = len(host_messages)
        coverage_ratio = (
            1.0
            if host_count == 0 and len(active_records) == 0
            else (matched_active_count / host_count if host_count > 0 else 0.0)
        )
        preserved_conflict_count = sum(
            1 for r in all_occurrences if r.preserved_conflict_original
        )
        rolled_back_count = sum(
            1
            for r in all_occurrences
            if r.lifecycle_state
            in (LifecycleState.ROLLED_BACK, LifecycleState.SUPERSEDED_RETRY)
        )
        joined_superseded_count = sum(
            1
            for r in all_occurrences
            if r.lifecycle_state == LifecycleState.SUPERSEDED_JOIN
        )

        verdict = (
            "PASS"
            if (
                not discrepancies
                and matched_active_count == host_count == len(active_records)
                and reconstructed_match
            )
            else "FAIL"
        )

        return AuditReport(
            session_id=session_id,
            verdict=verdict,
            host_message_count=host_count,
            active_store_count=len(active_records),
            raw_occurrence_count=len(all_occurrences),
            matched_active_count=matched_active_count,
            active_coverage_ratio=coverage_ratio,
            preserved_conflict_count=preserved_conflict_count,
            rolled_back_count=rolled_back_count,
            joined_superseded_count=joined_superseded_count,
            active_summary_node_count=len(active_summaries),
            max_summary_dag_depth=max_dag_depth,
            reconstructed_match=reconstructed_match,
            discrepancies=tuple(discrepancies),
        )

    @staticmethod
    def _matches_host_1_to_1(
        records: Sequence[OccurrenceRecord],
        host_messages: Sequence[HostMessage],
    ) -> bool:
        if len(records) != len(host_messages):
            return False
        for rec, h_msg in zip(records, host_messages):
            if canonical_role(rec.role) != canonical_role(h_msg.role):
                return False
            if rec.canonical_sha256 != compute_canonical_sha256(
                h_msg.role, h_msg.content
            ):
                return False
        return True

    @staticmethod
    def _classify_audit_gap(
        *,
        discrepancies: list[AuditDiscrepancy],
        active_gap: Sequence[OccurrenceRecord],
        host_gap: Sequence[HostMessage],
        host_offset: int,
        host_fingerprints: set[tuple[str, str]],
        host_ids_present: set[str],
    ) -> None:
        ia = 0
        ih = 0
        while ia < len(active_gap) and ih < len(host_gap):
            rec = active_gap[ia]
            h_msg = host_gap[ih]
            pos = host_offset + ih
            discrepancies.append(
                AuditDiscrepancy(
                    code=DiscrepancyCode.UNMARKED_MUTATION,
                    host_position=pos,
                    occurrence_uid=rec.occurrence_uid,
                    message=(
                        f"Active store occurrence at host position {pos} diverges from "
                        "host transcript content without recorded revision reconciliation."
                    ),
                    details={
                        "store_role": rec.role,
                        "host_role": h_msg.role,
                    },
                )
            )
            ia += 1
            ih += 1

        while ih < len(host_gap):
            pos = host_offset + ih
            h_msg = host_gap[ih]
            discrepancies.append(
                AuditDiscrepancy(
                    code=DiscrepancyCode.LOST_ROW,
                    host_position=pos,
                    message=(
                        f"Host '{h_msg.role}' message at position {pos} has no "
                        "corresponding active occurrence in store."
                    ),
                )
            )
            ih += 1

        while ia < len(active_gap):
            rec = active_gap[ia]
            fp = (canonical_role(rec.role), rec.canonical_sha256)
            is_dup = fp in host_fingerprints or (
                rec.host_id is not None and rec.host_id in host_ids_present
            )
            if is_dup:
                discrepancies.append(
                    AuditDiscrepancy(
                        code=DiscrepancyCode.SILENT_DUPLICATE,
                        host_position=rec.active_position,
                        occurrence_uid=rec.occurrence_uid,
                        message=(
                            "Extra active occurrence duplicates an already-matched "
                            "host transcript message."
                        ),
                    )
                )
            else:
                discrepancies.append(
                    AuditDiscrepancy(
                        code=DiscrepancyCode.ORPHAN_ACTIVE_ROW,
                        host_position=rec.active_position,
                        occurrence_uid=rec.occurrence_uid,
                        message=(
                            "Active store occurrence does not correspond to any message "
                            "in the host transcript (e.g. un-reconciled undo/truncation)."
                        ),
                    )
                )
            ia += 1
