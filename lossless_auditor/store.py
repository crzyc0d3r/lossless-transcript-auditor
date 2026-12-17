"""Immutable SQLite occurrence log and hierarchical summary compaction DAG.

Provides:
- Append-only ``occurrences`` storage with cryptographic SHA-256 commitments
- Explicit post-turn acknowledgement boundaries (``ack_boundaries``)
- Mutable active-view lifecycle projection (``active_projection``) preserving
  rolled-back, pre-join, and doubt-favors-marked-copy conflict rows in raw history
- Multi-level hierarchical summary compaction DAG (``summary_nodes``,
  ``summary_edges``, ``context_items``) with ``grep()`` and recursive
  ``lcm_expand()`` lossless reconstruction
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Optional, Sequence, Union

from .contract import (
    ConflictMark,
    EventClassification,
    HostMessage,
    LifecycleState,
    OccurrenceContract,
    OccurrenceRecord,
    OriginKind,
    TurnClassificationPlan,
    compute_canonical_sha256,
    compute_raw_sha256,
    compute_uid_list_digest,
)
from .llm_adapter import AutoCompactionSummarizer, CompactionSummarizer


class SummaryDAGError(RuntimeError):
    """Raised when a summary compaction DAG node has missing or cyclic links."""


@dataclass(frozen=True)
class IngestionReceipt:
    """Result metadata returned when a post-turn host view is acknowledged."""

    session_id: str
    ack_epoch: int
    host_view_length: int
    active_count: int
    raw_total_count: int
    active_view_digest: str
    action_counts: dict[str, int]
    created_uids: tuple[str, ...]
    superseded_uids: tuple[str, ...]


@dataclass(frozen=True)
class SummaryNodeRecord:
    """Metadata and content of a node in the hierarchical compaction DAG."""

    summary_id: str
    session_id: str
    level: int
    summary_text: str
    child_kind: str
    leaf_count: int
    source_uid_digest: str
    status: str
    created_ack_epoch: int
    invalidated_ack_epoch: Optional[int]


@dataclass(frozen=True)
class ContextItemRecord:
    """Single slot in the compacted active context window (root summary or tail row)."""

    session_id: str
    item_ord: int
    item_kind: str
    item_id: str


@dataclass(frozen=True)
class CompactionReceipt:
    """Statistics produced by a multi-level DAG compaction pass."""

    session_id: str
    created_summary_ids: tuple[str, ...]
    levels_created: dict[int, int]
    context_item_count: int
    active_occurrence_count: int
    max_dag_level: int


@dataclass(frozen=True)
class GrepMatch:
    """Structured search hit across raw occurrences and/or summary DAG nodes."""

    match_kind: str
    item_id: str
    role_or_level: str
    is_active: bool
    lifecycle_state: str
    conflict_mark: Optional[str]
    matched_text: str
    source_occurrence_uids: tuple[str, ...]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_active_view_digest(records: Sequence[OccurrenceRecord]) -> str:
    """Compute deterministic SHA-256 over ordered active positions, UIDs, and digests."""
    items = [
        [rec.active_position, rec.occurrence_uid, rec.canonical_sha256]
        for rec in records
    ]
    encoded = json.dumps(items, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class OccurrenceStore:
    """SQLite-backed immutable occurrence log and hierarchical summary DAG store."""

    def __init__(
        self,
        db_path: Union[str, Path] = ":memory:",
        *,
        contract: Optional[OccurrenceContract] = None,
        summarizer: Optional[CompactionSummarizer] = None,
    ) -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.contract = contract or OccurrenceContract()
        self.summarizer: CompactionSummarizer = (
            summarizer
            if summarizer is not None
            else AutoCompactionSummarizer(allow_remote=True)
        )
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "OccurrenceStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    current_ack_epoch INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS ack_boundaries (
                    session_id TEXT NOT NULL,
                    ack_epoch INTEGER NOT NULL,
                    host_view_length INTEGER NOT NULL,
                    active_count INTEGER NOT NULL,
                    active_view_digest TEXT NOT NULL,
                    action_counts_json TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, ack_epoch),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS occurrences (
                    occurrence_uid TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    seq_num INTEGER NOT NULL,
                    ack_epoch_created INTEGER NOT NULL,
                    observed_position INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    host_id TEXT,
                    host_timestamp TEXT,
                    raw_sha256 TEXT NOT NULL,
                    canonical_sha256 TEXT NOT NULL,
                    origin_kind TEXT NOT NULL,
                    conflict_mark TEXT,
                    revises_uid TEXT,
                    parent_uids_json TEXT NOT NULL DEFAULT '[]',
                    revision_number INTEGER NOT NULL DEFAULT 1,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    UNIQUE (session_id, seq_num),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS active_projection (
                    occurrence_uid TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    is_active INTEGER NOT NULL,
                    active_position INTEGER,
                    lifecycle_state TEXT NOT NULL,
                    superseded_by_uid TEXT,
                    preserved_conflict_original INTEGER NOT NULL DEFAULT 0,
                    updated_ack_epoch INTEGER NOT NULL,
                    FOREIGN KEY (occurrence_uid) REFERENCES occurrences(occurrence_uid),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );

                CREATE INDEX IF NOT EXISTS idx_active_proj_session_pos
                    ON active_projection (session_id, is_active, active_position);

                CREATE TABLE IF NOT EXISTS lifecycle_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    ack_epoch INTEGER NOT NULL,
                    occurrence_uid TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS summary_nodes (
                    summary_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    level INTEGER NOT NULL,
                    summary_text TEXT NOT NULL,
                    child_kind TEXT NOT NULL,
                    leaf_count INTEGER NOT NULL,
                    source_uid_digest TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_ack_epoch INTEGER NOT NULL,
                    invalidated_ack_epoch INTEGER,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS summary_edges (
                    parent_summary_id TEXT NOT NULL,
                    ord INTEGER NOT NULL,
                    target_kind TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    PRIMARY KEY (parent_summary_id, ord),
                    FOREIGN KEY (parent_summary_id) REFERENCES summary_nodes(summary_id)
                );

                CREATE TABLE IF NOT EXISTS context_items (
                    session_id TEXT NOT NULL,
                    item_ord INTEGER NOT NULL,
                    item_kind TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    PRIMARY KEY (session_id, item_ord),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );
                """
            )

    def _ensure_session(self, session_id: str) -> int:
        row = self.conn.execute(
            "SELECT current_ack_epoch FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is not None:
            return int(row["current_ack_epoch"])
        self.conn.execute(
            "INSERT INTO sessions (session_id, created_at, current_ack_epoch) VALUES (?, ?, 0)",
            (session_id, _utc_now_iso()),
        )
        return 0

    def _next_seq_num(self, session_id: str) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(seq_num), 0) AS max_seq FROM occurrences WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return int(row["max_seq"]) + 1

    def _next_summary_seq(self, session_id: str, level: int) -> int:
        prefix = f"sum_{session_id}_L{level}_"
        row = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM summary_nodes WHERE session_id = ? AND summary_id LIKE ?",
            (session_id, prefix + "%"),
        ).fetchone()
        return int(row["cnt"]) + 1

    @staticmethod
    def _row_to_occurrence(row: sqlite3.Row) -> OccurrenceRecord:
        is_active_val = row["is_active"]
        return OccurrenceRecord(
            occurrence_uid=str(row["occurrence_uid"]),
            session_id=str(row["session_id"]),
            seq_num=int(row["seq_num"]),
            ack_epoch_created=int(row["ack_epoch_created"]),
            observed_position=int(row["observed_position"]),
            role=str(row["role"]),
            content=str(row["content"]),
            host_id=row["host_id"],
            host_timestamp=row["host_timestamp"],
            raw_sha256=str(row["raw_sha256"]),
            canonical_sha256=str(row["canonical_sha256"]),
            origin_kind=str(row["origin_kind"]),
            conflict_mark=row["conflict_mark"],
            revises_uid=row["revises_uid"],
            parent_uids=tuple(json.loads(row["parent_uids_json"])),
            revision_number=int(row["revision_number"]),
            metadata=json.loads(row["metadata_json"]),
            is_active=bool(is_active_val) if is_active_val is not None else False,
            active_position=(
                int(row["active_position"])
                if row["active_position"] is not None
                else None
            ),
            lifecycle_state=(
                str(row["lifecycle_state"])
                if row["lifecycle_state"] is not None
                else "orphaned_projection"
            ),
            superseded_by_uid=row["superseded_by_uid"],
            preserved_conflict_original=bool(
                row["preserved_conflict_original"] or 0
            ),
            updated_ack_epoch=int(row["updated_ack_epoch"] or 0),
        )

    def get_active_occurrences(self, session_id: str) -> list[OccurrenceRecord]:
        """Return currently active occurrences ordered by active_position."""
        rows = self.conn.execute(
            """
            SELECT
                o.*,
                p.is_active,
                p.active_position,
                p.lifecycle_state,
                p.superseded_by_uid,
                p.preserved_conflict_original,
                p.updated_ack_epoch
            FROM active_projection p
            JOIN occurrences o ON o.occurrence_uid = p.occurrence_uid
            WHERE p.session_id = ? AND p.is_active = 1
            ORDER BY p.active_position ASC, o.seq_num ASC
            """,
            (session_id,),
        ).fetchall()
        return [self._row_to_occurrence(r) for r in rows]

    def get_all_occurrences(self, session_id: str) -> list[OccurrenceRecord]:
        """Return the full immutable occurrence log for a session in append order."""
        rows = self.conn.execute(
            """
            SELECT
                o.*,
                p.is_active,
                p.active_position,
                p.lifecycle_state,
                p.superseded_by_uid,
                p.preserved_conflict_original,
                p.updated_ack_epoch
            FROM occurrences o
            LEFT JOIN active_projection p ON p.occurrence_uid = o.occurrence_uid
            WHERE o.session_id = ?
            ORDER BY o.seq_num ASC
            """,
            (session_id,),
        ).fetchall()
        return [self._row_to_occurrence(r) for r in rows]

    def get_occurrence_by_uid(
        self, occurrence_uid: str
    ) -> Optional[OccurrenceRecord]:
        row = self.conn.execute(
            """
            SELECT
                o.*,
                p.is_active,
                p.active_position,
                p.lifecycle_state,
                p.superseded_by_uid,
                p.preserved_conflict_original,
                p.updated_ack_epoch
            FROM occurrences o
            LEFT JOIN active_projection p ON p.occurrence_uid = o.occurrence_uid
            WHERE o.occurrence_uid = ?
            """,
            (occurrence_uid,),
        ).fetchone()
        return self._row_to_occurrence(row) if row is not None else None

    def get_conflict_pairs(
        self, session_id: str
    ) -> list[tuple[OccurrenceRecord, OccurrenceRecord]]:
        """Return (preserved_original, marked_revision) pairs recorded under conflict."""
        all_by_uid = {
            rec.occurrence_uid: rec for rec in self.get_all_occurrences(session_id)
        }
        pairs: list[tuple[OccurrenceRecord, OccurrenceRecord]] = []
        for rec in all_by_uid.values():
            if (
                rec.conflict_mark == ConflictMark.DOUBT_MARKED_COPY
                and rec.revises_uid is not None
                and rec.revises_uid in all_by_uid
            ):
                pairs.append((all_by_uid[rec.revises_uid], rec))
        return pairs

    def get_summary_nodes(
        self, session_id: str, *, active_only: bool = False
    ) -> list[SummaryNodeRecord]:
        query = "SELECT * FROM summary_nodes WHERE session_id = ?"
        params: list[Any] = [session_id]
        if active_only:
            query += " AND status = 'active'"
        query += " ORDER BY level ASC, summary_id ASC"
        rows = self.conn.execute(query, params).fetchall()
        return [
            SummaryNodeRecord(
                summary_id=str(r["summary_id"]),
                session_id=str(r["session_id"]),
                level=int(r["level"]),
                summary_text=str(r["summary_text"]),
                child_kind=str(r["child_kind"]),
                leaf_count=int(r["leaf_count"]),
                source_uid_digest=str(r["source_uid_digest"]),
                status=str(r["status"]),
                created_ack_epoch=int(r["created_ack_epoch"]),
                invalidated_ack_epoch=(
                    int(r["invalidated_ack_epoch"])
                    if r["invalidated_ack_epoch"] is not None
                    else None
                ),
            )
            for r in rows
        ]

    def get_context_items(self, session_id: str) -> list[ContextItemRecord]:
        rows = self.conn.execute(
            """
            SELECT session_id, item_ord, item_kind, item_id
            FROM context_items
            WHERE session_id = ?
            ORDER BY item_ord ASC
            """,
            (session_id,),
        ).fetchall()
        return [
            ContextItemRecord(
                session_id=str(r["session_id"]),
                item_ord=int(r["item_ord"]),
                item_kind=str(r["item_kind"]),
                item_id=str(r["item_id"]),
            )
            for r in rows
        ]

    def _record_event(
        self,
        session_id: str,
        ack_epoch: int,
        occurrence_uid: str,
        event_type: str,
        details: dict[str, Any],
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO lifecycle_events (session_id, ack_epoch, occurrence_uid, event_type, details_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                session_id,
                ack_epoch,
                occurrence_uid,
                event_type,
                json.dumps(details, separators=(",", ":")),
            ),
        )

    def _append_immutable_occurrence(
        self,
        *,
        session_id: str,
        seq_num: int,
        ack_epoch: int,
        host_position: int,
        host_msg: HostMessage,
        origin_kind: str,
        conflict_mark: Optional[str] = None,
        revises_uid: Optional[str] = None,
        parent_uids: Sequence[str] = (),
        revision_number: int = 1,
    ) -> str:
        raw_sha = compute_raw_sha256(host_msg.role, host_msg.content)
        canon_sha = compute_canonical_sha256(host_msg.role, host_msg.content)
        uid = f"occ_{session_id}_{seq_num:06d}_{raw_sha[:8]}"
        self.conn.execute(
            """
            INSERT INTO occurrences (
                occurrence_uid,
                session_id,
                seq_num,
                ack_epoch_created,
                observed_position,
                role,
                content,
                host_id,
                host_timestamp,
                raw_sha256,
                canonical_sha256,
                origin_kind,
                conflict_mark,
                revises_uid,
                parent_uids_json,
                revision_number,
                metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                session_id,
                seq_num,
                ack_epoch,
                host_position,
                host_msg.role,
                host_msg.content,
                host_msg.host_id,
                host_msg.timestamp,
                raw_sha,
                canon_sha,
                origin_kind,
                conflict_mark,
                revises_uid,
                json.dumps(list(parent_uids), separators=(",", ":")),
                revision_number,
                json.dumps(host_msg.metadata, separators=(",", ":")),
            ),
        )
        self.conn.execute(
            """
            INSERT INTO active_projection (
                occurrence_uid,
                session_id,
                is_active,
                active_position,
                lifecycle_state,
                superseded_by_uid,
                preserved_conflict_original,
                updated_ack_epoch
            ) VALUES (?, ?, 1, ?, ?, NULL, 0, ?)
            """,
            (uid, session_id, host_position, LifecycleState.ACTIVE, ack_epoch),
        )
        self._record_event(
            session_id,
            ack_epoch,
            uid,
            "ACKNOWLEDGED",
            {
                "origin_kind": origin_kind,
                "position": host_position,
                "conflict_mark": conflict_mark,
                "revises_uid": revises_uid,
            },
        )
        return uid

    def ingest_turn(
        self, session_id: str, host_messages: Sequence[HostMessage]
    ) -> IngestionReceipt:
        """Ingest a post-turn host transcript snapshot and seal an ack boundary."""
        with self.conn:
            prior_epoch = self._ensure_session(session_id)
            ack_epoch = prior_epoch + 1
            active_records = self.get_active_occurrences(session_id)
            plan: TurnClassificationPlan = self.contract.classify_view(
                active_records, host_messages
            )

            next_seq = self._next_seq_num(session_id)
            created_uids: list[str] = []
            superseded_uids: list[str] = []
            invalidated_uids: set[str] = set()

            for action in plan.actions:
                kind = action.kind
                if kind == EventClassification.REPLAY:
                    src = action.source_records[0]
                    assert action.host_position is not None
                    if src.active_position != action.host_position:
                        self.conn.execute(
                            """
                            UPDATE active_projection
                            SET active_position = ?, updated_ack_epoch = ?
                            WHERE occurrence_uid = ?
                            """,
                            (action.host_position, ack_epoch, src.occurrence_uid),
                        )
                        self._record_event(
                            session_id,
                            ack_epoch,
                            src.occurrence_uid,
                            "POSITION_SHIFTED",
                            {
                                "from": src.active_position,
                                "to": action.host_position,
                            },
                        )

                elif kind == EventClassification.UNDO_ROLLBACK:
                    src = action.source_records[0]
                    self.conn.execute(
                        """
                        UPDATE active_projection
                        SET is_active = 0,
                            active_position = NULL,
                            lifecycle_state = ?,
                            updated_ack_epoch = ?
                        WHERE occurrence_uid = ?
                        """,
                        (LifecycleState.ROLLED_BACK, ack_epoch, src.occurrence_uid),
                    )
                    self._record_event(
                        session_id,
                        ack_epoch,
                        src.occurrence_uid,
                        "ROLLED_BACK",
                        {"prior_position": src.active_position},
                    )
                    superseded_uids.append(src.occurrence_uid)
                    invalidated_uids.add(src.occurrence_uid)

                elif kind == EventClassification.NEW_APPEND:
                    assert action.host_message is not None
                    assert action.host_position is not None
                    new_uid = self._append_immutable_occurrence(
                        session_id=session_id,
                        seq_num=next_seq,
                        ack_epoch=ack_epoch,
                        host_position=action.host_position,
                        host_msg=action.host_message,
                        origin_kind=OriginKind.NEW_APPEND,
                    )
                    next_seq += 1
                    created_uids.append(new_uid)

                elif kind == EventClassification.RETRY_BRANCH:
                    assert action.host_message is not None
                    assert action.host_position is not None
                    parents = [r.occurrence_uid for r in action.source_records]
                    new_uid = self._append_immutable_occurrence(
                        session_id=session_id,
                        seq_num=next_seq,
                        ack_epoch=ack_epoch,
                        host_position=action.host_position,
                        host_msg=action.host_message,
                        origin_kind=OriginKind.RETRY_BRANCH,
                        parent_uids=parents,
                    )
                    next_seq += 1
                    created_uids.append(new_uid)
                    for src in action.source_records:
                        self.conn.execute(
                            """
                            UPDATE active_projection
                            SET superseded_by_uid = COALESCE(superseded_by_uid, ?),
                                lifecycle_state = ?
                            WHERE occurrence_uid = ?
                            """,
                            (
                                new_uid,
                                LifecycleState.SUPERSEDED_RETRY,
                                src.occurrence_uid,
                            ),
                        )

                elif kind == EventClassification.JOINED_TURN:
                    assert action.host_message is not None
                    assert action.host_position is not None
                    parents = [r.occurrence_uid for r in action.source_records]
                    joined_uid = self._append_immutable_occurrence(
                        session_id=session_id,
                        seq_num=next_seq,
                        ack_epoch=ack_epoch,
                        host_position=action.host_position,
                        host_msg=action.host_message,
                        origin_kind=OriginKind.JOINED_TURN,
                        parent_uids=parents,
                    )
                    next_seq += 1
                    created_uids.append(joined_uid)
                    for src in action.source_records:
                        self.conn.execute(
                            """
                            UPDATE active_projection
                            SET is_active = 0,
                                active_position = NULL,
                                lifecycle_state = ?,
                                superseded_by_uid = ?,
                                updated_ack_epoch = ?
                            WHERE occurrence_uid = ?
                            """,
                            (
                                LifecycleState.SUPERSEDED_JOIN,
                                joined_uid,
                                ack_epoch,
                                src.occurrence_uid,
                            ),
                        )
                        self._record_event(
                            session_id,
                            ack_epoch,
                            src.occurrence_uid,
                            "SUPERSEDED_JOIN",
                            {"joined_into": joined_uid},
                        )
                        superseded_uids.append(src.occurrence_uid)
                        invalidated_uids.add(src.occurrence_uid)

                elif kind == EventClassification.MARKED_REVISION:
                    assert action.host_message is not None
                    assert action.host_position is not None
                    orig = action.source_records[0]
                    rev_uid = self._append_immutable_occurrence(
                        session_id=session_id,
                        seq_num=next_seq,
                        ack_epoch=ack_epoch,
                        host_position=action.host_position,
                        host_msg=action.host_message,
                        origin_kind=OriginKind.MARKED_REVISION,
                        conflict_mark=action.conflict_mark
                        or ConflictMark.DOUBT_MARKED_COPY,
                        revises_uid=orig.occurrence_uid,
                        parent_uids=(orig.occurrence_uid,),
                        revision_number=orig.revision_number + 1,
                    )
                    next_seq += 1
                    created_uids.append(rev_uid)
                    self.conn.execute(
                        """
                        UPDATE active_projection
                        SET is_active = 0,
                            active_position = NULL,
                            lifecycle_state = ?,
                            superseded_by_uid = ?,
                            preserved_conflict_original = 1,
                            updated_ack_epoch = ?
                        WHERE occurrence_uid = ?
                        """,
                        (
                            LifecycleState.SUPERSEDED_MUTATION,
                            rev_uid,
                            ack_epoch,
                            orig.occurrence_uid,
                        ),
                    )
                    self._record_event(
                        session_id,
                        ack_epoch,
                        orig.occurrence_uid,
                        "SUPERSEDED_MUTATION",
                        {
                            "marked_revision_uid": rev_uid,
                            "conflict_mark": ConflictMark.DOUBT_MARKED_COPY,
                        },
                    )
                    superseded_uids.append(orig.occurrence_uid)
                    invalidated_uids.add(orig.occurrence_uid)

            updated_active = self.get_active_occurrences(session_id)
            self._reconcile_context_items(
                session_id=session_id,
                ack_epoch=ack_epoch,
                active_records=updated_active,
                invalidated_uids=invalidated_uids,
            )

            view_digest = compute_active_view_digest(updated_active)
            action_counts = plan.counts_by_kind()
            self.conn.execute(
                "UPDATE sessions SET current_ack_epoch = ? WHERE session_id = ?",
                (ack_epoch, session_id),
            )
            self.conn.execute(
                """
                INSERT INTO ack_boundaries (
                    session_id,
                    ack_epoch,
                    host_view_length,
                    active_count,
                    active_view_digest,
                    action_counts_json,
                    recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    ack_epoch,
                    len(host_messages),
                    len(updated_active),
                    view_digest,
                    json.dumps(action_counts, separators=(",", ":")),
                    _utc_now_iso(),
                ),
            )
            total_raw_row = self.conn.execute(
                "SELECT COUNT(*) AS cnt FROM occurrences WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            raw_total = int(total_raw_row["cnt"])

        return IngestionReceipt(
            session_id=session_id,
            ack_epoch=ack_epoch,
            host_view_length=len(host_messages),
            active_count=len(updated_active),
            raw_total_count=raw_total,
            active_view_digest=view_digest,
            action_counts=action_counts,
            created_uids=tuple(created_uids),
            superseded_uids=tuple(superseded_uids),
        )

    def _expand_summary_uids(
        self,
        summary_id: str,
        *,
        visiting: Optional[set[str]] = None,
    ) -> list[str]:
        """Recursively resolve ordered leaf occurrence UIDs under a summary node."""
        if visiting is None:
            visiting = set()
        if summary_id in visiting:
            raise SummaryDAGError(
                f"Cycle detected in summary DAG involving '{summary_id}'."
            )
        node_row = self.conn.execute(
            "SELECT summary_id, session_id, level FROM summary_nodes WHERE summary_id = ?",
            (summary_id,),
        ).fetchone()
        if node_row is None:
            raise SummaryDAGError(f"Summary node '{summary_id}' does not exist.")

        edges = self.conn.execute(
            """
            SELECT ord, target_kind, target_id
            FROM summary_edges
            WHERE parent_summary_id = ?
            ORDER BY ord ASC
            """,
            (summary_id,),
        ).fetchall()
        if not edges:
            raise SummaryDAGError(
                f"Summary node '{summary_id}' has zero outgoing edges."
            )

        visiting.add(summary_id)
        leaf_uids: list[str] = []
        for idx, edge in enumerate(edges):
            if int(edge["ord"]) != idx:
                raise SummaryDAGError(
                    f"Non-contiguous edge ordering on summary node '{summary_id}'."
                )
            t_kind = str(edge["target_kind"])
            t_id = str(edge["target_id"])
            if t_kind == "occurrence":
                occ_exists = self.conn.execute(
                    "SELECT 1 FROM occurrences WHERE occurrence_uid = ?",
                    (t_id,),
                ).fetchone()
                if occ_exists is None:
                    raise SummaryDAGError(
                        f"Summary '{summary_id}' links missing occurrence '{t_id}'."
                    )
                leaf_uids.append(t_id)
            elif t_kind == "summary":
                leaf_uids.extend(
                    self._expand_summary_uids(t_id, visiting=visiting)
                )
            else:
                raise SummaryDAGError(
                    f"Unknown summary edge target_kind '{t_kind}' on '{summary_id}'."
                )
        visiting.remove(summary_id)
        return leaf_uids

    def lcm_expand(self, summary_id: str) -> list[OccurrenceRecord]:
        """Losslessly reconstruct ordered raw OccurrenceRecords under a summary node."""
        leaf_uids = self._expand_summary_uids(summary_id)
        records: list[OccurrenceRecord] = []
        for uid in leaf_uids:
            rec = self.get_occurrence_by_uid(uid)
            if rec is None:
                raise SummaryDAGError(
                    f"Missing raw occurrence '{uid}' during lcm_expand('{summary_id}')."
                )
            records.append(rec)
        return records

    def _reconcile_context_items(
        self,
        *,
        session_id: str,
        ack_epoch: int,
        active_records: Sequence[OccurrenceRecord],
        invalidated_uids: set[str],
    ) -> None:
        """Maintain active context_items over valid summary nodes + active occurrences."""
        active_uids = [r.occurrence_uid for r in active_records]
        pos_by_uid = {uid: idx for idx, uid in enumerate(active_uids)}

        active_summaries = self.get_summary_nodes(session_id, active_only=True)
        valid_spans: list[tuple[int, int, int, str]] = []
        # tuple: (start_pos, end_pos_exclusive, level, summary_id)

        for node in active_summaries:
            try:
                covered_uids = self._expand_summary_uids(node.summary_id)
            except SummaryDAGError:
                covered_uids = []

            is_valid = bool(covered_uids) and not (
                invalidated_uids.intersection(covered_uids)
            )
            start_pos: Optional[int] = None
            if is_valid:
                first_uid = covered_uids[0]
                if first_uid not in pos_by_uid:
                    is_valid = False
                else:
                    start_pos = pos_by_uid[first_uid]
                    end_pos = start_pos + len(covered_uids)
                    if active_uids[start_pos:end_pos] != covered_uids:
                        is_valid = False

            if not is_valid:
                self.conn.execute(
                    """
                    UPDATE summary_nodes
                    SET status = 'superseded', invalidated_ack_epoch = ?
                    WHERE summary_id = ? AND status = 'active'
                    """,
                    (ack_epoch, node.summary_id),
                )
            else:
                assert start_pos is not None
                valid_spans.append(
                    (
                        start_pos,
                        start_pos + len(covered_uids),
                        node.level,
                        node.summary_id,
                    )
                )

        # Greedily select maximal highest-level non-overlapping valid summaries
        spans_by_start: dict[int, list[tuple[int, int, str]]] = {}
        for s_pos, e_pos, lvl, s_id in valid_spans:
            spans_by_start.setdefault(s_pos, []).append((e_pos, lvl, s_id))
        for candidate_list in spans_by_start.values():
            candidate_list.sort(key=lambda item: (-(item[0]), -item[1], item[2]))

        self.conn.execute(
            "DELETE FROM context_items WHERE session_id = ?", (session_id,)
        )
        cursor = 0
        ord_idx = 0
        total_active = len(active_uids)
        while cursor < total_active:
            candidates = spans_by_start.get(cursor, [])
            chosen_summary: Optional[tuple[int, int, str]] = None
            for e_pos, lvl, s_id in candidates:
                if e_pos <= total_active:
                    chosen_summary = (e_pos, lvl, s_id)
                    break
            if chosen_summary is not None:
                e_pos, _, s_id = chosen_summary
                self.conn.execute(
                    """
                    INSERT INTO context_items (session_id, item_ord, item_kind, item_id)
                    VALUES (?, ?, 'summary', ?)
                    """,
                    (session_id, ord_idx, s_id),
                )
                cursor = e_pos
            else:
                self.conn.execute(
                    """
                    INSERT INTO context_items (session_id, item_ord, item_kind, item_id)
                    VALUES (?, ?, 'occurrence', ?)
                    """,
                    (session_id, ord_idx, active_uids[cursor]),
                )
                cursor += 1
            ord_idx += 1

    def compact_session(
        self,
        session_id: str,
        *,
        leaf_chunk_size: int = 6,
        fanout: int = 2,
        active_tail_keep: int = 6,
        max_levels: int = 4,
    ) -> CompactionReceipt:
        """Compact active occurrences into a multi-level hierarchical summary DAG."""
        if leaf_chunk_size < 2:
            raise ValueError("leaf_chunk_size must be >= 2")
        if fanout < 2:
            raise ValueError("fanout must be >= 2")
        if active_tail_keep < 0:
            raise ValueError("active_tail_keep must be >= 0")
        if max_levels < 1:
            raise ValueError("max_levels must be >= 1")

        with self.conn:
            ack_epoch = self._ensure_session(session_id)
            active_records = self.get_active_occurrences(session_id)
            total_active = len(active_records)
            compact_limit = max(0, total_active - active_tail_keep)

            current_items = self.get_context_items(session_id)
            if not current_items and active_records:
                self._reconcile_context_items(
                    session_id=session_id,
                    ack_epoch=ack_epoch,
                    active_records=active_records,
                    invalidated_uids=set(),
                )
                current_items = self.get_context_items(session_id)

            summary_map = {
                s.summary_id: s
                for s in self.get_summary_nodes(session_id, active_only=True)
            }
            occ_by_uid = {r.occurrence_uid: r for r in active_records}

            # Partition existing context items into compactable prefix and protected tail
            prefix_tokens: list[tuple[str, str, int, int]] = []
            # tuple: (kind, id, level, leaf_count)
            tail_tokens: list[tuple[str, str]] = []
            covered_so_far = 0

            for item in current_items:
                if item.item_kind == "summary":
                    s_rec = summary_map[item.item_id]
                    span = s_rec.leaf_count
                    if covered_so_far + span <= compact_limit:
                        prefix_tokens.append(
                            ("summary", item.item_id, s_rec.level, span)
                        )
                    else:
                        tail_tokens.append(("summary", item.item_id))
                    covered_so_far += span
                else:
                    if covered_so_far + 1 <= compact_limit:
                        prefix_tokens.append(("occurrence", item.item_id, 0, 1))
                    else:
                        tail_tokens.append(("occurrence", item.item_id))
                    covered_so_far += 1

            created_ids: list[str] = []
            levels_created: dict[int, int] = {}

            # Stage 1: Compact contiguous raw occurrence runs into Level-1 leaf summaries
            stage1_tokens: list[tuple[str, str, int, int]] = []
            idx = 0
            while idx < len(prefix_tokens):
                kind, item_id, lvl, cnt = prefix_tokens[idx]
                if kind != "occurrence":
                    stage1_tokens.append((kind, item_id, lvl, cnt))
                    idx += 1
                    continue

                run_end = idx
                while (
                    run_end < len(prefix_tokens)
                    and prefix_tokens[run_end][0] == "occurrence"
                ):
                    run_end += 1

                cursor = idx
                while cursor + leaf_chunk_size <= run_end:
                    chunk_uids = [
                        prefix_tokens[k][1]
                        for k in range(cursor, cursor + leaf_chunk_size)
                    ]
                    chunk_occs = [occ_by_uid[u] for u in chunk_uids]
                    s_seq = self._next_summary_seq(session_id, 1)
                    s_id = f"sum_{session_id}_L1_{s_seq:04d}"
                    s_text = self.summarizer.summarize_occurrences(chunk_occs)
                    digest = compute_uid_list_digest(chunk_uids)

                    self.conn.execute(
                        """
                        INSERT INTO summary_nodes (
                            summary_id, session_id, level, summary_text, child_kind,
                            leaf_count, source_uid_digest, status, created_ack_epoch,
                            invalidated_ack_epoch
                        ) VALUES (?, ?, 1, ?, 'occurrence', ?, ?, 'active', ?, NULL)
                        """,
                        (
                            s_id,
                            session_id,
                            s_text,
                            len(chunk_uids),
                            digest,
                            ack_epoch,
                        ),
                    )
                    for edge_ord, occ_uid in enumerate(chunk_uids):
                        self.conn.execute(
                            """
                            INSERT INTO summary_edges (parent_summary_id, ord, target_kind, target_id)
                            VALUES (?, ?, 'occurrence', ?)
                            """,
                            (s_id, edge_ord, occ_uid),
                        )

                    summary_map[s_id] = SummaryNodeRecord(
                        summary_id=s_id,
                        session_id=session_id,
                        level=1,
                        summary_text=s_text,
                        child_kind="occurrence",
                        leaf_count=len(chunk_uids),
                        source_uid_digest=digest,
                        status="active",
                        created_ack_epoch=ack_epoch,
                        invalidated_ack_epoch=None,
                    )
                    created_ids.append(s_id)
                    levels_created[1] = levels_created.get(1, 0) + 1
                    stage1_tokens.append(("summary", s_id, 1, len(chunk_uids)))
                    cursor += leaf_chunk_size

                while cursor < run_end:
                    stage1_tokens.append(prefix_tokens[cursor])
                    cursor += 1
                idx = run_end

            # Stage 2: Roll up Level-L summaries into Level-(L+1) parent DAG nodes
            working_tokens = stage1_tokens
            for target_child_lvl in range(1, max_levels):
                next_tokens: list[tuple[str, str, int, int]] = []
                idx = 0
                while idx < len(working_tokens):
                    kind, item_id, lvl, cnt = working_tokens[idx]
                    if kind != "summary" or lvl != target_child_lvl:
                        next_tokens.append((kind, item_id, lvl, cnt))
                        idx += 1
                        continue

                    run_end = idx
                    while (
                        run_end < len(working_tokens)
                        and working_tokens[run_end][0] == "summary"
                        and working_tokens[run_end][2] == target_child_lvl
                    ):
                        run_end += 1

                    cursor = idx
                    parent_lvl = target_child_lvl + 1
                    while cursor + fanout <= run_end:
                        child_ids = [
                            working_tokens[k][1]
                            for k in range(cursor, cursor + fanout)
                        ]
                        child_meta = [
                            (
                                cid,
                                summary_map[cid].summary_text,
                                summary_map[cid].leaf_count,
                            )
                            for cid in child_ids
                        ]
                        leaf_uids: list[str] = []
                        for cid in child_ids:
                            leaf_uids.extend(self._expand_summary_uids(cid))

                        s_seq = self._next_summary_seq(session_id, parent_lvl)
                        s_id = f"sum_{session_id}_L{parent_lvl}_{s_seq:04d}"
                        s_text = self.summarizer.summarize_child_summaries(
                            child_meta, level=parent_lvl
                        )
                        digest = compute_uid_list_digest(leaf_uids)

                        self.conn.execute(
                            """
                            INSERT INTO summary_nodes (
                                summary_id, session_id, level, summary_text, child_kind,
                                leaf_count, source_uid_digest, status, created_ack_epoch,
                                invalidated_ack_epoch
                            ) VALUES (?, ?, ?, ?, 'summary', ?, ?, 'active', ?, NULL)
                            """,
                            (
                                s_id,
                                session_id,
                                parent_lvl,
                                s_text,
                                len(leaf_uids),
                                digest,
                                ack_epoch,
                            ),
                        )
                        for edge_ord, cid in enumerate(child_ids):
                            self.conn.execute(
                                """
                                INSERT INTO summary_edges (parent_summary_id, ord, target_kind, target_id)
                                VALUES (?, ?, 'summary', ?)
                                """,
                                (s_id, edge_ord, cid),
                            )

                        summary_map[s_id] = SummaryNodeRecord(
                            summary_id=s_id,
                            session_id=session_id,
                            level=parent_lvl,
                            summary_text=s_text,
                            child_kind="summary",
                            leaf_count=len(leaf_uids),
                            source_uid_digest=digest,
                            status="active",
                            created_ack_epoch=ack_epoch,
                            invalidated_ack_epoch=None,
                        )
                        created_ids.append(s_id)
                        levels_created[parent_lvl] = (
                            levels_created.get(parent_lvl, 0) + 1
                        )
                        next_tokens.append(
                            ("summary", s_id, parent_lvl, len(leaf_uids))
                        )
                        cursor += fanout

                    while cursor < run_end:
                        next_tokens.append(working_tokens[cursor])
                        cursor += 1
                    idx = run_end
                working_tokens = next_tokens

            # Write updated context_items manifest
            self.conn.execute(
                "DELETE FROM context_items WHERE session_id = ?", (session_id,)
            )
            final_manifest: list[tuple[str, str]] = [
                (k, i) for k, i, _, _ in working_tokens
            ] + tail_tokens
            for ord_idx, (k, i) in enumerate(final_manifest):
                self.conn.execute(
                    """
                    INSERT INTO context_items (session_id, item_ord, item_kind, item_id)
                    VALUES (?, ?, ?, ?)
                    """,
                    (session_id, ord_idx, k, i),
                )

            max_lvl_row = self.conn.execute(
                """
                SELECT COALESCE(MAX(level), 0) AS max_lvl
                FROM summary_nodes
                WHERE session_id = ? AND status = 'active'
                """,
                (session_id,),
            ).fetchone()
            max_lvl = int(max_lvl_row["max_lvl"])

        return CompactionReceipt(
            session_id=session_id,
            created_summary_ids=tuple(created_ids),
            levels_created=levels_created,
            context_item_count=len(final_manifest),
            active_occurrence_count=total_active,
            max_dag_level=max_lvl,
        )

    def reconstruct_active_transcript(
        self, session_id: str
    ) -> list[OccurrenceRecord]:
        """Reconstruct 100% of active host occurrences via recursive lcm_expand + tail."""
        items = self.get_context_items(session_id)
        if not items:
            return self.get_active_occurrences(session_id)

        reconstructed: list[OccurrenceRecord] = []
        for item in items:
            if item.item_kind == "summary":
                reconstructed.extend(self.lcm_expand(item.item_id))
            elif item.item_kind == "occurrence":
                rec = self.get_occurrence_by_uid(item.item_id)
                if rec is None:
                    raise SummaryDAGError(
                        f"Context tail item references missing occurrence '{item.item_id}'."
                    )
                reconstructed.append(rec)
            else:
                raise SummaryDAGError(
                    f"Unknown context item_kind '{item.item_kind}'."
                )
        return reconstructed

    def grep(
        self,
        session_id: str,
        pattern: str,
        *,
        regex: bool = True,
        scope: str = "all",
        active_only: bool = False,
        case_sensitive: bool = False,
    ) -> list[GrepMatch]:
        """Search raw occurrences and/or hierarchical summary DAG nodes."""
        if scope not in ("all", "raw", "summaries"):
            raise ValueError("scope must be 'all', 'raw', or 'summaries'")

        flags = 0 if case_sensitive else re.IGNORECASE
        compiled = re.compile(pattern if regex else re.escape(pattern), flags)
        matches: list[GrepMatch] = []

        if scope in ("all", "summaries"):
            for node in self.get_summary_nodes(
                session_id, active_only=active_only
            ):
                if compiled.search(node.summary_text):
                    try:
                        src_uids = tuple(
                            self._expand_summary_uids(node.summary_id)
                        )
                    except SummaryDAGError:
                        src_uids = ()
                    matches.append(
                        GrepMatch(
                            match_kind="summary",
                            item_id=node.summary_id,
                            role_or_level=f"L{node.level}",
                            is_active=(node.status == "active"),
                            lifecycle_state=node.status,
                            conflict_mark=None,
                            matched_text=node.summary_text,
                            source_occurrence_uids=src_uids,
                        )
                    )

        if scope in ("all", "raw"):
            records = (
                self.get_active_occurrences(session_id)
                if active_only
                else self.get_all_occurrences(session_id)
            )
            for rec in records:
                if compiled.search(rec.content) or (
                    rec.conflict_mark and compiled.search(rec.conflict_mark)
                ):
                    matches.append(
                        GrepMatch(
                            match_kind="occurrence",
                            item_id=rec.occurrence_uid,
                            role_or_level=rec.role,
                            is_active=rec.is_active,
                            lifecycle_state=rec.lifecycle_state,
                            conflict_mark=rec.conflict_mark,
                            matched_text=rec.content,
                            source_occurrence_uids=(rec.occurrence_uid,),
                        )
                    )
        return matches
