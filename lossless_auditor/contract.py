"""Formal message-occurrence identity contract and host-transcript view classifier.

Implements deterministic occurrence alignment between an acknowledged active store
projection and an incoming host-harness transcript view. Distinguishes:
- REPLAY: idempotent re-delivery of an already-acknowledged occurrence
- NEW_APPEND: genuine new message occurrence beyond the acknowledged active view
- JOINED_TURN: host coalescing of consecutive same-role occurrences into one row
- UNDO_ROLLBACK: host truncation or branch rollback of previously active rows
- RETRY_BRANCH: replacement tail branch carrying explicit fresh occurrence identity
- MARKED_REVISION: doubt-favors-marked-copy preservation when an acknowledged
  occurrence mutates without updated host ID or advancing timestamp
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Any, Optional, Sequence
import unicodedata


class OriginKind:
    """Immutable creation provenance assigned to each raw occurrence row."""

    NEW_APPEND = "NEW_APPEND"
    JOINED_TURN = "JOINED_TURN"
    MARKED_REVISION = "MARKED_REVISION"
    RETRY_BRANCH = "RETRY_BRANCH"


class EventClassification:
    """Per-item classification produced when aligning a host view to active state."""

    REPLAY = "REPLAY"
    NEW_APPEND = "NEW_APPEND"
    JOINED_TURN = "JOINED_TURN"
    UNDO_ROLLBACK = "UNDO_ROLLBACK"
    MARKED_REVISION = "MARKED_REVISION"
    RETRY_BRANCH = "RETRY_BRANCH"


class ConflictMark:
    """Explicit conflict marker tags under the doubt-favors-marked-copy principle."""

    DOUBT_MARKED_COPY = "DOUBT_MARKED_COPY"


class LifecycleState:
    """Active-projection lifecycle states over immutable raw occurrences."""

    ACTIVE = "active"
    ROLLED_BACK = "rolled_back"
    SUPERSEDED_JOIN = "superseded_join"
    SUPERSEDED_MUTATION = "superseded_mutation"
    SUPERSEDED_RETRY = "superseded_retry"


JOIN_SEPARATORS: tuple[str, ...] = ("", " ", "\n", "\n\n")


@dataclass(frozen=True)
class HostMessage:
    """Single message row observed in a host-harness transcript snapshot."""

    role: str
    content: str
    host_id: Optional[str] = None
    timestamp: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OccurrenceRecord:
    """Immutable raw message occurrence paired with its current projection state."""

    occurrence_uid: str
    session_id: str
    seq_num: int
    ack_epoch_created: int
    observed_position: int
    role: str
    content: str
    host_id: Optional[str]
    host_timestamp: Optional[str]
    raw_sha256: str
    canonical_sha256: str
    origin_kind: str
    conflict_mark: Optional[str]
    revises_uid: Optional[str]
    parent_uids: tuple[str, ...]
    revision_number: int
    metadata: dict[str, Any]
    is_active: bool = True
    active_position: Optional[int] = None
    lifecycle_state: str = LifecycleState.ACTIVE
    superseded_by_uid: Optional[str] = None
    preserved_conflict_original: bool = False
    updated_ack_epoch: int = 0


@dataclass(frozen=True)
class ClassifiedAction:
    """Single deterministic transition action in a post-turn classification plan."""

    kind: str
    host_position: Optional[int]
    host_message: Optional[HostMessage]
    source_records: tuple[OccurrenceRecord, ...] = ()
    conflict_mark: Optional[str] = None
    reason: str = ""


@dataclass(frozen=True)
class TurnClassificationPlan:
    """Complete reconciliation plan aligning an incoming host view to active state."""

    actions: tuple[ClassifiedAction, ...]
    host_view_length: int
    prior_active_count: int

    def counts_by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = {
            EventClassification.REPLAY: 0,
            EventClassification.NEW_APPEND: 0,
            EventClassification.JOINED_TURN: 0,
            EventClassification.UNDO_ROLLBACK: 0,
            EventClassification.MARKED_REVISION: 0,
            EventClassification.RETRY_BRANCH: 0,
        }
        for action in self.actions:
            counts[action.kind] = counts.get(action.kind, 0) + 1
        return counts


def canonical_role(role: str) -> str:
    """Normalize role identifiers across host serialization styles."""
    return role.strip().lower()


def canonical_text(content: str) -> str:
    """Normalize Unicode form and line endings without discarding lexical edits."""
    normalized_newlines = content.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", normalized_newlines)


def compute_raw_sha256(role: str, content: str) -> str:
    """Compute collision-free SHA-256 over exact raw role and content bytes."""
    framed = f"{len(role)}:{role}\x00{content}".encode("utf-8")
    return hashlib.sha256(framed).hexdigest()


def compute_canonical_sha256(role: str, content: str) -> str:
    """Compute collision-free SHA-256 over canonicalized role and content."""
    c_role = canonical_role(role)
    c_text = canonical_text(content)
    framed = f"{len(c_role)}:{c_role}\x00{c_text}".encode("utf-8")
    return hashlib.sha256(framed).hexdigest()


def compute_uid_list_digest(uids: Sequence[str]) -> str:
    """Compute SHA-256 commitment over an ordered sequence of occurrence UIDs."""
    payload = json.dumps(list(uids), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_timestamp_value(ts: Optional[str]) -> Optional[float]:
    """Parse ISO-8601 or numeric timestamps into comparable epoch seconds."""
    if ts is None:
        return None
    raw = ts.strip()
    if not raw:
        return None
    try:
        val = float(raw)
        return val if math.isfinite(val) else None
    except ValueError:
        pass
    iso_candidate = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def timestamps_equal(ts_a: Optional[str], ts_b: Optional[str]) -> bool:
    """Return True if two non-null timestamps denote the same instant or string."""
    if ts_a is None or ts_b is None:
        return ts_a is None and ts_b is None
    if ts_a.strip() == ts_b.strip():
        return True
    parsed_a = _parse_timestamp_value(ts_a)
    parsed_b = _parse_timestamp_value(ts_b)
    if parsed_a is not None and parsed_b is not None:
        return abs(parsed_a - parsed_b) < 1e-9
    return False


def timestamps_strictly_advanced(
    prior_ts: Optional[str], candidate_ts: Optional[str]
) -> bool:
    """Return True only when both timestamps parse cleanly and candidate > prior.

    Under doubt-favors-marked-copy, missing or unparseable timestamps return False.
    """
    parsed_prior = _parse_timestamp_value(prior_ts)
    parsed_cand = _parse_timestamp_value(candidate_ts)
    if parsed_prior is None or parsed_cand is None:
        return False
    return parsed_cand > parsed_prior + 1e-9


def is_unchanged_occurrence_match(
    record: OccurrenceRecord, host_msg: HostMessage
) -> bool:
    """Check whether a host row is an unchanged replay of an active occurrence."""
    if canonical_role(record.role) != canonical_role(host_msg.role):
        return False
    if record.canonical_sha256 != compute_canonical_sha256(
        host_msg.role, host_msg.content
    ):
        return False
    if (
        record.host_id is not None
        and host_msg.host_id is not None
        and record.host_id != host_msg.host_id
    ):
        return False
    if (
        record.host_timestamp is not None
        and host_msg.timestamp is not None
        and not timestamps_equal(record.host_timestamp, host_msg.timestamp)
    ):
        return False
    return True


def _match_joined_chunks(
    chunks: Sequence[str],
    target: str,
    idx: int = 0,
    pos: int = 0,
    memo: Optional[dict[tuple[int, int], bool]] = None,
) -> bool:
    """DP check testing whether chunks[idx:] concatenate via allowed join separators."""
    if memo is None:
        memo = {}
    state = (idx, pos)
    if state in memo:
        return memo[state]

    chunk = chunks[idx]
    candidates = [chunk]
    stripped = chunk.rstrip(" ")
    if stripped != chunk and idx < len(chunks) - 1:
        candidates.append(stripped)

    for cand in candidates:
        end_pos = pos + len(cand)
        if not target.startswith(cand, pos):
            continue
        if idx == len(chunks) - 1:
            if end_pos == len(target):
                memo[state] = True
                return True
        else:
            for sep in JOIN_SEPARATORS:
                sep_end = end_pos + len(sep)
                if sep_end <= len(target) and target.startswith(sep, end_pos):
                    if _match_joined_chunks(chunks, target, idx + 1, sep_end, memo):
                        memo[state] = True
                        return True

    memo[state] = False
    return False


def detect_joined_turn_span(
    active_slice: Sequence[OccurrenceRecord],
    host_msg: HostMessage,
    max_span: int = 12,
) -> Optional[int]:
    """Return span k >= 2 if host_msg coalesces active_slice[:k] of the same role."""
    if len(active_slice) < 2:
        return None
    target_role = canonical_role(host_msg.role)
    if canonical_role(active_slice[0].role) != target_role:
        return None
    target_text = canonical_text(host_msg.content)
    upper = min(len(active_slice), max_span)
    chunks: list[str] = [canonical_text(active_slice[0].content)]

    for k in range(2, upper + 1):
        rec = active_slice[k - 1]
        if canonical_role(rec.role) != target_role:
            break
        chunks.append(canonical_text(rec.content))
        min_len = sum(len(c.rstrip(" ")) for c in chunks)
        max_len = sum(len(c) for c in chunks) + 2 * (k - 1)
        if min_len > len(target_text):
            break
        if max_len < len(target_text):
            continue
        if _match_joined_chunks(chunks, target_text):
            return k
    return None


def compute_lcs_anchors(
    active_slice: Sequence[OccurrenceRecord],
    host_slice: Sequence[HostMessage],
) -> list[tuple[int, int]]:
    """Compute order-preserving LCS replay anchors between active and host suffixes."""
    m = len(active_slice)
    n = len(host_slice)
    if m == 0 or n == 0:
        return []

    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        rec = active_slice[i]
        row_cur = dp[i]
        row_next = dp[i + 1]
        for j in range(n - 1, -1, -1):
            if is_unchanged_occurrence_match(rec, host_slice[j]):
                row_cur[j] = 1 + row_next[j + 1]
            else:
                down = row_next[j]
                right = row_cur[j + 1]
                row_cur[j] = down if down >= right else right

    anchors: list[tuple[int, int]] = []
    i = 0
    j = 0
    while i < m and j < n:
        if is_unchanged_occurrence_match(active_slice[i], host_slice[j]) and (
            dp[i][j] == 1 + dp[i + 1][j + 1]
        ):
            anchors.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return anchors


def _has_explicit_fresh_retry_identity(
    prior: OccurrenceRecord,
    candidate: HostMessage,
    *,
    is_tail_gap: bool,
) -> bool:
    """Return True iff candidate proves a fresh tail retry rather than an in-place edit.

    Contract rules:
    1. Mid-transcript modifications (where subsequent turns still anchor-match) are
       never branch retries; they are always treated under doubt-favors-marked-copy.
    2. Reusing the exact same non-null host_id with altered content is an in-place
       mutation of that host message, never a fresh occurrence ID.
    3. At the transcript tail, a distinct non-null host_id OR an unpinned host_id paired
       with a strictly advancing timestamp establishes fresh retry-branch provenance.
    """
    if not is_tail_gap:
        return False
    if (
        prior.host_id is not None
        and candidate.host_id is not None
        and prior.host_id == candidate.host_id
    ):
        return False
    if (
        prior.host_id is not None
        and candidate.host_id is not None
        and prior.host_id != candidate.host_id
    ):
        return True
    if timestamps_strictly_advanced(prior.host_timestamp, candidate.timestamp):
        return True
    if bool(candidate.metadata.get("explicit_retry")):
        return True
    return False


class OccurrenceContract:
    """Stateless formal occurrence-contract alignment and classification engine."""

    def classify_view(
        self,
        active_records: Sequence[OccurrenceRecord],
        host_messages: Sequence[HostMessage],
    ) -> TurnClassificationPlan:
        """Classify an entire post-turn host transcript view against active store rows."""
        ordered_active = sorted(
            active_records,
            key=lambda r: (
                r.active_position if r.active_position is not None else r.observed_position,
                r.seq_num,
            ),
        )
        m = len(ordered_active)
        n = len(host_messages)
        actions: list[ClassifiedAction] = []

        # Pass 1: Fast exact prefix scan
        prefix_len = 0
        while prefix_len < m and prefix_len < n:
            if is_unchanged_occurrence_match(
                ordered_active[prefix_len], host_messages[prefix_len]
            ):
                actions.append(
                    ClassifiedAction(
                        kind=EventClassification.REPLAY,
                        host_position=prefix_len,
                        host_message=host_messages[prefix_len],
                        source_records=(ordered_active[prefix_len],),
                        reason="Exact prefix replay match on role, canonical digest, and host identity.",
                    )
                )
                prefix_len += 1
            else:
                break

        if prefix_len == m and prefix_len == n:
            return TurnClassificationPlan(
                actions=tuple(actions),
                host_view_length=n,
                prior_active_count=m,
            )

        if prefix_len == m and prefix_len < n:
            for j in range(prefix_len, n):
                actions.append(
                    ClassifiedAction(
                        kind=EventClassification.NEW_APPEND,
                        host_position=j,
                        host_message=host_messages[j],
                        reason="Appended past previously acknowledged active transcript boundary.",
                    )
                )
            return TurnClassificationPlan(
                actions=tuple(actions),
                host_view_length=n,
                prior_active_count=m,
            )

        # Pass 2: LCS anchor alignment on divergent suffixes
        active_rem = ordered_active[prefix_len:]
        host_rem = host_messages[prefix_len:]
        anchors = compute_lcs_anchors(active_rem, host_rem)

        prev_ai = 0
        prev_hj = 0
        for anchor_ai, anchor_hj in anchors:
            if anchor_ai > prev_ai or anchor_hj > prev_hj:
                self._resolve_gap(
                    actions=actions,
                    active_gap=active_rem[prev_ai:anchor_ai],
                    host_gap=host_rem[prev_hj:anchor_hj],
                    host_offset=prefix_len + prev_hj,
                    is_tail_gap=False,
                )
            rec = active_rem[anchor_ai]
            h_msg = host_rem[anchor_hj]
            actions.append(
                ClassifiedAction(
                    kind=EventClassification.REPLAY,
                    host_position=prefix_len + anchor_hj,
                    host_message=h_msg,
                    source_records=(rec,),
                    reason="Post-divergence LCS anchor replay match.",
                )
            )
            prev_ai = anchor_ai + 1
            prev_hj = anchor_hj + 1

        if prev_ai < len(active_rem) or prev_hj < len(host_rem):
            self._resolve_gap(
                actions=actions,
                active_gap=active_rem[prev_ai:],
                host_gap=host_rem[prev_hj:],
                host_offset=prefix_len + prev_hj,
                is_tail_gap=True,
            )

        return TurnClassificationPlan(
            actions=tuple(actions),
            host_view_length=n,
            prior_active_count=m,
        )

    def _resolve_gap(
        self,
        *,
        actions: list[ClassifiedAction],
        active_gap: Sequence[OccurrenceRecord],
        host_gap: Sequence[HostMessage],
        host_offset: int,
        is_tail_gap: bool,
    ) -> None:
        """Deterministically classify all unmatched rows inside an alignment gap."""
        ia = 0
        ih = 0
        len_a = len(active_gap)
        len_h = len(host_gap)

        while ia < len_a or ih < len_h:
            if ia < len_a and ih == len_h:
                actions.append(
                    ClassifiedAction(
                        kind=EventClassification.UNDO_ROLLBACK,
                        host_position=None,
                        host_message=None,
                        source_records=(active_gap[ia],),
                        reason="Previously acknowledged occurrence absent from host view (undo/truncation).",
                    )
                )
                ia += 1
                continue

            if ia == len_a and ih < len_h:
                actions.append(
                    ClassifiedAction(
                        kind=EventClassification.NEW_APPEND,
                        host_position=host_offset + ih,
                        host_message=host_gap[ih],
                        reason="New occurrence inserted by host with no unaligned predecessor.",
                    )
                )
                ih += 1
                continue

            cur_a = active_gap[ia]
            cur_h = host_gap[ih]
            cur_host_pos = host_offset + ih

            # 1. Check whether host coalesced consecutive same-role active rows
            join_span = detect_joined_turn_span(active_gap[ia:], cur_h)
            if join_span is not None:
                merged_records = tuple(active_gap[ia : ia + join_span])
                actions.append(
                    ClassifiedAction(
                        kind=EventClassification.JOINED_TURN,
                        host_position=cur_host_pos,
                        host_message=cur_h,
                        source_records=merged_records,
                        reason=f"Host coalesced {join_span} consecutive '{cur_h.role}' occurrences into a single turn.",
                    )
                )
                ia += join_span
                ih += 1
                continue

            # 2. Role mismatch at tail vs mid-transcript
            if canonical_role(cur_a.role) != canonical_role(cur_h.role):
                if is_tail_gap:
                    branch_root = cur_a
                    while ia < len_a:
                        actions.append(
                            ClassifiedAction(
                                kind=EventClassification.UNDO_ROLLBACK,
                                host_position=None,
                                host_message=None,
                                source_records=(active_gap[ia],),
                                reason="Tail occurrence rolled back by divergent-role retry branch.",
                            )
                        )
                        ia += 1
                    first_branch = True
                    while ih < len_h:
                        actions.append(
                            ClassifiedAction(
                                kind=(
                                    EventClassification.RETRY_BRANCH
                                    if first_branch
                                    else EventClassification.NEW_APPEND
                                ),
                                host_position=host_offset + ih,
                                host_message=host_gap[ih],
                                source_records=(branch_root,) if first_branch else (),
                                reason=(
                                    "Fresh retry branch replacing rolled-back tail occurrence."
                                    if first_branch
                                    else "Subsequent message on retried transcript branch."
                                ),
                            )
                        )
                        first_branch = False
                        ih += 1
                    continue

                # Mid-transcript role replacement without proof: preserve original + mark copy
                actions.append(
                    ClassifiedAction(
                        kind=EventClassification.MARKED_REVISION,
                        host_position=cur_host_pos,
                        host_message=cur_h,
                        source_records=(cur_a,),
                        conflict_mark=ConflictMark.DOUBT_MARKED_COPY,
                        reason="Mid-transcript role/content replacement; doubt-favors-marked-copy.",
                    )
                )
                ia += 1
                ih += 1
                continue

            # 3. Same role, altered canonical content: check fresh retry vs doubtful mutation
            if _has_explicit_fresh_retry_identity(
                cur_a, cur_h, is_tail_gap=is_tail_gap
            ):
                branch_root = cur_a
                while ia < len_a:
                    actions.append(
                        ClassifiedAction(
                            kind=EventClassification.UNDO_ROLLBACK,
                            host_position=None,
                            host_message=None,
                            source_records=(active_gap[ia],),
                            reason="Tail occurrence rolled back ahead of explicitly identified retry branch.",
                        )
                    )
                    ia += 1
                first_branch = True
                while ih < len_h:
                    actions.append(
                        ClassifiedAction(
                            kind=(
                                EventClassification.RETRY_BRANCH
                                if first_branch
                                else EventClassification.NEW_APPEND
                            ),
                            host_position=host_offset + ih,
                            host_message=host_gap[ih],
                            source_records=(branch_root,) if first_branch else (),
                            reason=(
                                "Explicit fresh host identity/timestamp on tail retry branch."
                                if first_branch
                                else "Subsequent turn appended on fresh retry branch."
                            ),
                        )
                    )
                    first_branch = False
                    ih += 1
                continue

            # 4. Doubt-favors-marked-copy: preserve original immutable row + append marked copy
            actions.append(
                ClassifiedAction(
                    kind=EventClassification.MARKED_REVISION,
                    host_position=cur_host_pos,
                    host_message=cur_h,
                    source_records=(cur_a,),
                    conflict_mark=ConflictMark.DOUBT_MARKED_COPY,
                    reason=(
                        "Previously acknowledged occurrence mutated without fresh host ID "
                        "or strictly advancing timestamp; doubt-favors-marked-copy."
                    ),
                )
            )
            ia += 1
            ih += 1
