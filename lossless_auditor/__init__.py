"""Occurrence-Contract Enforcer and Storage Auditor for Agent Memory."""

from __future__ import annotations

from .audit import (
    AuditDiscrepancy,
    AuditReport,
    DiscrepancyCode,
    ReconciliationAuditor,
)
from .contract import (
    ClassifiedAction,
    ConflictMark,
    EventClassification,
    HostMessage,
    LifecycleState,
    OccurrenceContract,
    OccurrenceRecord,
    OriginKind,
    TurnClassificationPlan,
    canonical_role,
    canonical_text,
    compute_canonical_sha256,
    compute_raw_sha256,
)
from .llm_adapter import (
    AutoCompactionSummarizer,
    CompactionSummarizer,
    DeterministicExtractiveSummarizer,
)
from .store import (
    CompactionReceipt,
    ContextItemRecord,
    GrepMatch,
    IngestionReceipt,
    OccurrenceStore,
    SummaryDAGError,
    SummaryNodeRecord,
)

__all__ = [
    "AuditDiscrepancy",
    "AuditReport",
    "AutoCompactionSummarizer",
    "ClassifiedAction",
    "CompactionReceipt",
    "CompactionSummarizer",
    "ConflictMark",
    "ContextItemRecord",
    "DeterministicExtractiveSummarizer",
    "DiscrepancyCode",
    "EventClassification",
    "GrepMatch",
    "HostMessage",
    "IngestionReceipt",
    "LifecycleState",
    "OccurrenceContract",
    "OccurrenceRecord",
    "OccurrenceStore",
    "OriginKind",
    "ReconciliationAuditor",
    "SummaryDAGError",
    "SummaryNodeRecord",
    "TurnClassificationPlan",
    "canonical_role",
    "canonical_text",
    "compute_canonical_sha256",
    "compute_raw_sha256",
]

__version__ = "0.1.0"
