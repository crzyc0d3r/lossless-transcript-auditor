# Occurrence-Contract Enforcer and Storage Auditor for Agent Memory (`lossless-transcript-auditor`)

Immutable message-occurrence contract engine and host-vs-store reconciliation auditor handling replays, retries, undos, and joined turns.

- **Upstream Reference**: [arXiv:2612.25039](https://arxiv.org/abs/2612.25039) | [HTML Paper (v1)](https://arxiv.org/html/2612.25039v1)

---

## Problem Statement

Memory subsystems embedded inside host agent harnesses do **not** own the authoritative session transcript. Between post-turn callbacks, host harnesses routinely:

1. **Replay** already-acknowledged prefix messages or re-send identical transcript snapshots multiple times.
2. **Coalesce (join)** consecutive streamed chunks of the same role into a single merged message row.
3. **Undo / truncate** trailing turns and branch onto a retried prompt sequence.
4. **Mutate** previously acknowledged turns in place—frequently without assigning a fresh message ID or updating the timestamp.

Without a formal **occurrence identity contract** and a deterministic **host-vs-store reconciliation auditor**, naive append or content-hash memory plugins either silently drop edited occurrences or materialize phantom duplicate active rows.

---

## Architecture & Dataflow

```mermaid
flowchart LR
    subgraph Host["Host Agent Harness Views"]
        H1["Post-Turn Snapshot (Replays)"]
        H2["Joined Multi-Chunk Turns"]
        H3["Mid-Session Undo & Retry Branch"]
        H4["Timestamp-less In-Place Edit"]
    end

    subgraph Contract["Occurrence Contract Classifier (contract.py)"]
        C1["Prefix + LCS Anchor Alignment"]
        C2["Join Span & Retry Provenance Check"]
        C3["Doubt-Favors-Marked-Copy Rule"]
    end

    subgraph Store["SQLite Store & Compaction DAG (store.py)"]
        S1["Append-Only Raw Occurrences (SHA-256)"]
        S2["Active Lifecycle Projection & Ack Epochs"]
        S3["Multi-Level Summary DAG (grep + lcm_expand)"]
    end

    subgraph Audit["Reconciliation Auditor (audit.py)"]
        A1["1-to-1 Active Coverage & Commitment Check"]
        A2["DAG Edge & lcm_expand Parity Check"]
        A3["AuditReport Verdict (PASS / FAIL)"]
    end

    H1 --> C1
    H2 --> C1
    H3 --> C1
    H4 --> C1
    C1 --> C2 --> C3
    C3 --> S1
    C3 --> S2
    S1 --> S3
    S2 --> S3
    H1 -. "Authoritative View" .-> A1
    S1 --> A1
    S2 --> A1
    S3 --> A2
    A1 --> A3
    A2 --> A3
```

---

## Core Mechanisms

### 1. Formal Occurrence Identity Contract (`lossless_auditor/contract.py`)
Aligns the store's acknowledged active projection $A = [a_0, \dots, a_{m-1}]$ against an incoming host transcript snapshot $H = [h_0, \dots, h_{n-1}]$ via exact prefix scanning followed by order-preserving Longest Common Subsequence (LCS) anchor partitioning:

| Classification | Trigger Condition | Storage & Projection Effect |
| :--- | :--- | :--- |
| `REPLAY` | Matching canonical role, canonical SHA-256 digest, and compatible `host_id` / `timestamp` | Zero new rows; idempotent confirmation (updates `active_position` only if an earlier join shifted indices) |
| `NEW_APPEND` | Unaligned host row beyond acknowledged active prefix or anchor | Appends immutable occurrence with `origin_kind="NEW_APPEND"` |
| `JOINED_TURN` | Host row canonical content equals concatenation of $k \ge 2$ consecutive same-role active rows | Preserves pre-join raw rows (`superseded_join`) and appends joined active row linked via `parent_uids` |
| `UNDO_ROLLBACK` | Previously active occurrence absent from host view | Deactivates row in `active_projection` (`rolled_back`) while keeping raw history auditable |
| `RETRY_BRANCH` | Tail replacement carrying distinct non-null `host_id` or strictly advancing timestamp | Rolls back truncated tail and appends fresh branch linked to branch predecessor |
| `MARKED_REVISION` | Acknowledged occurrence mutates without distinct `host_id` or advancing timestamp (or mutates mid-history) | **Doubt-favors-marked-copy**: preserves original immutable row (`preserved_conflict_original=1`) and appends revision tagged `DOUBT_MARKED_COPY` |

### 2. Doubt-Favors-Marked-Copy Principle
Whenever an already-acknowledged occurrence changes lexically without unambiguous proof of a fresh tail retry (for example, a modified reply arriving at an existing slot with `timestamp=None`, an unchanged timestamp, or the same `host_id`), overwriting the row destroys historical evidence while ignoring the edit makes active memory stale. Instead, `OccurrenceStore` **never mutates or deletes** rows in `occurrences`:
- The original occurrence remains untouched in `occurrences` with its original `raw_sha256` commitment and `preserved_conflict_original=1`.
- A new immutable occurrence is appended with `origin_kind="MARKED_REVISION"`, `conflict_mark="DOUBT_MARKED_COPY"`, `revises_uid=<original_uid>`, and `revision_number = original.revision_number + 1`.

### 3. Hierarchical Summary Compaction DAG & Lossless `lcm_expand` (`lossless_auditor/store.py`)
Following Lossless Context Management ([arXiv:2612.25039](https://arxiv.org/abs/2612.25039), [HTML v1](https://arxiv.org/html/2612.25039v1)):
- Historical active occurrences are compacted into Level-1 leaf `summary_nodes`, which roll up recursively into Level-2, Level-3, and higher parent DAG nodes (`summary_edges`), leaving an active `context_items` manifest of high-level DAG roots plus a live uncompacted tail.
- Every summary node commits a `source_uid_digest` over its ordered leaf `occurrence_uid`s. If a later mid-session undo or edit invalidates a covered occurrence, only affected ancestor summaries are superseded while unaffected sibling summaries remain active.
- `grep()` executes regex or keyword searches across `"raw"`, `"summaries"`, or `"all"`, returning matching snippets together with resolved `source_occurrence_uids`.
- `lcm_expand(summary_id)` and `reconstruct_active_transcript(session_id)` recursively expand DAG edges back into exact original `OccurrenceRecord` instances with 100% lossless fidelity.

### 4. Deterministic Reconciliation Auditor (`lossless_auditor/audit.py`)
`ReconciliationAuditor.audit_session(store, session_id, host_messages)` verifies raw SHA-256 commitments, conflict-preservation links, 1-to-1 active coverage against the host transcript, and DAG `lcm_expand` parity, emitting a `PASS` or `FAIL` `AuditReport` over five discrepancy classes:

- `LOST_ROW` — Host transcript message missing from the store's active projection.
- `SILENT_DUPLICATE` — Multiple active occurrences mapped to the same host position or replayed message.
- `UNMARKED_MUTATION` — In-place content tamper breaking SHA-256 commitment, stale un-reconciled slot, missing `DOUBT_MARKED_COPY` marker, or missing preserved conflict original.
- `ORPHAN_ACTIVE_ROW` — Active store occurrence absent from the host transcript (e.g., undone turn left active).
- `BROKEN_SUMMARY_LINK` — Missing, cyclic, level-violating, or digest-mismatched summary DAG edge or context manifest entry.

---

## CODE MAP

| File | Responsibility |
| :--- | :--- |
| `lossless_auditor/__init__.py` | Public package exports for contract models, SQLite DAG store, LLM summarizer, and auditor. |
| `lossless_auditor/contract.py` | Occurrence identity rules, NFC/line-ending canonicalization, SHA-256 commitments, LCS alignment, and replay/join/undo/retry/mutation classification. |
| `lossless_auditor/store.py` | Append-only SQLite raw occurrence store, explicit `ack_boundaries`, active lifecycle projection, multi-level summary compaction DAG, `grep()`, and recursive `lcm_expand()`. |
| `lossless_auditor/audit.py` | Host-transcript vs store reconciliation engine emitting structured `AuditReport` (`PASS`/`FAIL`, coverage stats, and discrepancy taxonomy). |
| `lossless_auditor/llm_adapter.py` | Optional stdlib `urllib.request` compaction summarizer (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`) with deterministic TF-salience extractive fallback. |
| `lossless_auditor/cli.py` | 40-turn session simulator exercising replays, mid-session undo/branch retry, joined turns, timestamp-less edits, multi-level compaction, and audit reporting. |
| `lossless_auditor/__main__.py` | Module entrypoint enabling `python -m lossless_auditor`. |
| `tests/__init__.py` | Unit test package marker. |
| `tests/test_auditor.py` | Unit tests covering 5x replay idempotency, timestamp-less mutation preservation, 40-turn DAG `lcm_expand` parity, fault injection detection, temp-dir SQLite persistence, and mocked HTTP summarization. |

---

## Run & Test Instructions

Requires **Python 3.9+** using only the Python standard library (zero external packages to install). All default runs and tests execute against `:memory:` or temporary-directory SQLite databases so no `.db` files are left in the repository.

### Run the 40-Turn Session Simulation & Audit

```bash
python -m lossless_auditor
```

Emit full structured JSON output or test fault injection detection from the CLI:

```bash
python -m lossless_auditor --turns 40 --json
python -m lossless_auditor --inject-fault broken_summary_link
```

### Optional Environment-Variable LLM Summarizer

By default, DAG compaction uses the deterministic offline extractive summarizer. To enable remote summarization via stdlib `urllib.request` during compaction (`--remote-llm` in the CLI, or `AutoCompactionSummarizer(allow_remote=True)` in Python):

```bash
# Option A: OpenAI-compatible endpoint
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"

# Option B: Anthropic Messages endpoint
export ANTHROPIC_API_KEY="sk-ant-..."
export ANTHROPIC_MODEL="<your-provider-model-id>"

python -m lossless_auditor --remote-llm
```

### Run the Unit Test Suite

```bash
python -m unittest discover -s tests -v
```
