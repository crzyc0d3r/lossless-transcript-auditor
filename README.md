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

![Transcript snapshots are reconciled with raw occurrences and a summary graph before two independent audits.](docs/architecture.svg)

---

## Core Mechanisms

### 1. Formal Occurrence Identity Contract (`lossless_auditor/contract.py`)
Aligns the store's acknowledged active projection $`A = [a_0, \dots, a_{m-1}]`$ against an incoming host transcript snapshot $`H = [h_0, \dots, h_{n-1}]`$ via exact prefix scanning followed by order-preserving Longest Common Subsequence (LCS) anchor partitioning:

| Classification | Trigger Condition | Storage & Projection Effect |
| :--- | :--- | :--- |
| `REPLAY` | Matching canonical role, canonical SHA-256 digest, and compatible `host_id` / `timestamp` | Zero new rows; idempotent confirmation (updates `active_position` only if an earlier join shifted indices) |
| `NEW_APPEND` | Unaligned host row beyond acknowledged active prefix or anchor | Appends immutable occurrence with `origin_kind="NEW_APPEND"` |
| `JOINED_TURN` | Host row canonical content equals concatenation of $`k \ge 2`$ consecutive same-role active rows | Preserves pre-join raw rows (`superseded_join`) and appends joined active row linked via `parent_uids` |
| `UNDO_ROLLBACK` | Previously active occurrence absent from host view | Deactivates row in `active_projection` (`rolled_back`) while keeping raw history auditable |
| `RETRY_BRANCH` | Tail replacement with a distinct non-null `host_id`, or an unpinned ID plus an advancing timestamp or `explicit_retry` flag | Rolls back truncated tail and appends fresh branch linked to branch predecessor |
| `MARKED_REVISION` | Changed content with the same non-null `host_id`, a mid-history edit, or a tail edit without fresh retry evidence | **Doubt-favors-marked-copy**: preserves original immutable row (`preserved_conflict_original=1`) and appends revision tagged `DOUBT_MARKED_COPY` |
Use `--json` for structured output. The fault-injection example deliberately breaks a summary link and exits with status `1` when the audit detects it.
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
| `tests/test_use_cases.py` | End-to-end unit tests covering all three practical use cases, baseline differentiation, deep copy isolation, strict input validation, `PYTHONHASHSEED` determinism, and benchmark CLI schema verification. |
| `use_cases/__init__.py` | Registry and deterministic runner (`run_all_use_cases`, `list_use_cases`) for all practical use-case modules. |
| `use_cases/__main__.py` | CLI entrypoint enabling `python -m use_cases` (`--json`, `--case`, `--seed`). |
| `use_cases/_validation.py` | Shared strict input validation (rejecting booleans as integers, non-finite floats, empty/duplicate/unhashable inputs) and deep defensive copy helpers. |
| `use_cases/compliance_audit_pipeline.py` | Multi-session regulated advisory transcript forensics exercising replay deduplication, joined-turn lineage, `DOUBT_MARKED_COPY` conflict dossiers, and a SQLite slot-overwrite baseline comparison. |
| `use_cases/context_window_compaction.py` | Long-horizon incident-response DAG compaction, selective undo summary invalidation, `grep` + `lcm_expand` lossless needle recall, and an equal-character-budget sliding-window baseline comparison. |
| `use_cases/storage_integrity_verifier.py` | Multi-session storage fleet triage detecting all five discrepancy classes (including count-balanced and same-length corruptions) against a lightweight row-count/role baseline. |
| `benchmarks/__init__.py` | Benchmark package exports (`run_benchmarks`). |
| `benchmarks/bench_use_cases.py` | Offline wall-clock (`time.perf_counter`) and isolated `tracemalloc` benchmark harness comparing core pipelines against baselines and multi-scale workloads (`--runs`, `--seed`, `--json`). |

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

---

## Practical Use Cases

Three offline, deterministic workflows under `use_cases/` demonstrate how `OccurrenceContract`, `OccurrenceStore`, and `ReconciliationAuditor` solve real operational failure modes compared against standard naive memory implementations:

1. **Regulated Support Transcript Compliance & Conflict Forensics** (`use_cases/compliance_audit_pipeline.py`)
   Ingests multi-session advisory webhook streams containing duplicate callbacks, CRLF/Unicode NFD transport jitter, streamed multi-chunk disclosures coalesced into `JOINED_TURN` rows, and timestamp-less post-hoc edits. Exercises `OccurrenceStore.ingest_turn()`, `compact_session()`, `get_conflict_pairs()`, `grep()`, and `ReconciliationAuditor.audit_session()` to emit tamper-evident `DOUBT_MARKED_COPY` conflict dossiers with cryptographic SHA-256 commitments, compared against a naive SQLite slot-overwrite baseline (`naive_sqlite_slot_overwrite`).
2. **Long-Horizon Incident Agent Context Compaction & Lossless Recall** (`use_cases/context_window_compaction.py`)
   Models a 36-turn (72-message) SRE incident session with mid-session DAG compaction, a dead-end debugging branch rollback (`UNDO_ROLLBACK` + `RETRY_BRANCH`), streamed diagnostic coalescing, and final multi-level compaction (`L1` through `L4`). Quantifies selective summary survival across rollbacks, slot and character context compression, and 100% lossless needle recall via `grep()` + `lcm_expand()`, compared against an equal-character-budget sliding-window baseline (`equal_char_sliding_window`).
3. **Multi-Session Storage Integrity Triage & Fault Localization** (`use_cases/storage_integrity_verifier.py`)
   Audits a 10-session compacted memory fleet combining 3 complex healthy sessions with 7 storage corruptions spanning all five canonical `DiscrepancyCode` classes, including same-length in-place tampering, stripped `DOUBT_MARKED_COPY` marks, dangling summary DAG edges, and count-balanced `LOST_ROW` + `SILENT_DUPLICATE` faults. Compares `ReconciliationAuditor` against a lightweight row-count/position/role baseline (`naive_row_count_role_check`) using strict discrepancy-code-set equality.

Run all three use cases (or a single case) offline with zero API keys:

```bash
python -m use_cases
python -m use_cases --json
python -m use_cases --case context_window_compaction --seed 42 --json
```

---

## Benchmarks

`benchmarks/bench_use_cases.py` benchmarks every practical use case offline using `time.perf_counter()` (with fixture generation and input normalization strictly excluded from timed loops, and automatic inner-loop batching for sub-0.5 ms baselines) and isolated `tracemalloc` peak heap measurements (executed in a separate pass so allocator hooks never perturb latency percentiles). All quality metrics are deterministic for a fixed `--seed`.

```bash
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --runs 12 --seed 42 --json
```

Measured locally on Python 3.13 (Windows, `:memory:` SQLite, `--runs 12 --seed 42`, deterministic offline extractive summarizer):

| Use Case | Core Mean (ms) | Core P50 (ms) | Core P95 (ms) | Core Ops/s | Peak Mem (KB) | Baseline Mean (ms) | Core vs. Baseline Quality Outcome |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `compliance_audit_pipeline` | 48.86 | 48.14 | 52.12 | 20.5 | 223.2 | 2.06 | 100.0% vs. 0.0% original disclosure preservation (0 vs. 8 lost; 8/8 original-only historical grep hits; 724 replays deduplicated; 100% audit PASS) |
| `context_window_compaction` | 76.69 | 76.74 | 81.38 | 13.0 | 623.2 | 0.07 | 8.0x slot / 2.47x char compression (72 -> 9 items, 5,215 -> 2,112 chars, L4 DAG); 7/8 mid-summaries survive undo; 100.0% vs. 16.7% needle recall; 100.0% vs. 43.1% verbatim recovery at equal char budget (31/72 baseline msgs) |
| `storage_integrity_verifier` | 20.96 | 20.90 | 21.17 | 47.7 | 212.5 | 0.32 | 100.0% vs. 42.9% fault detection recall (7/7 vs. 3/7 faults caught; 100% strict code-set localization; 0.0% false positives across 3 healthy sessions) |

Multi-scale DAG compaction profile (`context_window_compaction`, `--seed 42`, `undo_turns=4`, `runs=5` per tier):

| Workload Turns | Active Messages | Context Items | Slot / Char Compression | Max DAG Level | Mean (ms) | P50 (ms) | P95 (ms) | Peak Mem (KB) |
| ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 18 | 36 | 8 | 4.5x / 1.70x | L3 | 27.96 | 27.10 | 30.37 | 326.4 |
| 36 | 72 | 9 | 8.0x / 2.47x | L4 | 78.09 | 77.96 | 83.98 | 623.2 |
| 54 | 108 | 9 | 12.0x / 3.62x | L4 | 140.10 | 140.75 | 142.61 | 888.6 |

Core pipelines trade modest single-digit to tens-of-milliseconds SQLite, SHA-256 commitment, LCS alignment, and DAG verification work for strict auditability, lossless `lcm_expand()` reconstruction, and zero silent data loss compared to destructive or count-only baselines.
