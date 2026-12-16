"""Optional stdlib HTTP LLM summarizer with deterministic extractive fallback.

Supports optional remote compaction summarization via stdlib ``urllib.request`` when
``OPENAI_API_KEY`` or ``ANTHROPIC_API_KEY`` (paired with ``ANTHROPIC_MODEL``) is
present in the environment. Falls back deterministically to TF-salience extractive
summarization whenever credentials are unset or network calls fail.
"""

from __future__ import annotations

from collections import Counter
import json
import math
import os
import re
from typing import Optional, Protocol, Sequence
import urllib.error
import urllib.request

from .contract import OccurrenceRecord

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:=-]{2,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "will",
        "into",
        "your",
        "are",
        "was",
        "were",
        "been",
        "has",
        "had",
        "not",
        "but",
        "can",
        "all",
        "any",
        "our",
        "out",
        "use",
        "using",
        "used",
        "when",
        "then",
        "than",
        "also",
        "just",
        "more",
        "some",
        "what",
        "which",
        "their",
        "there",
        "about",
        "after",
        "before",
        "would",
        "could",
        "should",
    }
)


class CompactionSummarizer(Protocol):
    """Protocol implemented by summary generators for hierarchical DAG nodes."""

    def summarize_occurrences(
        self,
        occurrences: Sequence[OccurrenceRecord],
        *,
        max_chars: int = 560,
    ) -> str: ...

    def summarize_child_summaries(
        self,
        children: Sequence[tuple[str, str, int]],
        *,
        level: int,
        max_chars: int = 600,
    ) -> str: ...


def _tokenize_salient(text: str) -> list[str]:
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    return [t for t in tokens if t not in _STOPWORDS]


def _score_segments(segments: Sequence[str]) -> list[float]:
    """Score text segments using smoothed inverse-segment-frequency term salience."""
    if not segments:
        return []
    seg_tokens = [_tokenize_salient(seg) for seg in segments]
    doc_freq: Counter[str] = Counter()
    for toks in seg_tokens:
        for unique_tok in set(toks):
            doc_freq[unique_tok] += 1

    total_docs = len(segments)
    scores: list[float] = []
    for idx, (seg, toks) in enumerate(zip(segments, seg_tokens)):
        if not toks:
            scores.append(0.0)
            continue
        tf = Counter(toks)
        salience = 0.0
        for term, count in tf.items():
            idf = math.log((1.0 + total_docs) / (1.0 + doc_freq[term])) + 1.0
            tech_boost = (
                1.35
                if any(ch in term for ch in ("_", "/", ":", "=", "-"))
                or any(ch.isdigit() for ch in term)
                else 1.0
            )
            salience += (1.0 + math.log(count)) * idf * tech_boost
        norm = math.sqrt(len(toks) + 3.0)
        boundary_boost = 1.12 if (idx == 0 or idx == total_docs - 1) else 1.0
        scores.append((salience / norm) * boundary_boost)
    return scores


def _select_chronological_highlights(
    labeled_segments: Sequence[str], budget_chars: int
) -> list[str]:
    """Select highest-salience segments under a character budget in original order."""
    if not labeled_segments or budget_chars <= 0:
        return []
    scores = _score_segments(labeled_segments)
    ranked_indices = sorted(
        range(len(labeled_segments)),
        key=lambda i: (-scores[i], i),
    )
    chosen: list[int] = []
    used = 0
    for idx in ranked_indices:
        snippet = labeled_segments[idx]
        if len(snippet) > max(120, budget_chars // 2):
            snippet = snippet[: max(117, budget_chars // 2 - 3)].rstrip() + "..."
        cost = len(snippet) + (3 if chosen else 0)
        if used + cost <= budget_chars or not chosen:
            chosen.append(idx)
            used += cost
        if used >= budget_chars:
            break

    chosen.sort()
    rendered: list[str] = []
    per_cap = max(120, budget_chars // max(1, len(chosen)))
    for idx in chosen:
        seg = labeled_segments[idx]
        if len(seg) > per_cap:
            seg = seg[: per_cap - 3].rstrip() + "..."
        rendered.append(seg)
    return rendered


class DeterministicExtractiveSummarizer:
    """Zero-dependency deterministic extractive summarizer for offline DAG compaction."""

    def summarize_occurrences(
        self,
        occurrences: Sequence[OccurrenceRecord],
        *,
        max_chars: int = 560,
    ) -> str:
        if not occurrences:
            return "[L1 Summary | 0 occurrences]"

        first_uid = occurrences[0].occurrence_uid
        last_uid = occurrences[-1].occurrence_uid
        conflict_count = sum(
            1 for occ in occurrences if occ.conflict_mark is not None
        )
        joined_count = sum(
            1 for occ in occurrences if occ.origin_kind == "JOINED_TURN"
        )
        meta_tags: list[str] = []
        if conflict_count:
            meta_tags.append(f"conflicts={conflict_count}")
        if joined_count:
            meta_tags.append(f"joined={joined_count}")
        tag_suffix = f" ({', '.join(meta_tags)})" if meta_tags else ""
        header = (
            f"[L1 Summary | {len(occurrences)} occurrences "
            f"{first_uid}..{last_uid}{tag_suffix}] "
        )

        segments: list[str] = []
        for occ in occurrences:
            compact_body = " ".join(occ.content.strip().split())
            mark = f"[{occ.conflict_mark}]" if occ.conflict_mark else ""
            segments.append(f"{occ.role}{mark}: {compact_body}")

        budget = max(80, max_chars - len(header))
        selected = _select_chronological_highlights(segments, budget)
        summary = header + " | ".join(selected)
        if len(summary) > max_chars:
            summary = summary[: max_chars - 3].rstrip() + "..."
        return summary

    def summarize_child_summaries(
        self,
        children: Sequence[tuple[str, str, int]],
        *,
        level: int,
        max_chars: int = 600,
    ) -> str:
        if not children:
            return f"[L{level} Summary | 0 children]"

        total_leaves = sum(leaf_count for _, _, leaf_count in children)
        first_id = children[0][0]
        last_id = children[-1][0]
        header = (
            f"[L{level} Summary | {len(children)} nodes ({first_id}..{last_id}), "
            f"{total_leaves} total occurrences] "
        )
        cleaned_children: list[str] = []
        for child_id, text, _ in children:
            body = re.sub(r"^\[L\d+\s+Summary[^\]]*\]\s*", "", text).strip()
            cleaned_children.append(f"{child_id}: {body}")

        budget = max(100, max_chars - len(header))
        selected = _select_chronological_highlights(cleaned_children, budget)
        summary = header + " || ".join(selected)
        if len(summary) > max_chars:
            summary = summary[: max_chars - 3].rstrip() + "..."
        return summary


class AutoCompactionSummarizer:
    """Environment-aware summarizer supporting OpenAI, Anthropic, or deterministic fallback."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 12.0,
        allow_remote: bool = True,
        fallback: Optional[DeterministicExtractiveSummarizer] = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.allow_remote = allow_remote
        self.fallback = fallback or DeterministicExtractiveSummarizer()

    def _call_openai(self, prompt: str, api_key: str) -> Optional[str]:
        base_url = os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        ).rstrip("/")
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 220,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Produce a concise, lossless-index technical summary preserving "
                        "identifiers, numbers, decisions, and conflict tags."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            return None
        message = choices[0].get("message") or {}
        content = message.get("content")
        return content.strip() if isinstance(content, str) and content.strip() else None

    def _call_anthropic(
        self, prompt: str, api_key: str, model: str
    ) -> Optional[str]:
        base_url = os.environ.get(
            "ANTHROPIC_BASE_URL", "https://api.anthropic.com"
        ).rstrip("/")
        payload = {
            "model": model,
            "max_tokens": 220,
            "temperature": 0.0,
            "system": (
                "Produce a concise, lossless-index technical summary preserving "
                "identifiers, numbers, decisions, and conflict tags."
            ),
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            f"{base_url}/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        blocks = body.get("content") or []
        texts = [
            b.get("text", "").strip()
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        joined = " ".join(t for t in texts if t)
        return joined if joined else None

    def _try_remote(self, prompt: str) -> Optional[str]:
        if not self.allow_remote:
            return None
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if openai_key:
            try:
                result = self._call_openai(prompt, openai_key)
                if result:
                    return result
            except (urllib.error.URLError, TimeoutError, ValueError, OSError):
                pass

        anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        anthropic_model = os.environ.get("ANTHROPIC_MODEL", "").strip()
        if anthropic_key and anthropic_model:
            try:
                result = self._call_anthropic(prompt, anthropic_key, anthropic_model)
                if result:
                    return result
            except (urllib.error.URLError, TimeoutError, ValueError, OSError):
                pass
        return None

    def summarize_occurrences(
        self,
        occurrences: Sequence[OccurrenceRecord],
        *,
        max_chars: int = 560,
    ) -> str:
        if not occurrences:
            return self.fallback.summarize_occurrences(occurrences, max_chars=max_chars)
        prompt_lines = [
            f"[{occ.occurrence_uid}] {occ.role}"
            + (f" ({occ.conflict_mark})" if occ.conflict_mark else "")
            + f": {occ.content}"
            for occ in occurrences
        ]
        remote = self._try_remote("\n".join(prompt_lines))
        if remote:
            header = (
                f"[L1 Summary | {len(occurrences)} occurrences "
                f"{occurrences[0].occurrence_uid}..{occurrences[-1].occurrence_uid}] "
            )
            combined = header + " ".join(remote.split())
            return (
                combined[: max_chars - 3].rstrip() + "..."
                if len(combined) > max_chars
                else combined
            )
        return self.fallback.summarize_occurrences(occurrences, max_chars=max_chars)

    def summarize_child_summaries(
        self,
        children: Sequence[tuple[str, str, int]],
        *,
        level: int,
        max_chars: int = 600,
    ) -> str:
        if not children:
            return self.fallback.summarize_child_summaries(
                children, level=level, max_chars=max_chars
            )
        prompt_lines = [
            f"[{cid} | leaves={cnt}] {txt}" for cid, txt, cnt in children
        ]
        remote = self._try_remote("\n".join(prompt_lines))
        if remote:
            total_leaves = sum(cnt for _, _, cnt in children)
            header = (
                f"[L{level} Summary | {len(children)} nodes, "
                f"{total_leaves} total occurrences] "
            )
            combined = header + " ".join(remote.split())
            return (
                combined[: max_chars - 3].rstrip() + "..."
                if len(combined) > max_chars
                else combined
            )
        return self.fallback.summarize_child_summaries(
            children, level=level, max_chars=max_chars
        )
