"""Ranking metrics over section-level ranked lists (design.md §9.2).

Search returns chunks, but chunkers cut text differently, so every run is scored on the
sections its chunks point to: that keeps the four chunking strategies comparable.

- rank_sections: chunks (best first) -> section IDs, each kept at its first appearance.
- reciprocal_rank: 1 / position of the first relevant section in the top k, else 0.
- average_precision_at_k: mean of precision@i at each relevant position i <= k,
  divided by min(|relevant|, k) so a perfect ranking scores 1.0.
- recall_at_budget: share of the relevant sections that are inside the filled context
  (retrieve/context.py); the metric that decides retrieval choices (design.md §9.3).
- hidden_relevant_sections: relevant sections whose text is in the context but below the
  30% share, so a chunk does not count for them. Reported only, to measure that weakness.

`relevant` is the pooled set of relevant sections for the question (relevance judge).
"""

from collections.abc import Iterable, Sequence

from securebot.types import Candidate, Chunk

DEFAULT_K = 10


def rank_sections(items: Iterable[Chunk | Candidate]) -> list[str]:
    """Section IDs in the order the chunks were ranked, duplicates dropped (first wins).
    A chunk's own sections keep their stored (document) order."""
    seen: dict[str, None] = {}
    for item in items:
        chunk = item.chunk if isinstance(item, Candidate) else item
        for sid in chunk.section_ids:
            seen.setdefault(sid, None)
    return list(seen)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], k: int = DEFAULT_K) -> float:
    for i, sid in enumerate(ranked[:k], 1):
        if sid in relevant:
            return 1.0 / i
    return 0.0


def average_precision_at_k(ranked: Sequence[str], relevant: set[str], k: int = DEFAULT_K) -> float:
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, sid in enumerate(ranked[:k], 1):
        if sid in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)


def recall_at_budget(context_sections: Iterable[str], relevant: set[str]) -> float:
    """|relevant sections in the context| / |relevant|; an empty pool scores 0, as for AP."""
    if not relevant:
        return 0.0
    return len(set(context_sections) & relevant) / len(relevant)


SectionSpans = dict[str, list[tuple[str, int, int]]]  # sheet_id -> [(section_id, start, end)]


def hidden_relevant_sections(context_chunks: Iterable[Chunk], relevant: set[str],
                             section_spans: SectionSpans) -> set[str]:
    """Relevant sections that no context chunk counts for (not in any `section_ids`), but
    whose text overlaps a context chunk by at least one character."""
    chunks = list(context_chunks)
    counted = {sid for c in chunks for sid in c.section_ids}
    hidden: set[str] = set()
    for c in chunks:
        for sid, start, end in section_spans.get(c.sheet_id, []):
            if (sid in relevant and sid not in counted
                    and min(c.end_char, end) - max(c.start_char, start) > 0):
                hidden.add(sid)
    return hidden


def mean(values: Sequence[float]) -> float:
    """MRR / MAP@k: the plain mean over the answerable questions (0.0 for none)."""
    return sum(values) / len(values) if values else 0.0
