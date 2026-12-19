"""Ranking metrics over section-level ranked lists (design.md §9.2).

Search returns chunks, but chunkers cut text differently, so every run is scored on the
sections its chunks point to: that keeps the four chunking strategies comparable.

- rank_sections: chunks (best first) -> section IDs, each kept at its first appearance.
- reciprocal_rank: 1 / position of the first relevant section in the top k, else 0.
- average_precision_at_k: mean of precision@i at each relevant position i <= k,
  divided by min(|relevant|, k) so a perfect ranking scores 1.0.
- recall_at_budget: share of the relevant sections credited inside the filled context
  (retrieve/context.py); the metric that decides retrieval choices (design.md §9.3).
- seed_recall: share of the question's seed sections (the ones its reference answer was
  written from) that overlap the filled context by at least one character. No judge:
  reported only, as an independent check on the judge-based numbers.

Which sections a context chunk gives evidence for (its relevant section slices) is decided
in eval/slices.py; RR and AP@10 rank sections by the 30% share rule (rank_sections).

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


def seed_recall(context_chunks: Iterable[Chunk], seeds: Sequence[str],
                section_spans: "SectionSpans") -> float:
    """|seed sections overlapping a context chunk by >= 1 char| / |seeds|; no seeds = 0."""
    if not seeds:
        return 0.0
    where = {sid: (sheet, start, end) for sheet, spans in section_spans.items()
             for sid, start, end in spans}
    chunks = list(context_chunks)
    found = 0
    for sid in seeds:
        if sid not in where:
            raise KeyError(f"seed section {sid} is not in the sections table")
        sheet, start, end = where[sid]
        found += any(c.sheet_id == sheet and min(c.end_char, end) > max(c.start_char, start)
                     for c in chunks)
    return found / len(seeds)


def recall_at_budget(context_sections: Iterable[str], relevant: set[str]) -> float:
    """|relevant sections in the context| / |relevant|; an empty pool scores 0, as for AP."""
    if not relevant:
        return 0.0
    return len(set(context_sections) & relevant) / len(relevant)


SectionSpans = dict[str, list[tuple[str, int, int]]]  # sheet_id -> [(section_id, start, end)]


def mean(values: Sequence[float]) -> float:
    """MRR / MAP@k: the plain mean over the answerable questions (0.0 for none)."""
    return sum(values) / len(values) if values else 0.0
