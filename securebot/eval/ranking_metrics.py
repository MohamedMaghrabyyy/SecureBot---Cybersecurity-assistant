"""Retrieval metrics (design.md §9.2, redefined 2026-12-20).

Two sources of truth, and no pooled list of relevant sections (a pool built from every run's
judged chunks grew with the judge's mistakes and with the number of runs):

- the question's **seed sections** (the sections its reference answer was written from;
  fixed in the dataset, no judge): context recall and MRR;
- the **relevance judge**'s yes/no label of each chunk: context precision and precision@5.

A chunk **covers** a seed when their overlap holds >= 30% of the chunk or >= 30% of the
seed (the `chunk.min_section_share` idea), so a one-line edge piece does not count. A seed
that is only a heading (its text sits in its subsections) stands for itself plus its
subsections (`db.load_seed_regions`).

- context_recall: share of the seed sections covered by a context chunk.
- recall@k: share of the seed sections covered by one of the top k ranked chunks (k = 5, 10).
- reciprocal_rank: 1 / rank of the first of the top 10 ranked chunks covering a seed, else 0.
- average_precision_at_k: each seed counts once, at the rank of the first chunk covering it;
  mean over the seeds of (seeds found so far / that rank), missed seeds scoring 0.
- context_precision: share of context chunks the judge labels relevant.
- precision@k: share of the top k ranked chunks the judge labels relevant (k = 5, 10; fewer
  than k ranked chunks still divide by k).
"""

from collections.abc import Iterable, Mapping, Sequence

from securebot.types import Candidate, Chunk

DEFAULT_K = 10
MIN_SHARE = 0.30
SeedRegions = Mapping[str, tuple[str, int, int]]  # section_id -> (sheet_id, start, end)


def rank_sections(items: Iterable[Chunk | Candidate]) -> list[str]:
    """Section IDs in the order the chunks were ranked, duplicates dropped (first wins).
    Saved with each run for reading results by hand; no metric uses it."""
    seen: dict[str, None] = {}
    for item in items:
        chunk = item.chunk if isinstance(item, Candidate) else item
        for sid in chunk.section_ids:
            seen.setdefault(sid, None)
    return list(seen)


def covers(chunk: Chunk, region: tuple[str, int, int], min_share: float = MIN_SHARE) -> bool:
    """The overlap holds >= min_share of the chunk or >= min_share of the seed region."""
    sheet, start, end = region
    if chunk.sheet_id != sheet:
        return False
    overlap = min(chunk.end_char, end) - max(chunk.start_char, start)
    if overlap <= 0:
        return False
    return (overlap >= min_share * (chunk.end_char - chunk.start_char)
            or overlap >= min_share * (end - start))


def _regions(seeds: Sequence[str], regions: SeedRegions) -> list[tuple[str, int, int]]:
    missing = [s for s in seeds if s not in regions]
    if missing:
        raise KeyError(f"seed sections not in the sections table: {missing}")
    return [regions[s] for s in seeds]


def context_recall(context_chunks: Iterable[Chunk], seeds: Sequence[str],
                   regions: SeedRegions) -> float:
    """|seeds covered by a context chunk| / |seeds|; no seeds = 0."""
    if not seeds:
        return 0.0
    chunks = list(context_chunks)
    return sum(any(covers(c, r) for c in chunks) for r in _regions(seeds, regions)) / len(seeds)


def reciprocal_rank(ranked_chunks: Sequence[Chunk], seeds: Sequence[str], regions: SeedRegions,
                    k: int = DEFAULT_K) -> float:
    rs = _regions(seeds, regions)
    for i, c in enumerate(ranked_chunks[:k], 1):
        if any(covers(c, r) for r in rs):
            return 1.0 / i
    return 0.0


def recall_at_k(ranked_chunks: Sequence[Chunk], seeds: Sequence[str], regions: SeedRegions,
                k: int) -> float:
    return context_recall(ranked_chunks[:k], seeds, regions)


def average_precision_at_k(ranked_chunks: Sequence[Chunk], seeds: Sequence[str],
                           regions: SeedRegions, k: int = DEFAULT_K) -> float:
    if not seeds:
        return 0.0
    left = list(_regions(seeds, regions))
    found, total = 0, 0.0
    for i, c in enumerate(ranked_chunks[:k], 1):
        hit = [r for r in left if covers(c, r)]
        for r in hit:  # one chunk can cover two seeds: both are found at rank i
            left.remove(r)
            found += 1
            total += found / i
    return total / len(seeds)


def context_precision(labels: Sequence[bool]) -> float:
    """Share of context chunks labelled relevant; an empty context scores 0."""
    return sum(map(bool, labels)) / len(labels) if labels else 0.0


def precision_at_k(labels: Sequence[bool], k: int = 5) -> float:
    """Relevant among the first k ranked chunks / k."""
    return sum(map(bool, labels[:k])) / k


def mean(values: Sequence[float]) -> float:
    """The plain mean over the answerable questions (0.0 for none)."""
    return sum(values) / len(values) if values else 0.0
