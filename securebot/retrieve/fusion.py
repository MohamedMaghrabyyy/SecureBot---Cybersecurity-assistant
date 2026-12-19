"""Reciprocal rank fusion (design.md §6 step 4).

Each list gives an item 1 / (k + rank), rank counted from 1; an item's fused score is the sum
over the lists it appears in. Only ranks matter, so BM25 scores and cosine similarities,
which live on different scales, need no normalising. k = 60 (`rrf_k`) damps the head of
each list, so an item ranked well by both retrievers beats one ranked first by only one.
"""


def rrf(ranked_lists: list[list[str]], k: int) -> list[tuple[str, float]]:
    """(item, fused score), best first. Ties go to the item with the better best rank, then
    to the smaller ID, so the order is deterministic."""
    score: dict[str, float] = {}
    best: dict[str, int] = {}
    for items in ranked_lists:
        seen = set()
        for rank, item in enumerate(items, 1):
            if item in seen:  # a list counts an item once, at its best rank
                continue
            seen.add(item)
            score[item] = score.get(item, 0.0) + 1.0 / (k + rank)
            best[item] = min(best.get(item, rank), rank)
    return sorted(score.items(), key=lambda x: (-x[1], best[x[0]], x[0]))
