"""Retrieval metrics against values worked out by hand: context recall and MRR from seed
sections (the 30% coverage rule), context precision and precision@5 from yes/no labels."""

import pytest

from securebot.eval.ranking_metrics import (
    average_precision_at_k,
    context_precision,
    context_recall,
    covers,
    mean,
    precision_at_k,
    rank_sections,
    recall_at_k,
    reciprocal_rank,
)
from securebot.types import Candidate, Chunk

# sheet S: length [0,700), argon2id [700,1000), other [1000,2000)
REGIONS = {"S#length": ("S", 0, 700), "S#argon2id": ("S", 700, 1000),
           "S#other": ("S", 1000, 2000)}


def span_chunk(start, end, sheet="S", cid="c"):
    return Chunk(chunk_id=cid, strategy="fixed", sheet_id=sheet, section_ids=["S#length"],
                 start_char=start, end_char=end, token_count=1, has_code=False, prefix="",
                 text="x", parent_chunk_id=None)


def test_covers_needs_30_percent_of_the_chunk_or_of_the_seed():
    seed = REGIONS["S#argon2id"]                          # 300 chars
    assert covers(span_chunk(400, 800), seed) is True    # 100 chars: 25% of chunk, 33% of seed
    assert covers(span_chunk(0, 760), seed) is False     # 60 chars: 8% of chunk, 20% of seed
    assert covers(span_chunk(600, 760), seed) is True    # 60 of 160 chars = 37% of the chunk
    assert covers(span_chunk(0, 700), seed) is False     # touching edges do not overlap
    assert covers(span_chunk(700, 900, sheet="T"), seed) is False


def test_context_recall_counts_covered_seeds():
    ctx = [span_chunk(700, 1000)]
    assert context_recall(ctx, ["S#argon2id", "S#other"], REGIONS) == pytest.approx(0.5)
    assert context_recall(ctx, [], REGIONS) == 0.0
    with pytest.raises(KeyError):
        context_recall(ctx, ["S#missing"], REGIONS)


def test_reciprocal_rank_is_the_first_chunk_covering_a_seed():
    ranked = [span_chunk(0, 600, cid="a"), span_chunk(1100, 1500, cid="b"),
              span_chunk(700, 1000, cid="c")]
    assert reciprocal_rank(ranked, ["S#argon2id"], REGIONS) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, ["S#argon2id", "S#other"], REGIONS) == pytest.approx(1 / 2)
    assert reciprocal_rank(ranked, ["S#argon2id"], REGIONS, k=2) == 0.0


def test_recall_at_k_and_map_count_each_seed_once():
    ranked = [span_chunk(0, 600, cid="a"), span_chunk(1100, 1500, cid="b"),
              span_chunk(1200, 1600, cid="b2"), span_chunk(700, 1000, cid="c")]
    seeds = ["S#argon2id", "S#other"]
    assert recall_at_k(ranked, seeds, REGIONS, 1) == 0.0
    assert recall_at_k(ranked, seeds, REGIONS, 2) == pytest.approx(0.5)
    assert recall_at_k(ranked, seeds, REGIONS, 10) == 1.0
    # other found at rank 2 (1/2), argon2id at rank 4 (2/4); b2 repeats other: no credit
    assert average_precision_at_k(ranked, seeds, REGIONS) == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert average_precision_at_k(ranked, seeds, REGIONS, k=3) == pytest.approx((1 / 2) / 2)
    assert average_precision_at_k(ranked, [], REGIONS) == 0.0


def test_context_precision_and_precision_at_5():
    assert context_precision([True, False, True, False]) == pytest.approx(0.5)
    assert context_precision([]) == 0.0
    assert precision_at_k([True, True, False, True, False, True], 5) == pytest.approx(3 / 5)
    assert precision_at_k([True, True], 5) == pytest.approx(2 / 5)   # still divides by 5


def test_rank_sections_dedupes_by_first_occurrence():
    def chunk(cid, *sections):
        return Chunk(chunk_id=cid, strategy="structure", sheet_id="S", section_ids=list(sections),
                     start_char=0, end_char=1, token_count=1, has_code=False, prefix="",
                     text="x", parent_chunk_id=None)
    chunks = [chunk("c1", "A#x"), chunk("c2", "A#x", "A#y"), chunk("c3", "B#z"), chunk("c4", "A#y")]
    assert rank_sections(chunks) == ["A#x", "A#y", "B#z"]
    assert rank_sections([Candidate(c, {}) for c in chunks]) == ["A#x", "A#y", "B#z"]


def test_mean():
    assert mean([1.0, 0.5, 0.0]) == pytest.approx(0.5)
    assert mean([]) == 0.0
