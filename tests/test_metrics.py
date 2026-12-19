"""Ranking metrics against values worked out by hand (build-spec §7, M2: 3 toy rankings)."""

import pytest

from securebot.eval.ranking_metrics import (
    average_precision_at_k,
    mean,
    rank_sections,
    reciprocal_rank,
)
from securebot.types import Candidate, Chunk


def chunk(cid, *sections):
    return Chunk(chunk_id=cid, strategy="structure", sheet_id="S", section_ids=list(sections),
                 start_char=0, end_char=1, token_count=1, has_code=False, prefix="",
                 text="x", parent_chunk_id=None)


# Toy ranking 1: relevant at positions 1 and 3 of 5.
#   RR = 1/1 = 1.0
#   AP = (1/1 + 2/3) / 2 = 0.8333...
def test_toy_ranking_1():
    ranked, rel = ["a", "b", "c", "d", "e"], {"a", "c"}
    assert reciprocal_rank(ranked, rel) == pytest.approx(1.0)
    assert average_precision_at_k(ranked, rel) == pytest.approx((1 + 2 / 3) / 2)


# Toy ranking 2: relevant at positions 2 and 4; a third relevant section is never found.
#   RR = 1/2
#   AP = (1/2 + 2/4) / 3 = 0.3333...   (the missed section still counts in the denominator)
def test_toy_ranking_2():
    ranked, rel = ["a", "b", "c", "d"], {"b", "d", "z"}
    assert reciprocal_rank(ranked, rel) == pytest.approx(0.5)
    assert average_precision_at_k(ranked, rel) == pytest.approx((1 / 2 + 2 / 4) / 3)


# Toy ranking 3: the only relevant section sits at position 11, past the cutoff k = 10.
#   RR@10 = 0, AP@10 = 0; with k = 11: RR = 1/11, AP = (1/11) / 1
def test_toy_ranking_3_cutoff():
    ranked = [f"s{i}" for i in range(1, 12)]
    rel = {"s11"}
    assert reciprocal_rank(ranked, rel) == 0.0
    assert average_precision_at_k(ranked, rel) == 0.0
    assert reciprocal_rank(ranked, rel, k=11) == pytest.approx(1 / 11)
    assert average_precision_at_k(ranked, rel, k=11) == pytest.approx(1 / 11)


def test_perfect_ranking_scores_one_even_with_more_relevant_than_k():
    ranked = [f"s{i}" for i in range(10)]
    rel = {f"s{i}" for i in range(15)}           # 15 relevant, only 10 slots
    assert average_precision_at_k(ranked, rel) == pytest.approx(1.0)


def test_no_relevant_sections_scores_zero():
    assert reciprocal_rank(["a"], set()) == 0.0
    assert average_precision_at_k(["a"], set()) == 0.0


def test_rank_sections_dedupes_by_first_occurrence():
    chunks = [chunk("c1", "A#x"), chunk("c2", "A#x", "A#y"), chunk("c3", "B#z"), chunk("c4", "A#y")]
    assert rank_sections(chunks) == ["A#x", "A#y", "B#z"]
    assert rank_sections([Candidate(c, {}) for c in chunks]) == ["A#x", "A#y", "B#z"]


def test_duplicate_sections_cannot_inflate_scores():
    # Three chunks of one relevant section count once, at rank 1.
    ranked = rank_sections([chunk("c1", "A"), chunk("c2", "A"), chunk("c3", "A"), chunk("c4", "B")])
    assert ranked == ["A", "B"]
    assert average_precision_at_k(ranked, {"A", "B"}) == pytest.approx(1.0)


def test_mean():
    assert mean([1.0, 0.5, 0.0]) == pytest.approx(0.5)
    assert mean([]) == 0.0
