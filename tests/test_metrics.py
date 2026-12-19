"""Ranking metrics against values worked out by hand (build-spec §7, M2: 3 toy rankings each
for RR, AP@10 and recall@budget; hidden relevant sections at a 25% and a 0% share)."""

import pytest

from securebot.eval.ranking_metrics import (
    average_precision_at_k,
    hidden_relevant_sections,
    mean,
    rank_sections,
    recall_at_budget,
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


# ---- recall@budget (design.md §9.2) ----------------------------------------------------

# Toy 1: pool = 3 relevant sections, the context holds 2 of them -> 2/3.
def test_recall_at_budget_two_of_three():
    ctx = ["S#argon2id", "S#length", "S#salting"]
    assert recall_at_budget(ctx, {"S#argon2id", "S#salting", "S#pepper"}) == pytest.approx(2 / 3)


# Toy 2: every relevant section is in the context, plus noise -> 1.0 (noise is not punished).
def test_recall_at_budget_all_found():
    assert recall_at_budget(["A", "x", "B", "y"], {"A", "B"}) == pytest.approx(1.0)


# Toy 3: none found -> 0; empty pool -> 0 (as for AP@10); duplicates count once.
def test_recall_at_budget_edges():
    assert recall_at_budget(["x", "y"], {"A"}) == 0.0
    assert recall_at_budget(["A"], set()) == 0.0
    assert recall_at_budget(["A", "A", "A"], {"A", "B"}) == pytest.approx(0.5)


def test_recall_at_budget_reads_the_filled_context_end_to_end():
    # a relevant section ranked too low to fit counts as missed, even though MRR is 1.0
    parts = [chunk("c1", "S#a"), chunk("c2", "S#x"), chunk("c3", "S#b")]
    ctx = [Candidate(c, {}) for c in parts[:2]]          # c3 did not fit the budget
    rel = {"S#a", "S#b"}
    assert reciprocal_rank(rank_sections(parts), rel) == 1.0
    assert recall_at_budget(rank_sections(ctx), rel) == pytest.approx(0.5)


# ---- hidden relevant sections ----------------------------------------------------------

SPANS = {"S": [("S#length", 0, 700), ("S#argon2id", 700, 1000), ("S#other", 1000, 2000)]}


def span_chunk(cid, start, end, *sections, sheet="S"):
    return Chunk(chunk_id=cid, strategy="fixed", sheet_id=sheet, section_ids=list(sections),
                 start_char=start, end_char=end, token_count=1, has_code=False, prefix="",
                 text="x", parent_chunk_id=None)


def test_hidden_finds_a_relevant_section_at_a_25_percent_share():
    # chunk 400..800: 300 chars of length (75%) + 100 chars of argon2id (25%) -> counts only length
    c = span_chunk("c1", 400, 800, "S#length")
    assert hidden_relevant_sections([c], {"S#argon2id"}, SPANS) == {"S#argon2id"}


def test_hidden_ignores_a_section_at_zero_share():
    c = span_chunk("c1", 0, 700, "S#length")             # ends exactly where argon2id starts
    assert hidden_relevant_sections([c], {"S#argon2id"}, SPANS) == set()


def test_hidden_ignores_sections_that_are_counted_or_not_relevant():
    c1 = span_chunk("c1", 400, 800, "S#length")
    c2 = span_chunk("c2", 700, 1000, "S#argon2id")       # another chunk counts argon2id
    assert hidden_relevant_sections([c1, c2], {"S#argon2id"}, SPANS) == set()
    assert hidden_relevant_sections([c1], {"S#other"}, SPANS) == set()  # not overlapped
    assert hidden_relevant_sections([c1], set(), SPANS) == set()


def test_hidden_only_looks_at_the_chunk_s_own_sheet():
    c = span_chunk("c1", 400, 800, "T#a", sheet="T")      # same offsets, different sheet
    assert hidden_relevant_sections([c], {"S#argon2id"}, SPANS) == set()


def test_counting_hidden_sections_shows_how_much_recall_would_rise():
    c = span_chunk("c1", 400, 800, "S#length")
    rel = {"S#argon2id", "S#other"}
    hidden = hidden_relevant_sections([c], rel, SPANS)
    assert recall_at_budget(c.section_ids, rel) == 0.0
    assert recall_at_budget(set(c.section_ids) | hidden, rel) == pytest.approx(0.5)
