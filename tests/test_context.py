"""Context assembly: budget fill with whole-chunk overflow, and hierarchical expansion.
No LLM; token counts come from the real tiktoken encoding."""

import pytest

from securebot.retrieve import context
from securebot.retrieve.context import (assemble_context, chunk_tokens, count_tokens,
                                        expand_to_parents, fill_budget)
from securebot.types import Candidate, Chunk


def chunk(cid, n_tokens, strategy="structure", parent=None):
    # " a" is one o200k token, so the text has exactly n_tokens tokens
    return Chunk(chunk_id=cid, strategy=strategy, sheet_id="S", section_ids=["S#x"],
                 start_char=0, end_char=1, token_count=n_tokens, has_code=False, prefix="",
                 text=" a" * n_tokens, parent_chunk_id=parent)


def cand(c, rrf=0.0):
    return Candidate(chunk=c, scores={"rrf": rrf})


def ids(cands):
    return [c.chunk.chunk_id for c in cands]


def test_token_helper_counts_with_tiktoken():
    assert chunk_tokens(chunk("x", 7)) == 7
    assert context.GENERATION_ENCODING == "o200k_base"


def test_crossing_chunk_goes_in_whole_then_stop():
    # 3,000 used, next is 1,200: it goes in (4,200), and nothing after it
    cands = [cand(chunk("a", 1500)), cand(chunk("b", 1500)), cand(chunk("c", 1200)),
             cand(chunk("d", 10))]
    ctx = fill_budget(cands, 4000)
    assert ids(ctx) == ["a", "b", "c"]
    assert count_tokens(ctx) == 4200


def test_never_skips_to_a_smaller_lower_ranked_chunk():
    cands = [cand(chunk("a", 3900)), cand(chunk("big", 2000)), cand(chunk("small", 50))]
    assert ids(fill_budget(cands, 4000)) == ["a", "big"]


def test_exactly_full_stops_before_the_next():
    cands = [cand(chunk("a", 2000)), cand(chunk("b", 2000)), cand(chunk("c", 5))]
    assert ids(fill_budget(cands, 4000)) == ["a", "b"]


def test_a_chunk_bigger_than_the_whole_budget_still_goes_in_first():
    cands = [cand(chunk("huge", 5000)), cand(chunk("b", 5))]
    assert ids(fill_budget(cands, 4000)) == ["huge"]


def test_short_list_is_taken_whole_and_empty_stays_empty():
    assert ids(fill_budget([cand(chunk("a", 10))], 4000)) == ["a"]
    assert fill_budget([], 4000) == []


def test_children_become_unique_parents_in_order_of_best_child():
    parents = {"P1": chunk("P1", 100, "hier_parent"), "P2": chunk("P2", 100, "hier_parent")}
    cands = [cand(chunk("c1", 10, "hier_child", "P2"), rrf=0.9),
             cand(chunk("c2", 10, "hier_child", "P1"), rrf=0.8),
             cand(chunk("c3", 10, "hier_child", "P2"), rrf=0.7)]
    out = expand_to_parents(cands, parents)
    assert ids(out) == ["P2", "P1"]
    assert out[0].scores == {"rrf": 0.9}  # the parent carries its best child's scores
    assert out[0].scores is not cands[0].scores


def test_non_hierarchical_results_pass_through():
    cands = [cand(chunk("a", 10)), cand(chunk("b", 10, "fixed"))]
    assert ids(expand_to_parents(cands, {})) == ["a", "b"]


def test_missing_parent_is_an_error_not_a_silent_drop():
    with pytest.raises(KeyError, match="P9"):
        expand_to_parents([cand(chunk("c", 10, "hier_child", "P9"))], {})


def test_assemble_expands_first_then_fills_with_parent_sizes():
    # children are small, but the budget counts the parents the model actually reads
    parents = {f"P{i}": chunk(f"P{i}", 1500, "hier_parent") for i in range(4)}
    cands = [cand(chunk(f"c{i}", 20, "hier_child", f"P{i}")) for i in range(4)]
    ctx = assemble_context(cands, {"context_token_budget": 4000}, parents)
    assert ids(ctx) == ["P0", "P1", "P2"]  # 1,500 + 1,500 + 1,500 (crosses at P2)
    assert count_tokens(ctx) == 4500
