"""RRF against a hand-computed 3-list example (build-spec §7, M3)."""

import pytest

from securebot.retrieve.fusion import rrf

# k = 60. Three lists:
#   L1 = a, b, c       L2 = b, a, d       L3 = c, b
# a: 1/61 + 1/62            = 0.0163934 + 0.0161290           = 0.0325224
# b: 1/62 + 1/61 + 1/62     = 0.0161290 + 0.0163934 + 0.0161290 = 0.0486515
# c: 1/63 + 1/61            = 0.0158730 + 0.0163934           = 0.0322664
# d: 1/63                                                     = 0.0158730
# Order: b, a, c, d
LISTS = [["a", "b", "c"], ["b", "a", "d"], ["c", "b"]]


def test_hand_computed_three_lists():
    out = rrf(LISTS, 60)
    assert [item for item, _ in out] == ["b", "a", "c", "d"]
    expected = {"b": 1/62 + 1/61 + 1/62, "a": 1/61 + 1/62, "c": 1/63 + 1/61, "d": 1/63}
    for item, score in out:
        assert score == pytest.approx(expected[item])
    assert out[0][1] == pytest.approx(0.0486515, abs=1e-7)


def test_ties_break_by_best_rank_then_id():
    # x and y both appear once at rank 1 in different lists: same score, same best rank -> ID
    assert [i for i, _ in rrf([["y"], ["x"]], 60)] == ["x", "y"]
    # p: rank 1 + rank 3; q: rank 2 + rank 2 -> 1/61+1/63 vs 2/62: p is higher anyway
    out = dict(rrf([["p", "q", "z"], ["z", "q", "p"]], 60))
    assert out["p"] == pytest.approx(1/61 + 1/63) and out["q"] == pytest.approx(2/62)


def test_an_item_repeated_within_one_list_counts_once():
    assert dict(rrf([["a", "a", "b"]], 60))["a"] == pytest.approx(1/61)


def test_empty_lists():
    assert rrf([], 60) == [] and rrf([[], []], 60) == []
