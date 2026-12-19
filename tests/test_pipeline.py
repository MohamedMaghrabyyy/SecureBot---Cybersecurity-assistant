"""Retrieval pipeline as built in M2 (BM25 only)."""

import pytest

from securebot.retrieve.pipeline import Retriever
from securebot.types import Chunk


def chunk(cid, sheet, text):
    return Chunk(chunk_id=cid, strategy="structure", sheet_id=sheet, section_ids=[f"{sheet}#a"],
                 start_char=0, end_char=1, token_count=1, has_code=False, prefix="", text=text,
                 parent_chunk_id=None)


CHUNKS = [chunk("g", "Cross-Site_Request_Forgery_Prevention_Cheat_Sheet", "csrf token defense"),
          chunk("dj", "Django_Security_Cheat_Sheet", "django csrf token middleware"),
          chunk("lv", "Laravel_Cheat_Sheet", "laravel csrf token blade")]


def cfg(**over):
    c = {"retriever": "bm25", "rerank": {"enabled": False}, "query_transform": "none",
         "candidates_per_list": 50, "auto_framework_filter": True,
         "bm25": {"k1": 1.2, "b": 0.75, "tokenizer": "plain"}}
    c.update(over)
    return c


def test_ranks_and_scores_are_recorded():
    cands = Retriever(cfg(), CHUNKS).retrieve("csrf token")
    assert [c.scores["bm25_rank"] for c in cands] == list(range(1, len(cands) + 1))
    assert all(c.scores["bm25"] > 0 for c in cands)


def test_candidates_per_list_limits_the_list():
    assert len(Retriever(cfg(candidates_per_list=2), CHUNKS).retrieve("csrf token")) == 2


def test_auto_filter_applies_inside_retrieve():
    ids = {c.chunk.chunk_id for c in Retriever(cfg(), CHUNKS).retrieve("csrf token in Django")}
    assert ids == {"g", "dj"}
    ids = {c.chunk.chunk_id for c in
           Retriever(cfg(auto_framework_filter=False), CHUNKS).retrieve("csrf token in Django")}
    assert "lv" in ids


@pytest.mark.parametrize("over,msg", [
    ({"retriever": "hybrid"}, "M3"),
    ({"rerank": {"enabled": True}}, "M4"),
    ({"query_transform": "hyde"}, "M5"),
])
def test_unbuilt_stages_raise_instead_of_running_something_else(over, msg):
    with pytest.raises(NotImplementedError, match=msg):
        Retriever(cfg(**over), CHUNKS)
