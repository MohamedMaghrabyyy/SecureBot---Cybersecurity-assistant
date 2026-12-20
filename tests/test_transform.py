"""Query transforms (M5) with a fake LLM client: never a real call."""

from types import SimpleNamespace

import pytest

from securebot.transform import (TransformReplyError, Transformer, parse_expand,
                                 parse_rewrite)

CFG = {"query_transform": "rewrite", "models": {"generator": "gpt-test"},
       "prompts": {"rewrite": "rewrite_v1", "expand": "expand_v1", "hyde": "hyde_v1"}}


class FakeClient:
    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.responses = self

    def create(self, *, model, input):
        self.calls.append(input)
        return SimpleNamespace(output_text=self.reply)


def make(mode, reply, tmp_path):
    client = FakeClient(reply)
    return Transformer({**CFG, "query_transform": mode}, client, cache_dir=tmp_path), client


def test_none_returns_the_question_without_a_call(tmp_path):
    t, client = make("none", "x", tmp_path)
    r = t.transform("How do I stop XSS?")
    assert r.query_strings == ["How do I stop XSS?"] and r.hyde_passage is None
    assert client.calls == []


def test_rewrite_replaces_the_question_and_fills_the_prompt(tmp_path):
    t, client = make("rewrite", ' "clickjacking defense frame-ancestors" \n', tmp_path)
    r = t.transform("stop my page being framed")
    assert r.query_strings == ["clickjacking defense frame-ancestors"]
    assert "Question: stop my page being framed" in client.calls[0]


def test_expand_keeps_the_original_first(tmp_path):
    t, _ = make("expand", '```json\n["a b", "c d", "e f"]\n```', tmp_path)
    assert t.transform("q").query_strings == ["q", "a b", "c d", "e f"]


def test_hyde_keeps_the_question_for_bm25(tmp_path):
    t, _ = make("hyde", "Use output encoding ...", tmp_path)
    r = t.transform("q")
    assert r.query_strings == ["q"] and r.hyde_passage == "Use output encoding ..."


def test_second_identical_call_reads_the_cache(tmp_path):
    t, client = make("rewrite", "csrf token", tmp_path)
    t.transform("q"); t.transform("q")
    assert len(client.calls) == 1
    other, other_client = make("expand", '["x"]', tmp_path)  # another mode: its own entry
    other.transform("q")
    assert len(other_client.calls) == 1


def test_a_bad_reply_raises_and_is_not_cached(tmp_path):
    t, client = make("expand", "not json", tmp_path)
    with pytest.raises(TransformReplyError):
        t.transform("q")
    assert list(tmp_path.iterdir()) == []


def test_parsers():
    assert parse_expand('["a", " ", 3, "b"]') == ["a", "b"]
    with pytest.raises(TransformReplyError):
        parse_expand('{"a": 1}')
    with pytest.raises(TransformReplyError):
        parse_rewrite('  ""  ')
