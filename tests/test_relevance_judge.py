"""Relevance judge. A fake OpenAI client (no API calls) and an in-memory label store for the
unit tests; one test uses the Docker Postgres table and deletes what it writes."""

from types import SimpleNamespace

import psycopg
import pytest

from securebot.config import load_config
from securebot.eval import relevance_judge as rj
from securebot.index import db

CFG = {"models": {"judge": "judge-model"}, "prompts": {"relevance_judge": "relevance_judge_v1"}}


class FakeClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.responses = self  # so client.responses.create(...) works

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(output_text=self.replies.pop(0))


class DictStore:
    def __init__(self):
        self.d = {}

    def get(self, *key):
        return self.d.get(key)

    def put(self, *args):
        self.d.setdefault(args[:4], args[4])


def make(*replies):
    client, store = FakeClient(*replies), DictStore()
    return rj.RelevanceJudge(client, store, CFG), client, store


def test_second_identical_call_uses_cache_and_makes_no_api_call():
    judge, client, _ = make("RELEVANT")
    assert judge.judge("d001", "Q?", "ref", "chunk text") is True
    assert judge.judge("d001", "Q?", "ref", "chunk text") is True
    assert len(client.calls) == 1


def test_cache_key_is_question_and_chunk_text():
    judge, client, _ = make("RELEVANT", "NOT_RELEVANT", "NOT_RELEVANT")
    judge.judge("d001", "Q?", "ref", "chunk A")
    assert judge.judge("d002", "Q2?", "ref", "chunk A") is False  # other question: judged again
    judge.judge("d001", "Q?", "ref", "chunk B")                    # other chunk: judged again
    assert len(client.calls) == 3


def test_new_prompt_version_or_model_starts_a_fresh_cache():
    judge, client, store = make("RELEVANT", "NOT_RELEVANT")
    judge.judge("d001", "Q?", "ref", "chunk")
    judge.model = "other-model"
    assert judge.judge("d001", "Q?", "ref", "chunk") is False
    assert len(client.calls) == 2 and len(store.d) == 2


def test_prompt_is_filled_and_no_temperature_is_sent():
    judge, client, _ = make("NOT_RELEVANT")
    judge.judge("d001", "How to store passwords?", "Use Argon2id.", "Argon2id params {m, t}")
    call = client.calls[0]
    assert set(call) == {"model", "input"}  # gpt-6-luna rejects temperature=0: send none
    assert call["model"] == "judge-model"
    for part in ("How to store passwords?", "Use Argon2id.", "Argon2id params {m, t}"):
        assert part in call["input"]
    assert "{" not in call["input"].replace("{m, t}", "")  # every placeholder was filled


@pytest.mark.parametrize("reply,expected", [
    ("RELEVANT", True), ("NOT_RELEVANT", False), ("relevant", True),
    (" NOT_RELEVANT.\n", False), ("**RELEVANT**", True),
])
def test_parse_verdict_accepts_the_two_words(reply, expected):
    assert rj.parse_verdict(reply) is expected


@pytest.mark.parametrize("reply", ["", "Yes", "RELEVANT, because it mentions bcrypt", "NOT RELEVANT"])
def test_parse_verdict_rejects_anything_else(reply):
    with pytest.raises(rj.JudgeReplyError):
        rj.parse_verdict(reply)


def test_bad_reply_is_not_cached():
    judge, client, store = make("Maybe?", "RELEVANT")
    with pytest.raises(rj.JudgeReplyError):
        judge.judge("d001", "Q?", "ref", "chunk")
    assert store.d == {}
    assert judge.judge("d001", "Q?", "ref", "chunk") is True  # asked again next time


def test_unanswerable_row_is_refused():
    judge, client, _ = make()
    with pytest.raises(ValueError, match="no reference answer"):
        judge.judge("d013", "Q?", None, "chunk")
    assert client.calls == []


def test_config_names_an_existing_prompt_file():
    cfg = load_config()
    text = rj.load_prompt(cfg["prompts"]["relevance_judge"])
    for ph in ("{question}", "{reference_answer}", "{chunk_text}"):
        assert ph in text


@pytest.fixture
def conn():
    try:
        c = db.connect()
    except (psycopg.OperationalError, RuntimeError):
        pytest.skip("Postgres not reachable (docker compose up -d)")
    try:
        c.execute("SELECT 1 FROM relevance_labels LIMIT 1")
    except psycopg.errors.UndefinedTable:
        c.close()
        pytest.skip("relevance_labels missing (apply sql/002_relevance_labels.sql)")
    yield c
    c.execute("DELETE FROM relevance_labels WHERE question_id LIKE '__test__%'")
    c.commit()
    c.close()


def test_pg_store_round_trip_and_first_label_wins(conn):
    store = rj.PgLabelStore(conn)
    key = ("__test__q1", "hash1", "relevance_judge_v1", "judge-model")
    assert store.get(*key) is None
    store.put(*key, True)
    store.put(*key, False)  # already labeled: ignored
    assert store.get(*key) is True
    assert store.get("__test__q1", "hash1", "relevance_judge_v1", "other-model") is None
