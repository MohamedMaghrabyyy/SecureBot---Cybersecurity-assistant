"""langfuse_experiment.py: replays a saved run into a LangFuse experiment. Fake client only:
no network, no LLM."""

import json
from types import SimpleNamespace

import pytest

from securebot.eval.langfuse_experiment import (AlreadyPublishedError, experiment_run_name,
                                                publish_run)


class FakeDataset:
    def __init__(self, ids):
        self.items = [SimpleNamespace(id=f"securebot-dev-v2-{i}", input={"question": i},
                                      expected_output=None, metadata={"id": i}) for i in ids]
        self.calls = []


class FakeClient:
    def __init__(self, dataset):
        self.dataset = dataset
        self.asked = []

    def get_dataset(self, name):
        self.asked.append(name)
        return self.dataset

    def run_experiment(self, *, name, run_name, data, description, task, evaluators, run_evaluators,
                       metadata, max_concurrency):
        """Mimics the SDK: task + evaluators per item of `data`, then run evaluators."""
        items = []
        for it in data:
            out = task(item=it)
            evals = [e for ev in evaluators for e in ev(input=it.input, output=out,
                     expected_output=it.expected_output, metadata=it.metadata)]
            items.append({"id": it.id, "output": out, "scores": {e.name: e.value for e in evals}})
        run = {e.name: e.value for ev in run_evaluators for e in ev(item_results=items)}
        self.dataset.calls.append({"name": name, "run_name": run_name, "metadata": metadata,
                           "items": items, "run": run})
        return SimpleNamespace(experiment_id="exp-1", experiment_url="https://lf/exp-1")


def _scores(r):
    return {"context_recall": r, "context_precision": 0.5, "recall@5": 0.5, "recall@10": 1.0,
            "precision@5": 0.6, "precision@10": 0.5, "rr": 1.0, "ap@10": 0.75,
            "relevant_context_chunks": 1, "context_chunks": 2}


def _result(tmp_path, **extra):
    rec = lambda qid, ans, **kw: {"id": qid, "type": "direct", "answerable": ans,
                                  "filters": {}, "ranked_sections": [f"S#{n}" for n in range(12)],
                                  "context_sections": ["S#0", "S#1"], "context_tokens": 4100,
                                  "trace_id": f"t-{qid}", **kw}
    result = {"run_name": "s1-fixed-bm25", "dataset": "dev_v2", "step": 1, "mode": "retrieval",
              "created_at": "2026-12-19T21:50:33+00:00", "git_sha": "abc", "git_dirty": False,
              "corpus_commit": "ad0e0e6", "judge": {"model": "m", "prompt_version": "p1"},
              "config": {"chunking": "fixed", "retriever": "bm25", "bm25": {"tokenizer": "plain"}},
              "per_question": [rec("d001", True, scores=_scores(0.5)), rec("d013", False)],
              "metrics": {"context_recall": 0.5, "context_precision": 0.5, "recall@5": 0.5,
                          "recall@10": 1.0, "precision@5": 0.6, "precision@10": 0.5,
                          "mrr": 1.0, "map@10": 0.75, "context_tokens_mean": 4100.0}, **extra}
    path = tmp_path / "s1-fixed-bm25.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    return path


def test_publish_replays_saved_scores(tmp_path):
    ds = FakeDataset(["d001", "d013", "d002"])  # d002: in the dataset, not in this run
    client = FakeClient(ds)
    url = publish_run(client, _result(tmp_path))
    assert url == "https://lf/exp-1"
    assert client.asked == ["securebot-dev-v2"]
    call = ds.calls[0]
    assert call["run_name"] == "s1-fixed-bm25 (scored 2026-12-19 21:50 UTC)"
    assert call["metadata"]["chunking"] == "fixed" and call["metadata"]["step"] == "1"
    assert all(isinstance(v, str) for v in call["metadata"].values())
    by_id = {i["id"]: i for i in call["items"]}
    assert by_id["securebot-dev-v2-d001"]["scores"] == {
        "context_recall": 0.5, "context_precision": 0.5, "recall@5": 0.5, "recall@10": 1.0,
        "precision@5": 0.6, "precision@10": 0.5, "rr": 1.0, "ap@10": 0.75}
    assert by_id["securebot-dev-v2-d013"]["scores"] == {}  # unanswerable: no retrieval scores
    out = by_id["securebot-dev-v2-d001"]["output"]
    assert len(out["ranked_sections_top10"]) == 10 and out["original_trace_id"] == "t-d001"
    assert call["run"]["mrr"] == 1.0 and call["run"]["context_tokens_mean"] == 4100.0


def test_publish_records_itself_and_refuses_a_repeat(tmp_path):
    path = _result(tmp_path)
    publish_run(FakeClient(FakeDataset(["d001", "d013"])), path)
    saved = json.loads(path.read_text(encoding="utf-8"))["langfuse"]
    assert saved["url"] == "https://lf/exp-1" and saved["scored_at"] == "2026-12-19T21:50:33+00:00"
    with pytest.raises(AlreadyPublishedError):
        publish_run(FakeClient(FakeDataset(["d001", "d013"])), path)
    publish_run(FakeClient(FakeDataset(["d001", "d013"])), path, force=True)  # allowed


def test_a_rescore_is_a_new_dated_experiment(tmp_path):
    path = _result(tmp_path)
    publish_run(FakeClient(FakeDataset(["d001", "d013"])), path)
    result = json.loads(path.read_text(encoding="utf-8"))
    result["rescored_at"] = "2026-12-20T09:05:00+00:00"
    path.write_text(json.dumps(result), encoding="utf-8")
    ds = FakeDataset(["d001", "d013"])
    publish_run(FakeClient(ds), path)  # new scores: not a repeat
    assert ds.calls[0]["run_name"] == "s1-fixed-bm25 (scored 2026-12-20 09:05 UTC)"
    assert experiment_run_name(result) == ds.calls[0]["run_name"]


def test_missing_dataset_items_fail_before_publishing(tmp_path):
    ds = FakeDataset(["d001"])  # d013 missing
    with pytest.raises(ValueError, match="d013"):
        publish_run(FakeClient(ds), _result(tmp_path))
    assert ds.calls == []


def test_unscored_results_are_refused(tmp_path):
    path = _result(tmp_path)
    result = json.loads(path.read_text(encoding="utf-8"))
    del result["metrics"]
    path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="no scores"):
        publish_run(FakeClient(FakeDataset(["d001", "d013"])), path)
