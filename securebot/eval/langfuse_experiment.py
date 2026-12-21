"""Eval runner, part 2: show a saved run as a LangFuse experiment (design.md Â§11 Experiments).

LangFuse SDK 5.x ties a trace to a dataset only while the trace is being created (inside
`run_experiment`); traces cannot be linked afterwards. So `publish_run` replays a saved
results file through `run_experiment` on the dataset's items: the task returns the saved record (no search,
no LLM call) and the evaluators return the saved scores. Each published experiment is named
after the run plus the time it was scored, so a rescore published later is a new, clearly
dated experiment instead of extra items mixed into the old one.

The results JSON and `eval_runs` stay the source of truth; LangFuse is a viewer. Publish
after the stage's last rescore, when the numbers are final.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from securebot.eval.datasets import dataset_name

ITEM_SCORES = ("context_recall", "context_precision", "recall@5", "recall@10", "precision@5",
               "precision@10", "rr", "ap@10")
GEN_ITEM_SCORES = ("refusal_correct", "faithfulness", "answer_relevancy", "citation_accuracy",
                   "ragas_context_precision", "ragas_context_recall")
GEN_RUN_SCORES = ("refusal_accuracy", "faithfulness", "answer_relevancy", "citation_accuracy",
                  "ragas_context_precision", "ragas_context_recall")
RUN_SCORES = ("context_recall", "context_precision", "recall@5", "recall@10", "precision@5",
              "precision@10", "mrr", "map@10", "context_tokens_mean")
TOP_N_SHOWN = 10


class AlreadyPublishedError(RuntimeError):
    pass


def scored_at(result: dict) -> str:
    """When the run's current scores were computed: its last rescore, else its creation."""
    return result.get("rescored_at") or result["created_at"]


def experiment_run_name(result: dict) -> str:
    when = datetime.fromisoformat(scored_at(result)).strftime("%Y-%m-%d %H:%M UTC")
    return f"{result['run_name']} (scored {when})"


def experiment_metadata(result: dict) -> dict[str, str]:
    """Run facts shown on the experiment in LangFuse (values must be strings)."""
    cfg = result["config"]
    meta = {
        "run_name": result["run_name"], "dataset": result["dataset"],
        "step": str(result["step"]), "mode": result["mode"],
        "chunking": str(cfg.get("chunking")), "retriever": str(cfg.get("retriever")),
        "bm25_tokenizer": str(cfg.get("bm25", {}).get("tokenizer")),
        "rerank": str(cfg.get("rerank", {}).get("enabled")),
        "auto_framework_filter": str(cfg.get("auto_framework_filter")),
        "context_token_budget": str(cfg.get("context_token_budget")),
        "judge": f"{result['judge']['model']} / {result['judge']['prompt_version']}",
        "git_sha": str(result.get("git_sha")), "git_dirty": str(result.get("git_dirty")),
        "corpus_commit": result["corpus_commit"], "scored_at": scored_at(result),
    }
    return meta


def item_output(rec: dict) -> dict:
    """What one question's experiment item shows: the saved retrieval result."""
    return {
        "context_sections": rec["context_sections"],
        "ranked_sections_top10": rec["ranked_sections"][:TOP_N_SHOWN],
        "context_tokens": rec["context_tokens"],
        "filters": rec["filters"],
        "seed_sections": rec.get("seed_sections", []),
        "original_trace_id": rec.get("trace_id"),  # the run's own trace: bm25, context, judge spans
        **({"answer": rec["answer"], "refused": rec["refused"],
            "refusal_gate": rec.get("refusal_gate"), "citations": rec.get("citations", [])}
           if "answer" in rec else {}),
    }


def publish_run(client: Any, path: Path, force: bool = False) -> str | None:
    """Publish one results file as a LangFuse experiment on its dataset; returns the URL.

    Refuses to publish the same scores twice (recorded under "langfuse" in the file) unless
    `force`. Every question must exist as an item of the uploaded dataset.
    """
    from langfuse import Evaluation

    path = Path(path)
    result = json.loads(path.read_text(encoding="utf-8"))
    if "metrics" not in result:
        raise ValueError(f"{path} has no scores yet")
    run_name = experiment_run_name(result)
    done = result.get("langfuse") or {}
    if done.get("scored_at") == scored_at(result) and not force:
        raise AlreadyPublishedError(
            f"{path} with these scores is already published as {done.get('run_name')!r}"
            f" ({done.get('url')}); pass --force to publish again")

    ds_name = dataset_name(result["dataset"])
    dataset = client.get_dataset(ds_name)
    recs = {f"{ds_name}-{r['id']}": r for r in result["per_question"]}
    items = [it for it in dataset.items if it.id in recs]
    missing = sorted(set(recs) - {it.id for it in items})
    if missing:
        raise ValueError(f"dataset {ds_name!r} has no items {missing}; upload the set first")

    def task(*, item, **_):
        return item_output(recs[item.id])

    def item_scores(*, input, output, expected_output, metadata, **_):
        rec = recs[f"{ds_name}-{metadata['id']}"]
        gen = [Evaluation(name=n, value=float(v)) for n, v in rec.get("generation", {}).items()
               if n in GEN_ITEM_SCORES and v is not None]  # end-to-end runs (step 7)
        if not rec["answerable"]:
            return gen  # unanswerable rows have no seeds, so no retrieval scores
        return [Evaluation(name=n, value=float(rec["scores"][n])) for n in ITEM_SCORES] + gen

    def run_scores(*, item_results, **_):
        m = result["metrics"]
        g = m.get("generation", {})
        return [Evaluation(name=n, value=float(m[n])) for n in RUN_SCORES] + [
            Evaluation(name=n, value=float(g[n])) for n in GEN_RUN_SCORES if g.get(n) is not None]

    exp = client.run_experiment(  # data = only this run's items, so a subset run is fine
        name=result["run_name"], run_name=run_name, data=items,
        description=f"step {result['step']} ({result['mode']}) on {result['dataset']}; "
                    f"saved results replayed from {path.as_posix()}, no search or LLM call",
        task=task, evaluators=[item_scores], run_evaluators=[run_scores],
        metadata=experiment_metadata(result), max_concurrency=10,
    )
    result["langfuse"] = {"run_name": run_name, "scored_at": scored_at(result),
                          "experiment_id": exp.experiment_id, "url": exp.experiment_url}
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return exp.experiment_url
