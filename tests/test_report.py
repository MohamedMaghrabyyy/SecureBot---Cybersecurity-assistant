"""Report tables from saved runs (no LLM)."""

import json

import pytest

from securebot.eval.report import build_report, write_readme


def run(name, recalls):
    pq = [{"id": f"q{i}", "type": "direct", "answerable": True,
           "scores": {"context_recall": r, "rr": r, "ap@10": r}} for i, r in enumerate(recalls)]
    m = {"context_recall": sum(recalls) / len(recalls), "mrr": 0.5, "map@10": 0.5,
         "context_precision": 0.5, "recall@5": 0.5, "recall@10": 0.5, "precision@5": 0.5,
         "precision@10": 0.5, "context_tokens_mean": 4000, "latency_ms_mean": 300,
         "n_questions": len(recalls), "n_answerable": len(recalls),
         "by_type": {"direct": {"n": len(recalls), "context_recall": 0.5}}}
    return {"run_name": name, "metrics": m, "per_question": pq}


def test_report_builds_tables_and_fills_the_readme(tmp_path):
    d = tmp_path / "results" / "test"
    d.mkdir(parents=True)
    for name, rec in [("s1-overlap-bm25", [0.0, 0.5, 1.0]), ("s3-overlap-hybrid", [1.0, 1.0, 1.0])]:
        (d / f"{name}.json").write_text(json.dumps(run(name, rec)), encoding="utf-8")
    text = build_report("test", tmp_path / "results")
    assert "| Overlap + BM25 | 0.500 |" in text and "| Overlap + hybrid | 1.000 |" in text
    assert "| hybrid vs BM25 (overlap) | Context recall | 0.500 | 1.000 | +0.500" in text
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- results:start -->\nold\n<!-- results:end -->\nend\n", encoding="utf-8")
    write_readme(text, readme)
    out = readme.read_text(encoding="utf-8")
    assert "old" not in out and "Overlap + hybrid" in out and out.endswith("end\n")
    readme.write_text("no markers", encoding="utf-8")
    with pytest.raises(ValueError):
        write_readme(text, readme)
