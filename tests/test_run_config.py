"""Run config overlays: deep merge onto config.yaml, the run block, run names."""

from pathlib import Path

import pytest
import yaml

from securebot.eval.run_config import deep_merge, load_run_config, run_name_for

ROOT = Path(__file__).parents[1]


def write(tmp_path, name, data):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


BASE = {"chunking": "structure", "bm25": {"k1": 1.2, "b": 0.75, "tokenizer": "plain"},
        "rerank": {"enabled": True, "top_n": 30}}


def test_deep_merge_merges_nested_dicts_and_copies():
    out = deep_merge(BASE, {"bm25": {"tokenizer": "security"}, "chunking": "fixed"})
    assert out["bm25"] == {"k1": 1.2, "b": 0.75, "tokenizer": "security"}
    assert out["chunking"] == "fixed"
    assert BASE["bm25"]["tokenizer"] == "plain"  # base untouched


def test_load_run_config_merges_and_names_the_run(tmp_path):
    base = write(tmp_path, "config.yaml", BASE)
    p = write(tmp_path, "s1-fixed-bm25.yaml", {"run": {"step": 1, "mode": "retrieval"},
                                               "chunking": "fixed", "rerank": {"enabled": False}})
    cfg = load_run_config(p, base)
    assert cfg["chunking"] == "fixed"
    assert cfg["rerank"] == {"enabled": False, "top_n": 30}
    assert cfg["run"] == {"step": 1, "mode": "retrieval", "name": "s1-fixed-bm25"}


@pytest.mark.parametrize("overlay,msg", [
    ({"chunking": "fixed"}, "run:"),
    ({"run": {"step": 9, "mode": "retrieval"}}, "0-7"),
    ({"run": {"step": 1, "mode": "fast"}}, "run.mode"),
    ({"run": {"step": 1, "mode": "retrieval"}, "chunkng": "fixed"}, "chunkng"),  # typo
])
def test_bad_overlays_are_refused(tmp_path, overlay, msg):
    base = write(tmp_path, "config.yaml", BASE)
    with pytest.raises(ValueError, match=msg):
        load_run_config(write(tmp_path, "x.yaml", overlay), base)


def test_run_names():
    assert run_name_for("configs/s1-fixed-bm25.yaml", 1) == "s1-fixed-bm25"
    assert run_name_for("configs/hyde.yaml", 6) == "s6-hyde"


def test_every_shipped_config_loads():
    files = sorted((ROOT / "configs").glob("*.yaml"))
    assert len(files) >= 6
    for f in files:
        cfg = load_run_config(f, ROOT / "config.yaml")
        assert cfg["run"]["name"] == f.stem  # file names already carry their step
