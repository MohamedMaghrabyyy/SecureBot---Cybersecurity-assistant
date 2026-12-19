"""validate_testset and dataset upload. Uses fakes: no database for the unit checks, no LangFuse."""

import copy
from pathlib import Path

import pytest
from langfuse.api import NotFoundError

from securebot.eval import datasets
from securebot.eval.validate_testset import load_rows, validate

ROOT = Path(__file__).parents[1]


def good_sets() -> tuple[dict, dict]:
    paths = {"S#a": "S › A", "S#b": "S › B"}

    def row(i, answerable=True, seed="S#a", path="S › A"):
        return {"id": i, "type": "direct" if answerable else "unanswerable",
                "answerable": answerable, "question": f"question {i}?",
                "seed_sections": [seed] if answerable else [],
                "seed_paths": [path] if answerable else [],
                "reference_answer": "an answer" if answerable else None}

    test = [row(f"q{i:03}") for i in range(42)] + [row(f"q{i:03}", False) for i in range(42, 50)]
    dev = [row(f"d{i:03}", seed="S#b", path="S › B") for i in range(12)]
    dev += [row(f"d{i:03}", False) for i in range(12, 15)]
    return {"test": test, "dev": dev}, paths


def test_valid_sets_have_no_errors():
    sets, paths = good_sets()
    assert validate(sets, paths) == []


@pytest.mark.parametrize("break_it, expected", [
    (lambda s: s["test"].pop(), "test: 49 rows"),
    (lambda s: s["dev"][0].update(seed_sections=["S#missing"]), "not in the sections table"),
    (lambda s: s["dev"][0].update(seed_sections=["S#a"], seed_paths=["S › A"]), "shared between test and dev"),
    (lambda s: s["test"][0].update(seed_paths=["wrong path"]), "!= sections.path"),
    (lambda s: s["test"][45].update(seed_sections=["S#a"], seed_paths=["S › A"]), "unanswerable but has seeds"),
    (lambda s: s["test"][0].update(reference_answer=""), "no reference_answer"),
    (lambda s: s["test"][1].update(id="q000"), "duplicate ids"),
    (lambda s: s["test"][0].update(answerable=False), "type and answerable flag disagree"),
    (lambda s: s["test"][0].pop("seed_paths"), "keys"),
])
def test_each_problem_is_reported(break_it, expected):
    sets, paths = good_sets()
    sets = copy.deepcopy(sets)
    break_it(sets)
    errors = validate(sets, paths)
    assert any(expected in e for e in errors), errors


def test_real_files_load():
    assert len(load_rows("test", ROOT / "data")) == 50
    assert len(load_rows("dev", ROOT / "data")) == 15


class FakeLangfuse:
    def __init__(self, existing=()):
        self.datasets = {name: [] for name in existing}
        self.flushed = False

    def get_dataset(self, name):
        if name not in self.datasets:
            raise NotFoundError(body="not found")
        return self.datasets[name]

    def create_dataset(self, *, name, description=None, metadata=None):
        self.datasets[name] = []

    def create_dataset_item(self, *, dataset_name, **item):
        self.datasets[dataset_name].append(item)

    def flush(self):
        self.flushed = True


def test_upload_creates_one_item_per_row():
    sets, _ = good_sets()
    client = FakeLangfuse()
    name = datasets.upload_dataset(client, "test", sets["test"], "abc")
    assert name == "securebot-test"
    items = client.datasets[name]
    assert len(items) == 50 and client.flushed
    first = items[0]
    assert first["id"] == "securebot-test-q000"
    assert first["input"] == {"question": "question q000?"}
    assert first["expected_output"] == "an answer"
    assert first["metadata"] == {"id": "q000", "type": "direct", "answerable": True,
                                 "seed_sections": ["S#a"]}
    assert items[-1]["expected_output"] is None  # unanswerable


def test_upload_refuses_to_overwrite():
    sets, _ = good_sets()
    client = FakeLangfuse(existing=["securebot-test"])
    with pytest.raises(datasets.DatasetExistsError):
        datasets.upload_dataset(client, "test", sets["test"], "abc")
    assert client.datasets["securebot-test"] == []  # untouched


def test_versioned_set_names(tmp_path):
    from securebot.eval.validate_testset import latest_set, role_of

    assert role_of("dev") == "dev" and role_of("dev_v2") == "dev" and role_of("test_v10") == "test"
    with pytest.raises(ValueError):
        role_of("devv2")
    for name in ("dev", "dev_v2", "dev_v10", "test"):
        (tmp_path / f"{name}.jsonl").write_text("", encoding="utf-8")
    assert latest_set("dev", tmp_path) == "dev_v10"   # numeric, not alphabetical
    assert latest_set("test", tmp_path) == "test"
    assert datasets.dataset_name("dev_v2") == "securebot-dev-v2"


def test_dev_v2_replaces_only_d014():
    old = {r["id"]: r for r in load_rows("dev", ROOT / "data")}
    new = {r["id"]: r for r in load_rows("dev_v2", ROOT / "data")}
    assert set(old) - set(new) == {"d014"} and set(new) - set(old) == {"d016"}
    assert all(old[i] == new[i] for i in old if i != "d014")
    assert new["d016"]["answerable"] is False and new["d016"]["seed_sections"] == []
