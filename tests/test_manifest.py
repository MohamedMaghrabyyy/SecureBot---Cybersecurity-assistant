"""Tests for the pinned checkout and manifest. Uses a local git repo, no network."""

import json
import subprocess
from pathlib import Path

import pytest

from securebot.config import load_config
from securebot.ingest.manifest import (
    build_manifest,
    ensure_corpus,
    repo_url,
    sheet_paths,
    word_count,
    write_manifest,
)


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def source_repo(tmp_path: Path) -> tuple[str, str, str]:
    """A local repo with two commits; returns (url, first_sha, second_sha)."""
    src = tmp_path / "src"
    (src / "cheatsheets").mkdir(parents=True)
    git(src, "init", "--quiet")
    git(src, "config", "user.email", "test@example.com")
    git(src, "config", "user.name", "test")
    git(src, "config", "uploadpack.allowAnySHA1InWant", "true")
    (src / "cheatsheets" / "B_Cheat_Sheet.md").write_text("# B\n\nthree words here\n", newline="\n")
    (src / "cheatsheets" / "A_Cheat_Sheet.md").write_text("# A\n\none two\n", newline="\n")
    (src / "README.md").write_text("not a sheet\n", newline="\n")
    git(src, "add", ".")
    git(src, "commit", "--quiet", "-m", "first")
    first = git(src, "rev-parse", "HEAD")
    (src / "cheatsheets" / "C_Cheat_Sheet.md").write_text("# C\n", newline="\n")
    git(src, "add", ".")
    git(src, "commit", "--quiet", "-m", "second")
    second = git(src, "rev-parse", "HEAD")
    return src.as_uri(), first, second


def test_repo_url():
    assert repo_url("OWASP/CheatSheetSeries") == "https://github.com/OWASP/CheatSheetSeries.git"
    assert repo_url("file:///x/y") == "file:///x/y"


def test_ensure_corpus_checks_out_pinned_commit(source_repo, tmp_path):
    url, first, _ = source_repo
    dest = ensure_corpus(url, first, tmp_path / "corpus")
    assert git(dest, "rev-parse", "HEAD") == first
    # the later commit's file must not be there
    assert [p.name for p in sheet_paths(dest)] == ["A_Cheat_Sheet.md", "B_Cheat_Sheet.md"]


def test_ensure_corpus_keeps_lf_line_endings(source_repo, tmp_path):
    url, first, _ = source_repo
    dest = ensure_corpus(url, first, tmp_path / "corpus")
    assert git(dest, "config", "core.autocrlf") == "false"
    assert b"\r\n" not in (dest / "cheatsheets" / "A_Cheat_Sheet.md").read_bytes()


def test_ensure_corpus_is_idempotent_and_moves_to_new_pin(source_repo, tmp_path):
    url, first, second = source_repo
    dest = tmp_path / "corpus"
    ensure_corpus(url, first, dest)
    ensure_corpus(url, first, dest)  # second call is a no-op
    assert git(dest, "rev-parse", "HEAD") == first
    ensure_corpus(url, second, dest)
    assert git(dest, "rev-parse", "HEAD") == second
    assert len(sheet_paths(dest)) == 3


def test_ensure_corpus_rejects_unknown_commit(source_repo, tmp_path):
    url, _, _ = source_repo
    with pytest.raises(subprocess.CalledProcessError):
        ensure_corpus(url, "0" * 40, tmp_path / "corpus")


def test_word_count_matches_wc(tmp_path):
    p = tmp_path / "x.md"
    p.write_bytes(b"# Title\n\n  one\ttwo\r\nthree`code`  \n")
    assert word_count(p) == 5  # '#', 'Title', 'one', 'two', 'three`code`'


def test_build_and_write_manifest(source_repo, tmp_path):
    url, first, _ = source_repo
    dest = ensure_corpus(url, first, tmp_path / "corpus")
    m = build_manifest(dest, "OWASP/CheatSheetSeries", first)
    assert m["commit"] == first
    assert m["sheet_count"] == 2
    assert m["word_count"] == 4 + 5  # A: '# A one two'; B: '# B three words here'
    out = tmp_path / "data" / "corpus_manifest.json"
    write_manifest(m, out)
    assert json.loads(out.read_text()) == m


def test_load_config_reads_real_file():
    cfg = load_config(Path(__file__).parents[1] / "config.yaml")
    assert cfg["corpus"]["commit"] == "ad0e0e691f66a6cfb85f6146ce51174e770ceefc"
    assert cfg["models"]["generator"] == "gpt-6-luna"


def test_load_config_rejects_non_mapping(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("- just\n- a list\n", newline="\n")
    with pytest.raises(ValueError):
        load_config(p)
