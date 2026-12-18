"""Pinned corpus checkout and the corpus manifest (design.md §3)."""

import json
import subprocess
from pathlib import Path

SHEETS_SUBDIR = "cheatsheets"


def repo_url(repo: str) -> str:
    """'OWASP/CheatSheetSeries' -> GitHub clone URL; URLs and local paths pass through."""
    if "://" in repo or Path(repo).exists():
        return repo
    return f"https://github.com/{repo}.git"


def _git(dest: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(dest), *args], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _head(dest: Path) -> str | None:
    if not (dest / ".git").exists():
        return None
    try:
        return _git(dest, "rev-parse", "HEAD")
    except subprocess.CalledProcessError:  # repo initialised but nothing checked out yet
        return None


def ensure_corpus(repo: str, commit: str, dest: Path) -> Path:
    """Make `dest` a checkout of `repo` at exactly `commit`. Idempotent.

    Fetches only that one commit (depth 1), so the full history is never downloaded.
    Files keep the upstream LF line endings even where git's autocrlf is on (Windows),
    so character offsets match the upstream bytes on every machine.
    """
    dest = Path(dest)
    if _head(dest) == commit:
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        _git(dest, "init", "--quiet")
        _git(dest, "config", "core.autocrlf", "false")
        _git(dest, "config", "core.eol", "lf")
        _git(dest, "remote", "add", "origin", repo_url(repo))
    _git(dest, "fetch", "--quiet", "--depth", "1", "origin", commit)
    _git(dest, "checkout", "--quiet", "--detach", "FETCH_HEAD")
    head = _head(dest)
    if head != commit:
        raise RuntimeError(f"corpus checkout is at {head}, expected {commit}")
    return dest


def sheet_paths(corpus_dir: Path) -> list[Path]:
    """All cheat-sheet Markdown files, sorted by name."""
    return sorted((Path(corpus_dir) / SHEETS_SUBDIR).glob("*.md"))


def word_count(path: Path) -> int:
    """Runs of non-whitespace bytes (ASCII whitespace as separators).

    Close to `wc -w`, but deterministic across platforms: real `wc` results vary with
    its version and locale.
    """
    return len(Path(path).read_bytes().split())


def build_manifest(corpus_dir: Path, repo: str, commit: str) -> dict:
    paths = sheet_paths(corpus_dir)
    return {
        "repo": repo,
        "commit": commit,
        "sheet_count": len(paths),
        "word_count": sum(word_count(p) for p in paths),
        "word_count_method": "non-whitespace byte runs over cheatsheets/*.md (close to wc -w)",
    }


def write_manifest(manifest: dict, out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
