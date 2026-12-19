"""The `securebot` command line: `securebot <command>` (or `python -m securebot <command>`)."""

from pathlib import Path

import typer

from securebot.config import load_config

app = typer.Typer(no_args_is_help=True, add_completion=False)

CORPUS_DIR = Path("corpus")
MANIFEST_PATH = Path("data/corpus_manifest.json")


@app.callback()
def main() -> None:
    """SecureBot: OWASP cheat-sheet assistant."""


@app.command()
def ingest(config: Path = typer.Option(Path("config.yaml"), help="Config file")) -> None:
    """Fetch the pinned corpus, parse every sheet, and save sheets + sections to Postgres."""
    from securebot.index import db
    from securebot.ingest.manifest import (
        build_manifest, ensure_corpus, sheet_paths, word_count, write_manifest)
    from securebot.ingest.parser import parse_sheet

    corpus = load_config(config)["corpus"]
    repo, commit = corpus["repo"], corpus["commit"]

    typer.echo(f"corpus: {repo} @ {commit[:12]}")
    ensure_corpus(repo, commit, CORPUS_DIR)
    write_manifest(build_manifest(CORPUS_DIR, repo, commit), MANIFEST_PATH)

    paths = sheet_paths(CORPUS_DIR)
    sheets = [parse_sheet(p, commit) for p in paths]
    words = {p.stem: word_count(p) for p in paths}
    n_sections = sum(len(s.sections) for s in sheets)
    typer.echo(f"parsed: {len(sheets)} sheets, {n_sections} sections")

    with db.connect() as conn:  # one transaction: all or nothing
        db.upsert_sheets(conn, sheets, commit, words)
        db.upsert_sections(conn, sheets)
    typer.echo("saved to Postgres: sheets, sections")
