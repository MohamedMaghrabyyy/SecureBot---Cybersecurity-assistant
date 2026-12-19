"""The `securebot` command line: `securebot <command>` (or `python -m securebot <command>`)."""

from pathlib import Path

import typer

from securebot.config import load_config

app = typer.Typer(no_args_is_help=True, add_completion=False)
eval_app = typer.Typer(no_args_is_help=True, help="Eval sets and experiment runs.")
app.add_typer(eval_app, name="eval")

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


def _validated_sets() -> dict[str, list[dict]]:
    from securebot.eval.validate_testset import load_rows, section_paths_from_db, validate
    from securebot.index import db

    sets = {name: load_rows(name) for name in ("test", "dev")}
    with db.connect() as conn:
        errors = validate(sets, section_paths_from_db(conn))
    if errors:
        for e in errors:
            typer.echo(f"  - {e}", err=True)
        raise typer.Exit(code=1)
    return sets


@eval_app.command("validate")
def eval_validate() -> None:
    """Check data/test.jsonl and data/dev.jsonl against the sections table."""
    sets = _validated_sets()
    unanswerable = sum(not r["answerable"] for rows in sets.values() for r in rows)
    typer.echo(f"valid: {len(sets['test'])} test + {len(sets['dev'])} dev rows, "
               f"{unanswerable} unanswerable, every seed section exists, no shared seeds")


@eval_app.command("upload")
def eval_upload(
    set_name: str = typer.Option(..., "--set", help="test or dev"),
    config: Path = typer.Option(Path("config.yaml"), help="Config file"),
) -> None:
    """Create the LangFuse dataset securebot-<set> once (refuses to overwrite)."""
    from langfuse import get_client

    from securebot.eval.datasets import DatasetExistsError, upload_dataset
    from securebot.settings import load_env

    if set_name not in ("test", "dev"):
        raise typer.BadParameter("--set must be test or dev")
    rows = _validated_sets()[set_name]
    load_env()
    client = get_client()
    if not client.auth_check():
        typer.echo("LangFuse keys missing or rejected (see .env)", err=True)
        raise typer.Exit(code=1)
    try:
        name = upload_dataset(client, set_name, rows, load_config(config)["corpus"]["commit"])
    except DatasetExistsError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1)
    typer.echo(f"uploaded {len(rows)} items to LangFuse dataset {name!r}")
