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


@app.command()
def index(
    strategy: str = typer.Option("all", help="fixed | overlap | structure | hierarchical | all"),
    config: Path = typer.Option(Path("config.yaml"), help="Config file"),
) -> None:
    """Chunk every sheet with one or all strategies and save the chunks to Postgres.
    (Embedding the chunks is added in M3.)"""
    import statistics

    from securebot.chunking.base import DB_STRATEGIES, STRATEGIES, chunk_sheets, get_chunker
    from securebot.chunking.tokens import HFTokenCounter
    from securebot.index import db
    from securebot.ingest.manifest import sheet_paths
    from securebot.ingest.parser import parse_sheet

    cfg = load_config(config)
    names = list(STRATEGIES) if strategy == "all" else [strategy]
    if any(n not in STRATEGIES for n in names):
        raise typer.BadParameter(f"--strategy must be one of {STRATEGIES} or all")
    commit = cfg["corpus"]["commit"]
    sheets = [parse_sheet(p, commit) for p in sheet_paths(CORPUS_DIR)]
    if not sheets:
        typer.echo("no sheets found: run `securebot ingest` first", err=True)
        raise typer.Exit(code=1)
    counter = HFTokenCounter(cfg["models"]["embedding"])
    for name in names:
        chunks = chunk_sheets(get_chunker(name, cfg, counter), sheets)
        with db.connect() as conn:
            result = db.upsert_chunks(conn, chunks, DB_STRATEGIES[name])
        for kind in DB_STRATEGIES[name]:
            sizes = [c.token_count for c in chunks if c.strategy == kind]
            typer.echo(f"{kind:12} {len(sizes):5} chunks | median {statistics.median(sizes):5.0f} "
                       f"| max {max(sizes):5} tokens")
        typer.echo(f"{'':12} saved: {result}")


@app.command()
def search(
    question: str = typer.Argument(..., help="The question to search for"),
    strategy: str = typer.Option("structure", help="fixed | overlap | structure | hier_child"),
    k: int = typer.Option(5, help="How many results"),
    tokenizer: str = typer.Option(None, help="Override bm25.tokenizer: plain | security"),
    auto_filter: bool = typer.Option(None, "--auto-filter/--no-auto-filter",
                                     help="Override auto_framework_filter"),
    config: Path = typer.Option(Path("config.yaml"), help="Config file"),
) -> None:
    """Keyword (BM25) search over saved chunks: a quick way to look at results by hand."""
    from securebot.index import db
    from securebot.retrieve.filters import resolve_filters
    from securebot.retrieve.keyword import KeywordRetriever

    cfg = load_config(config)
    if tokenizer:
        cfg["bm25"]["tokenizer"] = tokenizer
    if auto_filter is not None:
        cfg["auto_framework_filter"] = auto_filter
    with db.connect() as conn:
        chunks = db.load_chunks(conn, strategy)
    if not chunks:
        typer.echo(f"no chunks for {strategy!r}: run `securebot index` first", err=True)
        raise typer.Exit(code=1)
    retriever = KeywordRetriever(chunks, cfg)
    filters = resolve_filters(question, None, cfg)
    typer.echo(f"BM25 ({cfg['bm25']['tokenizer']} tokenizer) over {len(chunks)} {strategy} chunks")
    if filters:
        typer.echo(f"auto-filter: framework sheets limited to {filters['allowed_framework_sheets']}")
    for rank, (chunk, score) in enumerate(retriever.search(question, k, filters), 1):
        snippet = " ".join(chunk.text.split())[:110]
        typer.echo(f"{rank}. {score:6.2f}  {chunk.section_ids[0]}\n     {snippet}")
