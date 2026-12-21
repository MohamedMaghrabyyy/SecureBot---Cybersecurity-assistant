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


def _validated_sets(test: str | None = None, dev: str | None = None) -> dict[str, list[dict]]:
    """Validate a test file and a dev file together (default: the newest version of each).
    Keys are the roles 'test' and 'dev'."""
    from securebot.eval.validate_testset import (latest_set, load_rows, role_of,
                                                 section_paths_from_db, validate)
    from securebot.index import db

    names = {"test": test or latest_set("test"), "dev": dev or latest_set("dev")}
    for role, name in names.items():
        if role_of(name) != role:
            raise typer.BadParameter(f"{name!r} is not a {role} set")
    typer.echo(f"checking data/{names['test']}.jsonl + data/{names['dev']}.jsonl")
    sets = {role: load_rows(name) for role, name in names.items()}
    with db.connect() as conn:
        errors = validate(sets, section_paths_from_db(conn))
    if errors:
        for e in errors:
            typer.echo(f"  - {e}", err=True)
        raise typer.Exit(code=1)
    return sets


@eval_app.command("validate")
def eval_validate(
    test: str = typer.Option(None, help="Test set file stem (default: newest test / test_vN)"),
    dev: str = typer.Option(None, help="Dev set file stem (default: newest dev / dev_vN)"),
) -> None:
    """Check a test and a dev file together against the sections table."""
    sets = _validated_sets(test, dev)
    unanswerable = sum(not r["answerable"] for rows in sets.values() for r in rows)
    typer.echo(f"valid: {len(sets['test'])} test + {len(sets['dev'])} dev rows, "
               f"{unanswerable} unanswerable, every seed section exists, no shared seeds")


@eval_app.command("upload")
def eval_upload(
    set_name: str = typer.Option(..., "--set", help="test, dev or a new version (dev_v2...)"),
    config: Path = typer.Option(Path("config.yaml"), help="Config file"),
) -> None:
    """Create the LangFuse dataset securebot-<set> once (refuses to overwrite)."""
    from langfuse import get_client

    from securebot.eval.datasets import DatasetExistsError, upload_dataset
    from securebot.settings import load_env

    from securebot.eval.validate_testset import role_of

    try:
        role = role_of(set_name)
    except ValueError as e:
        raise typer.BadParameter(str(e))
    rows = _validated_sets(**{role: set_name})[role]  # checked together with the other set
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


def _eval_parts(cfg: dict, conn):
    """The judge, its label store and the chunk/section lookups a run or rescore needs."""
    from openai import OpenAI

    from securebot.eval.relevance_judge import PgLabelStore, RelevanceJudge
    from securebot.eval.run import ChunkIndex
    from securebot.index import db
    from securebot.settings import load_env

    load_env()
    store = PgLabelStore(db.connect(autocommit=True))  # labels commit at once, from threads
    judge = RelevanceJudge(OpenAI(), store, cfg)
    return judge, store, ChunkIndex.from_db(conn), db.load_seed_regions(conn)


def _metrics_line(m: dict) -> str:
    return (f"context recall {m['context_recall']:.3f} | context precision "
            f"{m['context_precision']:.3f} | R@5 {m['recall@5']:.3f} | R@10 {m['recall@10']:.3f}"
            f" | P@5 {m['precision@5']:.3f} | P@10 {m['precision@10']:.3f} | MRR {m['mrr']:.3f}"
            f" | MAP@10 {m['map@10']:.3f}")


@eval_app.command("run")
def eval_run(
    set_name: str = typer.Option(..., "--set", help="Eval set: data/<set>.jsonl (dev, test, dev_v2...)"),
    config: Path = typer.Option(..., help="Run config overlay, e.g. configs/s1-fixed-bm25.yaml"),
    force: bool = typer.Option(False, help="Replace an existing results file"),
) -> None:
    """One run: results/<set>/<run name>.json + an eval_runs row. Calls the judge LLM;
    end-to-end runs (run.mode: end_to_end) also generate answers and score them (Ragas,
    citation judge)."""
    from securebot import tracing
    from securebot.eval.run import ResultExistsError, run_experiment
    from securebot.eval.run_config import load_run_config
    from securebot.eval.validate_testset import load_rows
    from securebot.index import db
    from securebot.retrieve.pipeline import Retriever

    cfg = load_run_config(config)
    rows = load_rows(set_name)
    with db.connect() as conn:
        judge, store, index, regions = _eval_parts(cfg, conn)
        retriever = Retriever.from_db(cfg, conn)
        answerer = generation = None
        if cfg["run"]["mode"] == "end_to_end":
            from securebot.eval.citation_metrics import CitationJudge
            from securebot.eval.generation_metrics import GenerationScorer
            from securebot.eval.ragas_metrics import RagasScorer, make_metrics
            from securebot.generate import Answerer
            from securebot.generate.sections import load_section_info
            from securebot.index.embed import Embedder
            answerer = Answerer(cfg, retriever, load_section_info(conn))
            embedder = retriever.dense.embedder if retriever.dense is not None else Embedder(cfg)
            generation = GenerationScorer(
                RagasScorer(make_metrics(cfg, embedder), cfg["eval"]["ragas_workers"]),
                CitationJudge(cfg))
        typer.echo(f"{cfg['run']['name']} on {set_name}: {len(rows)} questions")
        try:
            result = run_experiment(set_name, cfg, rows, retriever, judge, store, index, regions,
                                    force=force, conn=conn, answerer=answerer,
                                    generation=generation)
        except ResultExistsError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(code=1)
        finally:
            tracing.flush()
    m = result["metrics"]
    typer.echo(f"{_metrics_line(m)} | context tokens {m['context_tokens_mean']:.0f}")
    if "generation" in m:
        typer.echo(_generation_line(m["generation"]))


def _generation_line(g: dict) -> str:
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    return (f"faithfulness {f(g['faithfulness'])} | answer relevancy {f(g['answer_relevancy'])}"
            f" | citation accuracy {f(g['citation_accuracy'])} | refusal accuracy "
            f"{f(g['refusal_accuracy'])} (missed {g['missed_refusals']}, false "
            f"{g['false_refusals']}, gates {g['refusals_by_gate']})")


@eval_app.command("rescore")
def eval_rescore(
    results: list[Path] = typer.Argument(..., help="results/<set>/*.json files to re-score"),
    config: Path = typer.Option(Path("config.yaml"), help="Config naming the judge model and prompt"),
    label: bool = typer.Option(False, help="First judge any labels the runs lack (calls the LLM)"),
) -> None:
    """Re-score saved runs with the current metrics. No search; no LLM call unless --label,
    which first judges chunks the runs lack labels for (e.g. after a judge change)."""
    import json

    from securebot.eval.run import MissingLabelError, label_run, rescore
    from securebot.eval.validate_testset import load_rows
    from securebot.index import db

    cfg = load_config(config)
    with db.connect() as conn:
        judge, store, index, regions = _eval_parts(cfg, conn)
        if label:
            for path in results:
                dataset = json.loads(Path(path).read_text(encoding="utf-8"))["dataset"]
                label_run(path, judge, load_rows(dataset), index, cfg["eval"]["judge_workers"])
                typer.echo(f"{path}: labels complete")
        for path in results:
            try:
                m = rescore(path, judge, store, index, regions, conn=conn)["metrics"]
            except MissingLabelError as e:
                typer.echo(f"{path}: {e}; run again with --label", err=True)
                raise typer.Exit(code=1)
            typer.echo(f"{path}: {_metrics_line(m)}")


@eval_app.command("ann-check")
def eval_ann_check(
    set_name: str = typer.Option(..., "--set", help="Eval set: data/<set>.jsonl"),
    chunking: str = typer.Option("all", help="fixed | overlap | structure | hierarchical | all"),
    ef_search: list[int] = typer.Option(None, help="HNSW ef_search values (default: config)"),
    config: Path = typer.Option(Path("config.yaml"), help="Config file"),
) -> None:
    """Step 2b: compare HNSW with exact dense search (top-k overlap, rows, latency). No LLM.
    Writes results/<set>/s2b-ann-check.json. Needs sql/003_hnsw_index.sql."""
    import json

    from securebot.eval.ann_check import ann_check
    from securebot.eval.validate_testset import load_rows
    from securebot.index import db
    from securebot.index.embed import Embedder
    from securebot.retrieve.dense import query_plan
    from securebot.retrieve.pipeline import SEARCH_STRATEGY

    cfg = load_config(config)
    names = list(SEARCH_STRATEGY) if chunking == "all" else [chunking]
    model = cfg["models"]["embedding"]
    sweep = cfg["dense"]["ann_check"]
    settings = [{"ef_search": e} for e in (ef_search or sweep["ef_search"])]
    with db.connect() as conn:
        counts = db.count_embeddings(conn, model)
        chunks = {}
        for name in names:
            kind = SEARCH_STRATEGY[name]
            n, e = counts.get(kind, (0, 0))
            if n == 0 or e != n:
                typer.echo(f"{kind}: {e} of {n} chunks embedded; run `securebot index` first", err=True)
                raise typer.Exit(code=1)
            conn.execute("SET enable_seqscan = off")
            if "hnsw_" not in query_plan(conn, kind, model, "hnsw"):
                typer.echo(f"{kind}: no HNSW index; apply sql/003_hnsw_index.sql", err=True)
                raise typer.Exit(code=1)
            chunks[kind] = db.load_chunks(conn, kind)
        rows = load_rows(set_name)
        result = ann_check(conn, Embedder(cfg).embed_query, rows, chunks, model, settings,
                           cfg["candidates_per_list"], cfg)
        conn.rollback()  # read-only: nothing to keep
    out = Path("results") / set_name / "s2b-ann-check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": set_name, "model": model, **result}, indent=2) + "\n",
                   encoding="utf-8")
    typer.echo(f"{'strategy':11} {'setting':14} {'filter':12} {'overlap@k':>9} {'min':>5} "
               f"{'short':>5} {'exact ms':>8} {'hnsw ms':>8}")
    for g in result["summary"]:
        typer.echo(f"{g['strategy']:11} {g['setting']:14} {g['filter']:12} {g['overlap@k']:9.3f} "
                   f"{g['min_overlap@k']:5.2f} {g['short_results']:5} {g['exact_ms_mean']:8.1f} "
                   f"{g['hnsw_ms_mean']:8.1f}")
    typer.echo(f"saved {out}")


@eval_app.command("publish")
def eval_publish(
    results: list[Path] = typer.Argument(..., help="results/<set>/*.json files to publish"),
    force: bool = typer.Option(False, help="Publish again even if these scores are published"),
) -> None:
    """Show saved runs as LangFuse experiments on their dataset. No search, no LLM call.
    Publish after the stage's last rescore."""
    from langfuse import get_client

    from securebot.eval.langfuse_experiment import AlreadyPublishedError, publish_run
    from securebot.settings import load_env

    load_env()
    client = get_client()
    if not client.auth_check():
        typer.echo("LangFuse keys missing or rejected (see .env)", err=True)
        raise typer.Exit(code=1)
    failed = False
    for path in results:
        try:
            url = publish_run(client, path, force=force)
            typer.echo(f"{path}: published {url or '(no URL: project id not resolved)'}")
        except (AlreadyPublishedError, ValueError) as e:
            typer.echo(f"{path}: {e}", err=True)
            failed = True
    client.flush()
    if failed:
        raise typer.Exit(code=1)


@app.command()
def index(
    strategy: str = typer.Option("all", help="fixed | overlap | structure | hierarchical | all"),
    config: Path = typer.Option(Path("config.yaml"), help="Config file"),
    chunks: bool = typer.Option(True, help="Re-chunk the corpus first (--no-chunks: embed only)"),
    embed: bool = typer.Option(True, help="Embed the searchable chunks that have no embedding"),
) -> None:
    """Chunk every sheet with one or all strategies, save the chunks to Postgres, then embed
    the searchable chunks that have no embedding yet (local model, no API call)."""
    from securebot.chunking.base import DB_STRATEGIES, STRATEGIES

    cfg = load_config(config)
    names = list(STRATEGIES) if strategy == "all" else [strategy]
    if any(n not in STRATEGIES for n in names):
        raise typer.BadParameter(f"--strategy must be one of {STRATEGIES} or all")
    if chunks:
        _chunk(cfg, names)
    if embed:
        _embed(cfg, [k for n in names for k in DB_STRATEGIES[n]])


def _chunk(cfg: dict, names: list[str]) -> None:
    import statistics

    from securebot.chunking.base import DB_STRATEGIES, chunk_sheets, get_chunker
    from securebot.chunking.tokens import HFTokenCounter
    from securebot.index import db
    from securebot.ingest.manifest import sheet_paths
    from securebot.ingest.parser import parse_sheet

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


EMBED_SAVE_EVERY = 256  # chunks per commit, so an interrupted run keeps what it embedded


def _embed(cfg: dict, kinds: list[str]) -> None:
    from securebot.index import db
    from securebot.index.embed import Embedder

    embedder = Embedder(cfg)
    model = cfg["models"]["embedding"]
    with db.connect() as conn:
        for kind in [k for k in kinds if k in db.SEARCHABLE]:
            todo = db.chunks_missing_embeddings(conn, kind, model)
            cut = sum(c.token_count > embedder.max_tokens for c in todo) if todo else 0
            typer.echo(f"{kind:12} {len(todo):5} chunks to embed"
                       + (f" ({cut} longer than {embedder.max_tokens} tokens: the model reads "
                          f"only their start)" if cut else ""))
            for i in range(0, len(todo), EMBED_SAVE_EVERY):
                part = todo[i:i + EMBED_SAVE_EVERY]
                vecs = embedder.embed_passages([c.text for c in part])
                db.upsert_embeddings(conn, [c.chunk_id for c in part], vecs, model)
                conn.commit()
                typer.echo(f"{'':12} {min(i + EMBED_SAVE_EVERY, len(todo)):5} / {len(todo)}")
        for kind, (n, e) in db.count_embeddings(conn, model).items():
            typer.echo(f"{kind:12} {e:5} / {n} chunks embedded")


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


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question to answer"),
    show_sources: bool = typer.Option(False, "--sources", help="Also list the context chunks"),
    config: Path = typer.Option(Path("config.yaml"), help="Config file"),
) -> None:
    """Answer a question from the cheat sheets, streaming the reply (the /ask path)."""
    import sys

    from securebot import tracing
    from securebot.generate import Answerer
    from securebot.generate.sections import load_section_info
    from securebot.index import db
    from securebot.retrieve.pipeline import Retriever

    cfg = load_config(config)
    with db.connect() as conn:
        typer.echo("loading models and the index ...", err=True)
        answerer = Answerer(cfg, Retriever.from_db(cfg, conn), load_section_info(conn))
        with tracing.span("ask", question=question, tags=["cli"]) as s:
            for event in answerer.stream(question):
                if event["type"] == "sources":
                    typer.echo(f"searching with: {event['query_strings']}\n", err=True)
                elif event["type"] == "delta":
                    sys.stdout.write(event["text"])
                    sys.stdout.flush()
                else:
                    ans = event["answer"]
                    s.update(output=ans.text, refused=ans.refused)
    tracing.flush()
    typer.echo("\n\n--- checked answer ---")
    typer.echo(ans.text)
    if ans.refused:
        typer.echo(f"\n(refused by the {ans.refusal_gate} gate)")
    for c in ans.citations:
        typer.echo(f"[{c.n}] {c.sheet_title} › {c.section_heading}  {c.url}")
    if show_sources:
        typer.echo("\ncontext:")
        for n, c in enumerate(ans.context, 1):
            typer.echo(f"  [{n}] {c.chunk.chunk_id}")
    typer.echo(f"\ntimings (ms): {ans.timings_ms}")


@eval_app.command("report")
def eval_report(
    set_name: str = typer.Option("test", "--set", help="Eval set whose results/<set>/ runs to report"),
    readme: bool = typer.Option(False, help="Also copy the tables into README.md (between markers)"),
) -> None:
    """Results tables from saved runs (no search, no LLM) -> results/<set>/report.md."""
    from securebot.eval.report import build_report, write_readme

    text = build_report(set_name)
    out = Path("results") / set_name / "report.md"
    out.write_text(text, encoding="utf-8")
    typer.echo(f"wrote {out}")
    if readme:
        write_readme(text)
        typer.echo("updated README.md")
