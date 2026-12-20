"""Postgres access (schema in sql/001_schema.sql). Functions take an open connection;
the caller owns the transaction."""

import psycopg

from securebot.ingest.parser import parent_ids
from securebot.settings import database_url
from securebot.types import Chunk, ParsedSheet

__all__ = ["connect", "parent_ids", "upsert_sheets", "upsert_sections", "upsert_chunks",
           "load_chunks", "load_section_spans", "SEARCHABLE", "chunks_missing_embeddings",
           "upsert_embeddings", "count_embeddings"]

# Chunk kinds that are searched, so get embeddings; hierarchical parents are only context.
SEARCHABLE = ("fixed", "overlap", "structure", "hier_child")


def connect(autocommit: bool = False) -> psycopg.Connection:
    conn = psycopg.connect(database_url(), autocommit=autocommit)
    from pgvector.psycopg import register_vector
    register_vector(conn)  # numpy arrays <-> the VECTOR column type
    return conn


def upsert_sheets(conn: psycopg.Connection, sheets: list[ParsedSheet], commit: str,
                  word_counts: dict[str, int]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO sheets (sheet_id, title, url, commit_sha, word_count, is_framework)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (sheet_id) DO UPDATE SET
              title = EXCLUDED.title, url = EXCLUDED.url, commit_sha = EXCLUDED.commit_sha,
              word_count = EXCLUDED.word_count, is_framework = EXCLUDED.is_framework
            """,
            [(s.sheet_id, s.title, s.url, commit, word_counts.get(s.sheet_id), s.is_framework)
             for s in sheets],
        )


def upsert_sections(conn: psycopg.Connection, sheets: list[ParsedSheet]) -> None:
    """Write every section of these sheets and delete their sections that no longer exist."""
    rows = []
    for sheet in sheets:
        for s, parent in zip(sheet.sections, parent_ids(sheet.sections)):
            rows.append((s.section_id, s.sheet_id, parent, s.level, s.heading, s.path,
                         s.anchor, s.start_char, s.end_char))
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM sections WHERE sheet_id = ANY(%s) AND NOT section_id = ANY(%s)",
            ([s.sheet_id for s in sheets], [r[0] for r in rows]),
        )
        # rows are in document order, so a parent is always written before its children
        cur.executemany(
            """
            INSERT INTO sections (section_id, sheet_id, parent_section_id, level, heading, path,
                                  anchor, start_char, end_char)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (section_id) DO UPDATE SET
              sheet_id = EXCLUDED.sheet_id, parent_section_id = EXCLUDED.parent_section_id,
              level = EXCLUDED.level, heading = EXCLUDED.heading, path = EXCLUDED.path,
              anchor = EXCLUDED.anchor, start_char = EXCLUDED.start_char,
              end_char = EXCLUDED.end_char
            """,
            rows,
        )


def upsert_chunks(conn: psycopg.Connection, chunks: list[Chunk], strategies: list[str]) -> dict:
    """Replace the chunks of `strategies` with `chunks`.

    Chunk IDs are deterministic, so unchanged chunks keep their rows and embeddings. A chunk
    whose text changed loses its embeddings (they would be stale); vanished chunks are deleted.
    """
    new = {c.chunk_id: c for c in chunks}
    with conn.cursor() as cur:
        cur.execute("SELECT chunk_id, text FROM chunks WHERE strategy = ANY(%s)", (strategies,))
        old = dict(cur.fetchall())
        stale = [cid for cid in old if cid not in new or old[cid] != new[cid].text]
        if stale:
            cur.execute("DELETE FROM chunk_embeddings WHERE chunk_id = ANY(%s)", (stale,))
        gone = [cid for cid in old if cid not in new]
        if gone:
            cur.execute("DELETE FROM chunks WHERE chunk_id = ANY(%s)", (gone,))
        cur.executemany(
            """
            INSERT INTO chunks (chunk_id, strategy, sheet_id, section_ids, parent_chunk_id,
                                start_char, end_char, token_count, has_code, prefix, text)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (chunk_id) DO UPDATE SET
              strategy = EXCLUDED.strategy, sheet_id = EXCLUDED.sheet_id,
              section_ids = EXCLUDED.section_ids, parent_chunk_id = EXCLUDED.parent_chunk_id,
              start_char = EXCLUDED.start_char, end_char = EXCLUDED.end_char,
              token_count = EXCLUDED.token_count, has_code = EXCLUDED.has_code,
              prefix = EXCLUDED.prefix, text = EXCLUDED.text
            """,
            [(c.chunk_id, c.strategy, c.sheet_id, c.section_ids, c.parent_chunk_id, c.start_char,
              c.end_char, c.token_count, c.has_code, c.prefix, c.text) for c in chunks],
        )
    return {"written": len(chunks), "deleted": len(gone), "embeddings_dropped": len(stale)}


def load_chunks(conn: psycopg.Connection, strategy: str) -> list[Chunk]:
    """All chunks of one DB strategy ('fixed', 'structure', 'hier_child', ...), in ID order."""
    rows = conn.execute(
        """
        SELECT chunk_id, strategy, sheet_id, section_ids, start_char, end_char, token_count,
               has_code, prefix, text, parent_chunk_id
        FROM chunks WHERE strategy = %s ORDER BY chunk_id
        """,
        (strategy,),
    ).fetchall()
    return [Chunk(*r) for r in rows]


def load_section_spans(conn: psycopg.Connection) -> dict[str, list[tuple[str, int, int]]]:
    """sheet_id -> [(section_id, start_char, end_char)] for every section (spans never overlap)."""
    spans: dict[str, list[tuple[str, int, int]]] = {}
    for sheet_id, sid, start, end in conn.execute(
            "SELECT sheet_id, section_id, start_char, end_char FROM sections"
            " ORDER BY sheet_id, start_char"):
        spans.setdefault(sheet_id, []).append((sid, start, end))
    return spans


def chunks_missing_embeddings(conn: psycopg.Connection, strategy: str, model: str,
                              with_prefix: bool = False) -> list[Chunk]:
    """Chunks of one searchable strategy that have no embedding for this model yet."""
    if strategy not in SEARCHABLE:
        raise ValueError(f"{strategy!r} is not searchable, so it gets no embeddings")
    rows = conn.execute(
        """
        SELECT c.chunk_id, c.strategy, c.sheet_id, c.section_ids, c.start_char, c.end_char,
               c.token_count, c.has_code, c.prefix, c.text, c.parent_chunk_id
        FROM chunks c
        WHERE c.strategy = %s AND NOT EXISTS (
          SELECT 1 FROM chunk_embeddings e
          WHERE e.chunk_id = c.chunk_id AND e.model = %s AND e.with_prefix = %s)
        ORDER BY c.chunk_id
        """,
        (strategy, model, with_prefix),
    ).fetchall()
    return [Chunk(*r) for r in rows]


def upsert_embeddings(conn: psycopg.Connection, chunk_ids: list[str], vectors, model: str,
                      with_prefix: bool = False) -> None:
    """Store one vector per chunk (replacing an older one for the same model and flag)."""
    if len(chunk_ids) != len(vectors):
        raise ValueError("one vector per chunk ID")
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunk_embeddings (chunk_id, model, with_prefix, embedding)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (chunk_id, model, with_prefix) DO UPDATE SET embedding = EXCLUDED.embedding
            """,
            [(cid, model, with_prefix, v) for cid, v in zip(chunk_ids, vectors)],
        )


def count_embeddings(conn: psycopg.Connection, model: str, with_prefix: bool = False) -> dict:
    """Searchable chunks and their embeddings per strategy: {strategy: (chunks, embedded)}."""
    rows = conn.execute(
        """
        SELECT c.strategy, count(*), count(e.chunk_id)
        FROM chunks c LEFT JOIN chunk_embeddings e
          ON e.chunk_id = c.chunk_id AND e.model = %s AND e.with_prefix = %s
        WHERE c.strategy = ANY(%s)
        GROUP BY c.strategy ORDER BY c.strategy
        """,
        (model, with_prefix, list(SEARCHABLE)),
    ).fetchall()
    return {s: (n, e) for s, n, e in rows}


def load_seed_regions(conn: psycopg.Connection) -> dict[str, tuple[str, int, int]]:
    """section_id -> (sheet_id, start, end) of the text a seed section stands for: its own
    span, or, for a heading-only section (own span no longer than its heading line) with
    subsections, its span through the end of its last descendant (eval/ranking_metrics.py)."""
    rows = conn.execute(
        "SELECT section_id, sheet_id, parent_section_id, level, length(heading),"
        " start_char, end_char FROM sections").fetchall()
    children: dict[str, list[str]] = {}
    for sid, _, parent, *_ in rows:
        if parent:
            children.setdefault(parent, []).append(sid)
    span = {r[0]: (r[1], r[5], r[6]) for r in rows}

    def last_end(sid: str) -> int:
        return max([span[sid][2], *(last_end(k) for k in children.get(sid, []))])

    out = {}
    for sid, sheet, _, level, heading_len, start, end in rows:
        heading_only = end - start <= heading_len + level + 6 and sid in children
        out[sid] = (sheet, start, last_end(sid) if heading_only else end)
    return out
