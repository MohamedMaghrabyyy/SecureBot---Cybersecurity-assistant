"""Postgres access (schema in sql/001_schema.sql). Functions take an open connection;
the caller owns the transaction."""

import psycopg

from securebot.settings import database_url
from securebot.types import ParsedSheet, Section


def connect() -> psycopg.Connection:
    return psycopg.connect(database_url())


def parent_ids(sections: list[Section]) -> list[str | None]:
    """For each section (in document order), the nearest earlier section with a lower level."""
    stack: list[Section] = []
    parents = []
    for s in sections:
        while stack and stack[-1].level >= s.level:
            stack.pop()
        parents.append(stack[-1].section_id if stack else None)
        stack.append(s)
    return parents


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
