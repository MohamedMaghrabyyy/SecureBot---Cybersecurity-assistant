"""db.py tests. The upsert test needs the Docker Postgres and rolls back everything it writes."""

import psycopg
import pytest

from securebot.index import db
from securebot.types import ParsedSheet, Section


def sec(sid: str, level: int) -> Section:
    return Section(section_id=f"T_Sheet#{sid}", sheet_id="T_Sheet", level=level, heading=sid,
                   path=sid, anchor=sid, start_char=0, end_char=1)


def test_parent_ids_follow_levels_and_skip_missing_ones():
    s = [sec("t", 1), sec("a", 2), sec("a1", 3), sec("deep", 4), sec("b", 2), sec("b1", 4)]
    assert db.parent_ids(s) == [
        None, "T_Sheet#t", "T_Sheet#a", "T_Sheet#a1", "T_Sheet#t", "T_Sheet#b"]


@pytest.fixture
def conn():
    try:
        c = db.connect()
    except (psycopg.OperationalError, RuntimeError):
        pytest.skip("Postgres not reachable (docker compose up -d)")
    yield c
    c.rollback()
    c.close()


def sheet(sections: list[Section]) -> ParsedSheet:
    return ParsedSheet(sheet_id="T_Sheet", title="T", url="https://x/T_Sheet.html",
                       is_framework=False, text="x", sections=sections, blocks=[])


def test_upsert_is_idempotent_and_removes_stale_sections(conn):
    first = sheet([sec("t", 1), sec("a", 2), sec("old", 2)])
    db.upsert_sheets(conn, [first], "c1", {"T_Sheet": 10})
    db.upsert_sections(conn, [first])
    db.upsert_sections(conn, [first])  # second run changes nothing

    second = sheet([sec("t", 1), sec("a", 2), sec("a1", 3)])
    db.upsert_sheets(conn, [second], "c2", {"T_Sheet": 12})
    db.upsert_sections(conn, [second])

    rows = conn.execute(
        "SELECT section_id, parent_section_id FROM sections WHERE sheet_id = 'T_Sheet' "
        "ORDER BY section_id").fetchall()
    assert rows == [("T_Sheet#a", "T_Sheet#t"), ("T_Sheet#a1", "T_Sheet#a"), ("T_Sheet#t", None)]
    assert conn.execute(
        "SELECT commit_sha, word_count FROM sheets WHERE sheet_id = 'T_Sheet'").fetchone() == ("c2", 12)


def test_section_spans_cover_every_section_without_overlap(conn):
    spans = db.load_section_spans(conn)
    n = conn.execute("SELECT count(*) FROM sections").fetchone()[0]
    assert sum(len(v) for v in spans.values()) == n
    for rows in spans.values():                         # sorted by start: no overlaps
        for (_, _, end), (_, start, _) in zip(rows, rows[1:]):
            assert end <= start
