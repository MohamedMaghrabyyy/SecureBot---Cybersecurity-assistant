"""Section labels and links for chunks: the "[n] Sheet › Section" label and the citation URL.

An overlap or fixed chunk can span several sections; its label and link use its *main*
section, the one holding the most of its characters (design.md §8, decided 2026-12-20).
"""

from dataclasses import dataclass

from securebot.types import Chunk


@dataclass(frozen=True)
class SectionInfo:
    section_id: str
    sheet_title: str
    heading: str
    path: str        # 'Password Storage Cheat Sheet › Argon2id'
    url: str         # sheet url + '#' + anchor
    start_char: int
    end_char: int


def load_section_info(conn) -> dict[str, SectionInfo]:
    rows = conn.execute(
        "SELECT s.section_id, sh.title, s.heading, s.path, sh.url, s.anchor, s.start_char,"
        " s.end_char FROM sections s JOIN sheets sh USING (sheet_id)").fetchall()
    return {sid: SectionInfo(sid, title, heading, path, f"{url}#{anchor}", start, end)
            for sid, title, heading, path, url, anchor, start, end in rows}


def main_section(chunk: Chunk, sections: dict[str, SectionInfo]) -> SectionInfo:
    """The chunk's section holding the most of its characters (first one on a tie)."""
    def share(sid: str) -> int:
        s = sections[sid]
        return min(chunk.end_char, s.end_char) - max(chunk.start_char, s.start_char)
    return sections[max(chunk.section_ids, key=share)]
