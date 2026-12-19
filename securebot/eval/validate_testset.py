"""Checks the frozen eval sets (design.md §9.1, build-spec.md §7 M1). Never edits them."""

import json
import re
from pathlib import Path

DATA_DIR = Path("data")
EXPECTED_ROWS = {"test": 50, "dev": 15}
EXPECTED_UNANSWERABLE = 11  # 8 test + 3 dev
TYPES = {"direct", "concept", "scenario", "cross_sheet", "exact_term", "lay_terminology",
         "unanswerable"}
KEYS = {"id", "type", "answerable", "question", "seed_sections", "seed_paths", "reference_answer"}


def role_of(set_name: str) -> str:
    """'dev_v2' -> 'dev'. Frozen sets change only by new files: <role>_v<N>.jsonl."""
    m = re.fullmatch(r"(test|dev)(?:_v(\d+))?", set_name)
    if not m:
        raise ValueError(f"unknown eval set {set_name!r}: expected test, dev or <test|dev>_v<N>")
    return m.group(1)


def latest_set(role: str, data_dir: Path = DATA_DIR) -> str:
    """The newest version of a set: 'dev' or the highest 'dev_vN' present."""
    versions = [(int(m.group(1)), p.stem) for p in Path(data_dir).glob(f"{role}_v*.jsonl")
                if (m := re.fullmatch(rf"{role}_v(\d+)", p.stem))]
    return max(versions)[1] if versions else role


def load_rows(name: str, data_dir: Path = DATA_DIR) -> list[dict]:
    with open(Path(data_dir) / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _check_row(r: dict, section_paths: dict[str, str]) -> list[str]:
    where = r.get("id", "?")
    if set(r) != KEYS:
        return [f"{where}: keys {sorted(set(r))} != {sorted(KEYS)}"]
    errors = []
    seeds, paths = r["seed_sections"], r["seed_paths"]
    if r["type"] not in TYPES:
        errors.append(f"{where}: unknown type {r['type']!r}")
    if (r["type"] == "unanswerable") == r["answerable"]:
        errors.append(f"{where}: type and answerable flag disagree")
    if not r["question"].strip():
        errors.append(f"{where}: empty question")
    if r["answerable"]:
        if not seeds:
            errors.append(f"{where}: answerable but no seed_sections")
        if not (r["reference_answer"] or "").strip():
            errors.append(f"{where}: answerable but no reference_answer")
    else:
        if seeds or paths:
            errors.append(f"{where}: unanswerable but has seeds")
        if r["reference_answer"] is not None:
            errors.append(f"{where}: unanswerable but reference_answer is not null")
    if len(seeds) != len(set(seeds)):
        errors.append(f"{where}: repeated seed")
    if len(paths) != len(seeds):
        errors.append(f"{where}: {len(seeds)} seed_sections but {len(paths)} seed_paths")
    for sid, path in zip(seeds, paths):
        if sid not in section_paths:
            errors.append(f"{where}: seed {sid} is not in the sections table")
        elif section_paths[sid] != path:
            errors.append(f"{where}: seed_path {path!r} != sections.path {section_paths[sid]!r}")
    return errors


def validate(sets: dict[str, list[dict]], section_paths: dict[str, str]) -> list[str]:
    """Return every problem found (empty list = valid). `sets` maps 'test'/'dev' to rows."""
    errors = []
    for name, expected in EXPECTED_ROWS.items():
        n = len(sets.get(name, []))
        if n != expected:
            errors.append(f"{name}: {n} rows, expected {expected}")
    all_rows = [r for rows in sets.values() for r in rows]
    ids = [r.get("id") for r in all_rows]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        errors.append(f"duplicate ids: {dupes}")
    unanswerable = sum(1 for r in all_rows if r.get("answerable") is False)
    if unanswerable != EXPECTED_UNANSWERABLE:
        errors.append(f"{unanswerable} unanswerable rows, expected {EXPECTED_UNANSWERABLE}")
    for r in all_rows:
        errors.extend(_check_row(r, section_paths))
    seeds = {name: {s for r in rows for s in r.get("seed_sections", [])}
             for name, rows in sets.items()}
    shared = sorted(seeds.get("test", set()) & seeds.get("dev", set()))
    if shared:
        errors.append(f"seeds shared between test and dev: {shared}")
    return errors


def section_paths_from_db(conn) -> dict[str, str]:
    return dict(conn.execute("SELECT section_id, path FROM sections").fetchall())
