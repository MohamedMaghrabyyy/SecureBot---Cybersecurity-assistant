"""slices.py: a relevant multi-section chunk credits only the sections whose own slice is
relevant; a one-section chunk credits its section by its own label."""

import pytest

from securebot.eval.relevance_judge import chunk_hash
from securebot.eval.slices import (MissingLabelError, credited_sections, section_slices,
                                   slices_to_judge)
from securebot.types import Chunk

# Sheet S text: rule 7 [0,20), rule 8 [20,40), rule 9 [40,60)
TEXT = "R7 limit resources. " "R8 read-only rootfs " "R9 scan images.     "
assert len(TEXT) == 60
SPANS = {"S": [("S#r7", 0, 20), ("S#r8", 20, 40), ("S#r9", 40, 60)]}


def chunk(cid, start, end, sections, text=None):
    return Chunk(chunk_id=cid, strategy="fixed", sheet_id="S", section_ids=sections,
                 start_char=start, end_char=end, token_count=1, has_code=False, prefix="",
                 text=TEXT[start:end] if text is None else text, parent_chunk_id=None)


WINDOW = chunk("w", 5, 45, ["S#r7", "S#r8"])  # end of r7, all of r8, 5 chars of r9
INSIDE = chunk("c", 20, 40, ["S#r8"])


def labels(**by_text):
    return {chunk_hash(t): v for t, v in by_text.items()}


def test_slices_follow_section_boundaries():
    assert section_slices(WINDOW, SPANS) == [
        ("S#r7", TEXT[5:20]), ("S#r8", TEXT[20:40]), ("S#r9", TEXT[40:45])]
    assert slices_to_judge(WINDOW, SPANS) == [TEXT[5:20], TEXT[20:40], TEXT[40:45]]


def test_one_section_chunk_needs_no_slices():
    assert section_slices(INSIDE, SPANS) == [("S#r8", INSIDE.text)]
    assert slices_to_judge(INSIDE, SPANS) == []


def test_blank_slices_are_dropped():
    c = chunk("b", 39, 50, ["S#r9"])             # r8's slice is its last char, a space
    assert section_slices(c, SPANS) == [("S#r9", c.text)]  # one real section: no slices
    assert slices_to_judge(c, SPANS) == []


def test_rider_is_not_credited_and_small_relevant_slice_is():
    # the window is relevant; only rule 8's slice is: rule 7 is a rider, not credited
    lab = labels(**{WINDOW.text: True, TEXT[5:20]: False, TEXT[20:40]: True, TEXT[40:45]: False})
    assert credited_sections(WINDOW, SPANS, lab) == {"S#r8"}
    # a relevant slice counts even below the 30% share (r9 holds 5 of 40 chars)
    lab[chunk_hash(TEXT[40:45])] = True
    assert credited_sections(WINDOW, SPANS, lab) == {"S#r8", "S#r9"}


def test_not_relevant_chunk_credits_nothing_and_needs_no_slice_labels():
    assert credited_sections(WINDOW, SPANS, labels(**{WINDOW.text: False})) == set()


def test_one_section_chunk_uses_its_own_label():
    assert credited_sections(INSIDE, SPANS, labels(**{INSIDE.text: True})) == {"S#r8"}


def test_missing_labels_raise():
    with pytest.raises(MissingLabelError):
        credited_sections(INSIDE, SPANS, {})
    with pytest.raises(MissingLabelError):  # chunk labelled, its slices not yet
        credited_sections(WINDOW, SPANS, labels(**{WINDOW.text: True}))


def test_a_multi_section_chunk_whose_text_is_not_its_span_is_refused():
    with pytest.raises(ValueError, match="not its span"):
        section_slices(chunk("z", 5, 45, ["S#r8"], text="short"), SPANS)
