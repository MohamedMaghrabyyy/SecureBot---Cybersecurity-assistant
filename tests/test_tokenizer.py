import pytest

from securebot.index.tokenizer import get_tokenizer, tokenize, tokenize_plain, tokenize_security


def test_security_keeps_hyphenated_terms_whole_and_emits_parts():
    assert tokenize_security("Set the X-Frame-Options header") == [
        "set", "x-frame-options", "x", "frame", "options", "header"]


def test_plain_splits_hyphenated_terms_into_parts_only():
    assert tokenize_plain("Set the X-Frame-Options header") == [
        "set", "x", "frame", "options", "header"]


def test_security_handles_dots_and_underscores():
    assert tokenize_security("Call bcrypt.hashpw() now.") == ["call", "bcrypt.hashpw", "bcrypt", "hashpw", "now"]
    assert tokenize_security("Use the __Host- prefix") == ["use", "__host-", "host", "prefix"]
    assert tokenize_security("GITHUB_TOKEN") == ["github_token", "github", "token"]


def test_question_written_as_separate_words_still_matches_the_parts():
    doc = set(tokenize_security("bcrypt.hashpw"))
    assert {"bcrypt", "hashpw"} <= doc
    assert set(tokenize_security("bcrypt hashpw")) <= doc


def test_sentence_dots_dashes_and_stopwords_are_dropped():
    assert tokenize_security("What is the - storage...") == ["storage"]
    assert tokenize_plain("How do I store passwords?") == ["store", "passwords"]


def test_lowercase_and_no_stemming():
    assert tokenize_plain("HttpOnly Cookies hashing") == ["httponly", "cookies", "hashing"]
    assert tokenize_security("HttpOnly Cookies hashing") == ["httponly", "cookies", "hashing"]


def test_get_tokenizer():
    assert tokenize("X-Frame", "security") == ["x-frame", "x", "frame"]
    with pytest.raises(ValueError):
        get_tokenizer("stemming")
