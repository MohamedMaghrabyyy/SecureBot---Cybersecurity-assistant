from securebot.ingest.slugs import slugify, unique_anchor


def test_slugify_spec_examples():
    # build-spec.md §4, headings from the pinned commit
    assert slugify("Argon2id") == "argon2id"
    assert slugify(r"RULE \#2: Set a user") == "rule-2-set-a-user"
    assert slugify("Minimize `GITHUB_TOKEN` permissions") == "minimize-github_token-permissions"
    assert slugify("4) Don’t run containers as root") == "4-dont-run-containers-as-root"


def test_slugify_keeps_link_text_and_drops_target():
    assert slugify("See [OWASP](https://owasp.org) docs") == "see-owasp-docs"


def test_unique_anchor_numbers_repeats():
    seen: dict[str, int] = {}
    assert [unique_anchor("pros", seen) for _ in range(3)] == ["pros", "pros_1", "pros_2"]
    assert unique_anchor("cons", seen) == "cons"
