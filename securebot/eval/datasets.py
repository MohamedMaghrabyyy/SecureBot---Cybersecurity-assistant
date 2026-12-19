"""Uploads a frozen eval set to LangFuse once (design.md §11 Experiments)."""

DATASET_PREFIX = "securebot"


class DatasetExistsError(RuntimeError):
    pass


def dataset_name(set_name: str) -> str:
    return f"{DATASET_PREFIX}-{set_name.replace('_', '-')}"  # 'securebot-test', 'securebot-dev-v2'


def dataset_exists(client, name: str) -> bool:
    from langfuse.api import NotFoundError

    try:
        client.get_dataset(name)
    except NotFoundError:
        return False
    return True


def upload_dataset(client, set_name: str, rows: list[dict], corpus_commit: str) -> str:
    """Create `securebot-<set>` with one item per row. Refuses if the dataset exists:
    frozen datasets are never changed; a new version gets a new name (securebot-test-v2)."""
    name = dataset_name(set_name)
    if dataset_exists(client, name):
        raise DatasetExistsError(f"LangFuse dataset {name!r} already exists; not overwriting")
    client.create_dataset(
        name=name,
        description=f"SecureBot {set_name} set (data/{set_name}.jsonl), frozen",
        metadata={"source": f"data/{set_name}.jsonl", "rows": len(rows),
                  "corpus_commit": corpus_commit},
    )
    for r in rows:
        client.create_dataset_item(
            dataset_name=name,
            id=f"{name}-{r['id']}",  # item ids are global in LangFuse, so prefix with the set
            input={"question": r["question"]},
            expected_output=r["reference_answer"],
            metadata={k: r[k] for k in ("id", "type", "answerable", "seed_sections")},
        )
    client.flush()
    return name
