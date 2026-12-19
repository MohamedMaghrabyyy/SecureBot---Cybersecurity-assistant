"""Secrets and connection settings from the environment or the git-ignored .env file."""

import os
import re
from pathlib import Path

ENV_FILE = Path(".env")


def load_env(path: Path = ENV_FILE) -> None:
    """Copy KEY=VALUE lines from .env into os.environ; variables already set win."""
    if not Path(path).exists():
        return
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
        if m and not line.lstrip().startswith("#"):
            value = m.group(2).strip("\"'")
            if value:
                os.environ.setdefault(m.group(1), value)


def database_url() -> str:
    load_env()
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set (see .env.example)")
    return url
