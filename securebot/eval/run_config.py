"""Run configs: `configs/<name>.yaml` holds only what differs from config.yaml, plus a `run:`
block (build-spec.md §6). The loader deep-merges it onto config.yaml; the merged dict is what
a run records, so a later change to config.yaml never changes what an old run meant.

    run: {step: 1, mode: retrieval}   # design.md §9.3 step 0-7; retrieval | end_to_end
    chunking: fixed
    retriever: bm25
"""

import copy
import re
from pathlib import Path
from typing import Any

from securebot.config import DEFAULT_CONFIG_PATH, load_config

MODES = ("retrieval", "end_to_end")


def deep_merge(base: dict, overlay: dict) -> dict:
    """A copy of `base` with `overlay` on top; nested dicts merge, everything else replaces."""
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def run_name_for(path: Path | str, step: int) -> str:
    """'configs/s1-fixed-bm25.yaml' -> 's1-fixed-bm25'; a file without the prefix gets it."""
    stem = re.sub(r"^s\d+-", "", Path(path).stem)
    return f"s{step}-{stem}"


def load_run_config(path: Path | str, base_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    overlay = load_config(path)
    unknown = set(overlay) - set(load_config(base_path)) - {"run"}
    if unknown:  # a typo would otherwise be ignored silently
        raise ValueError(f"{path}: keys not in {base_path}: {sorted(unknown)}")
    run = overlay.get("run")
    if not isinstance(run, dict):
        raise ValueError(f"{path}: needs a run: {{step, mode}} block")
    step, mode = run.get("step"), run.get("mode")
    if not isinstance(step, int) or not 0 <= step <= 7:
        raise ValueError(f"{path}: run.step must be 0-7 (design.md §9.3), got {step!r}")
    if mode not in MODES:
        raise ValueError(f"{path}: run.mode must be one of {MODES}, got {mode!r}")
    cfg = deep_merge(load_config(base_path), overlay)
    cfg["run"]["name"] = run_name_for(path, step)
    return cfg
