"""Path configuration. All data roots come from environment variables."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PathValidationError(RuntimeError):
    pass


def local_data_root() -> Path:
    return Path(os.environ.get("LWAM_DATA", str(PROJECT_ROOT / "data")))


def aux_code_root() -> Path:
    root = os.environ.get("AUX_CODE_ROOT")
    if not root:                         # only the research-only omni-model extraction uses it; no release step does
        raise RuntimeError("AUX_CODE_ROOT is not set: this research-only stage is not part of the release")
    return Path(root)


def assert_output_path(path: Path) -> Path:
    """Refuse to write outside the repository or the data root."""
    resolved = Path(path).resolve()
    allowed = (PROJECT_ROOT, local_data_root().resolve())
    if not any(resolved == a or a in resolved.parents for a in allowed):
        raise PathValidationError(f"refusing to write {path}: outputs must resolve under one of {allowed}")
    return resolved
