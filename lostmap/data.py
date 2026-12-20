"""Load the companion dataset (Parquet configurations) from a local copy or from the Hub.

The dataset location is a local directory or a Hub dataset id. It is taken from the ``source``
argument, else from the ``LOSTMAP_DATASET`` environment variable. Pin a Hub revision with
``revision`` or ``LOSTMAP_DATASET_REVISION`` so that results stay tied to one version of the data.
"""
from __future__ import annotations

import os
from pathlib import Path

CONFIGS = {
    "binding_pairs": ("test", "dev"),
    "validity_pairs": ("test",),
    "sgd_updates": ("events",),
    "omission_profiles": ("diagnostics",),
}


def location(source=None):
    source = source or os.environ.get("LOSTMAP_DATASET")
    if not source:
        raise SystemExit(
            "No dataset location. Pass --data (a local directory with the Parquet files, or the "
            "dataset's Hub id) or set LOSTMAP_DATASET.")
    return source


def file(relative, source=None, revision=None) -> Path:
    """Path of one file of the dataset, downloading it from the Hub if needed."""
    source = location(source)
    if Path(source).is_dir():
        path = Path(source) / relative
        if not path.exists():
            raise FileNotFoundError(f"{relative} not found in {source}")
        return path
    from huggingface_hub import hf_hub_download

    revision = revision or os.environ.get("LOSTMAP_DATASET_REVISION")
    return Path(hf_hub_download(source, relative, repo_type="dataset", revision=revision))


def load(config, split=None, source=None, revision=None):
    """Rows of one configuration and split as a list of dictionaries."""
    import pyarrow.parquet as pq

    if config not in CONFIGS:
        raise ValueError(f"unknown configuration {config!r}; choose from {sorted(CONFIGS)}")
    split = split or CONFIGS[config][0]
    if split not in CONFIGS[config]:
        raise ValueError(f"{config} has splits {CONFIGS[config]}, not {split!r}")
    return pq.read_table(file(f"{config}/{split}.parquet", source, revision)).to_pylist()
