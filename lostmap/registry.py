"""Model registry: one table for every checkpoint the package knows (``configs/models.yaml``)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("LOSTMAP_CONFIGS", Path(__file__).resolve().parents[1] / "configs"))


@lru_cache(maxsize=None)
def _table():
    import yaml

    path = CONFIG_DIR / "models.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Install from a clone with `pip install -e .`, or point "
            "LOSTMAP_CONFIGS at the configs directory.")
    return yaml.safe_load(path.read_text())


class RegistryError(ValueError):
    """A model path or registry entry that cannot be used; the command line prints it as one line."""


def models():
    """{key: entry} for every checkpoint in the registry (the eight of the paper unless
    ``LOSTMAP_CONFIGS`` points at a copy with more entries)."""
    return _table()["models"]


def panel():
    """Keys of the five checkpoints averaged in Table 1."""
    return list(_table()["closed_loop_panel"])


def auxiliary():
    return _table()["auxiliary"]


def analysis_layers():
    """{key: analysis layer} of every registry model (Table 2; layer counted as in lostmap.lm)."""
    return {k: e["analysis_layer"] for k, e in models().items() if e.get("analysis_layer") is not None}


def key_of(model):
    """Registry key for a key, a Hub id or a Hugging Face cache folder of a registry model, else None."""
    table = models()
    if model in table:
        return model
    for key, entry in table.items():
        if entry["hub_id"] == model:
            return key
    hub_id, _ = _cache_snapshot(model)
    for key, entry in table.items():
        if hub_id and entry["hub_id"] == hub_id:
            return key
    return None


def _cache_snapshot(path):
    """(hub id, commit) when ``path`` is ``.../models--<org>--<name>/snapshots/<commit>``, else (None, None)."""
    parts = Path(str(path)).parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return parts[-3][len("models--"):].replace("--", "/"), parts[-1]
    return None, None


def check_local(path, key):
    """Refuse a local copy of the weights that is not the registry model ``key``, as far as can be told.

    A Hugging Face cache folder names its model, which must be the entry's Hub id. Any copy must have
    the entry's shape (number of layers and hidden size in ``config.json``; the text model's part for
    multimodal configs). A plain directory of another model with the same shape cannot be told apart
    here; the probes of Sections 5 and 6 additionally refuse weights other than those they were fit on.
    """
    entry = models()[key]
    hub_id, _ = _cache_snapshot(path)
    if hub_id and hub_id != entry["hub_id"]:
        raise RegistryError(f"{path} is a copy of {hub_id}, not of {entry['hub_id']} (registry model {key}). "
                         "Add a registry entry for this model instead (see LOSTMAP_CONFIGS).")
    cfg_path = Path(path) / "config.json"
    if not cfg_path.exists():
        raise RegistryError(f"{path} has no config.json; LOSTMAP_MODEL_PATH_{key.upper()} must be a model directory")
    import json

    cfg = json.loads(cfg_path.read_text())
    cfg = cfg.get("text_config") or cfg
    got = {"layers": cfg.get("num_hidden_layers"), "hidden_size": cfg.get("hidden_size")}
    want = {k: entry.get(k) for k in got}
    bad = {k: (got[k], want[k]) for k in got if want[k] is not None and got[k] != want[k]}
    if bad:
        detail = ", ".join(f"{k} {g} (registry: {w})" for k, (g, w) in bad.items())
        raise RegistryError(f"{path} does not match registry model {key} ({entry['name']}): {detail}. "
                         "Add a registry entry for this model instead (see LOSTMAP_CONFIGS).")


def resolve(model, revision=None):
    """Turn a registry key, a Hub id or a local directory into ``(path_or_id, revision, entry)``.

    A registry key uses the pinned revision unless ``revision`` is given. A local copy of the
    weights can be substituted with ``LOSTMAP_MODEL_PATH_<KEY>``; its shape must match the entry.
    A Hugging Face cache folder of a registry model resolves to that entry, with the folder's
    commit as its revision. Anything else is passed through unchanged and has no registry entry.
    """
    table = models()
    if model in table:
        entry = table[model]
        local = os.environ.get(f"LOSTMAP_MODEL_PATH_{model.upper()}")
        if local:
            check_local(local, model)
            return local, _cache_snapshot(local)[1], entry
        return entry["hub_id"], revision or entry["revision"], entry
    for entry in table.values():
        if entry["hub_id"] == model:
            return model, revision or entry["revision"], entry
    key = key_of(model)
    if key:
        check_local(model, key)
        return model, revision or _cache_snapshot(model)[1], table[key]
    return model, revision, None
