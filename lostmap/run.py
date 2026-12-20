"""Run the experiments of one paper section (``python -m lostmap run --section N``).

The experiment code of the paper lives in ``lostmap/paper/scripts`` and is executed as it was
for the paper. A run happens inside a *work directory*: the launcher copies the scripts there,
places the inputs each step needs, and executes the steps of the section in order. Everything a
run writes stays inside the work directory, and a step whose outputs already exist is skipped,
so an interrupted run can be resumed with the same command.

Each ``lostmap/paper/section<N>.py`` module defines

* ``STEPS``: a list of dictionaries with ``name``, ``script`` (path under ``paper/scripts``),
  ``smoke`` and ``full`` argument lists, ``needs`` and ``makes`` (paths relative to the work
  directory; ``makes_smoke``/``makes_full`` when the two modes write different files), optional
  ``env``, ``paper`` (what the step reproduces), ``modes`` (the modes the step belongs to) and
  ``optional`` (run only when named with ``--only``);
* ``INPUTS``: ``{path in the work directory: where it comes from}``;
* ``prepare(work, data, mode[, preset])``: places those inputs (see the module docstrings).

A step whose outputs exist is skipped before its inputs are checked, so a run can resume from
outputs even when the upstream files that produced them are no longer present.

``{model}`` in an argument is replaced by the preset's registry key.
"""
from __future__ import annotations

import importlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PAPER = Path(__file__).parent / "paper"
SECTIONS = (3, 4, 5, 6)


def sync_code(work: Path):
    """Copy the experiment scripts into the work directory (only files that changed)."""
    for part in ("scripts", "src"):
        for src in (PAPER / part).rglob("*"):
            if src.is_dir() or "__pycache__" in src.parts:
                continue
            dst = work / part / src.relative_to(PAPER / part)
            if not dst.exists() or dst.read_bytes() != src.read_bytes():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)


def section_module(section: int):
    if section not in SECTIONS:
        raise SystemExit(f"--section must be one of {SECTIONS}")
    return importlib.import_module(f"lostmap.paper.section{section}")


def run_section(section, preset="qwen7b", mode="smoke", work="outputs", data=None, only=None,
                force=False, dry_run=False):
    """Run (or list, with ``dry_run``) the steps of a section. Returns the status dictionary."""
    from . import registry

    if preset not in registry.models():
        raise SystemExit(f"unknown preset {preset!r}; choose from {sorted(registry.models())}")
    mod = section_module(section)
    work = Path(work).resolve()
    steps = [s for s in mod.STEPS if not only or s["name"] in only]
    in_mode = lambda s: mode in s.get("modes", ("smoke", "full"))
    wanted = lambda s: not s.get("optional") or (only and s["name"] in only)
    if dry_run:
        for s in steps:
            note = "" if in_mode(s) and wanted(s) else ("   [not in this mode]" if not in_mode(s) else "   [optional: run with --only]")
            print(f"{s['name']:28s} {s['script']} {' '.join(a.format(model=preset) for a in s.get(mode, []))}{note}")
        return {"section": section, "mode": mode, "steps": [s["name"] for s in steps]}
    work.mkdir(parents=True, exist_ok=True)
    sync_code(work)
    if "preset" in inspect.signature(mod.prepare).parameters:
        mod.prepare(work, data, mode, preset=preset)
    else:
        mod.prepare(work, data, mode)
    status = {"section": section, "preset": preset, "mode": mode, "steps": []}
    env = dict(os.environ, LWAM_DATA=str(work / "data"), PYTHONUNBUFFERED="1")
    package_root = str(Path(__file__).resolve().parents[1])          # experiment scripts import lostmap
    env["PYTHONPATH"] = os.pathsep.join(x for x in (package_root, os.environ.get("PYTHONPATH", "")) if x)
    path, _, _ = registry.resolve(preset)
    env["LOSTMAP_MODEL"] = preset
    env.setdefault(f"LOSTMAP_MODEL_PATH_{preset.upper()}", path if Path(path).exists() else "")
    for s in steps:
        entry = {"name": s["name"], "paper": s.get("paper", "")}
        if not in_mode(s) or not wanted(s):
            entry["state"] = "not in this mode" if not in_mode(s) else "optional, not requested"
            status["steps"].append(entry)
            continue
        made = [m.format(model=preset) for m in s.get(f"makes_{mode}", s.get("makes", []))]
        # --force reruns a step whose outputs exist; a sharded step (run_shards.py) still skips finished shards and a
        # script that refuses to overwrite stops, so a full rerun of those needs a new work directory
        if made and all((work / m).exists() for m in made) and not force:
            entry["state"] = "skipped (outputs exist)"
            status["steps"].append(entry)
            print(f"[{s['name']}] outputs exist, skipping")
            continue
        missing = [n.format(model=preset) for n in s.get("needs", []) if not (work / n.format(model=preset)).exists()]
        if missing:
            entry.update(state="blocked", missing=missing)
            status["steps"].append(entry)
            print(f"[{s['name']}] blocked, missing inputs: {missing}")
            if s.get("hint"):
                print(f"[{s['name']}] {str(s['hint']).format(model=preset)}")
            break
        args = [a.format(model=preset) for a in s.get(mode, [])]
        log = work / "logs" / f"section{section}" / f"{s['name']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{s['name']}] running: {s['script']} {' '.join(args)}")
        t0 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.call([sys.executable, str(work / "scripts" / s["script"]), *args],
                                 cwd=work, env={**env, **s.get("env", {})}, stdout=fh, stderr=subprocess.STDOUT)
        entry.update(state="done" if rc == 0 else f"failed (exit {rc})", seconds=round(time.time() - t0, 1),
                     log=str(log.relative_to(work)))
        status["steps"].append(entry)
        if rc != 0:
            print(f"[{s['name']}] failed, see {log}")
            break
    (work / f"run_section{section}_{preset}_{mode}.json").write_text(json.dumps(status, indent=1))
    return status
