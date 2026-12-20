#!/usr/bin/env python
"""Copy one file of the work directory to another name inside it (paths relative to the work directory).

Smoke runs use it to put a deliberately small output where the next step looks for the complete one, for example
five Base LM histories under the name of a full shard. A work directory that holds such files is a smoke
directory: keep paper-scale runs in a separate work directory.
usage: place_file.py SOURCE DESTINATION [SOURCE DESTINATION ...]
"""
import shutil, sys
from pathlib import Path

args = sys.argv[1:]
if not args or len(args) % 2: raise SystemExit("usage: place_file.py SOURCE DESTINATION [SOURCE DESTINATION ...]")
pairs = [(Path(args[i]), Path(args[i + 1])) for i in range(0, len(args), 2)]
for src, dst in pairs:
    if not src.exists(): raise SystemExit(f"missing {src}")
    if dst.exists(): raise SystemExit(f"REFUSING_OVERWRITE {dst}")
for src, dst in pairs:
    dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
    print(f"placed {src} -> {dst}")
