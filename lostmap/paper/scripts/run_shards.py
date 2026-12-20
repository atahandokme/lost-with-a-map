#!/usr/bin/env python
"""Run one experiment script once per shard, in order, skipping shards whose output already exists.

Paper-scale runs split their goals or dialogues into shards (every k-th item); the shard count is
part of some output names that later steps read, so it is kept as in the paper. Run the shards in
parallel on several cards by starting this script several times with disjoint --only lists.
usage: run_shards.py --script S --nshard K [--only 0 3 5] --out PATTERN -- ARGS (with {shard} and {nshard})
"""
import argparse, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--script", required=True); ap.add_argument("--nshard", type=int, required=True)
ap.add_argument("--only", type=int, nargs="*"); ap.add_argument("--out", required=True, help="output path of one shard, with {shard} and {nshard}")
ap.add_argument("args", nargs=argparse.REMAINDER)
a = ap.parse_args(); rest = a.args[1:] if a.args[:1] == ["--"] else a.args
here = Path(__file__).resolve().parent
for i in (a.only if a.only is not None else range(a.nshard)):
    out = Path(a.out.format(shard=i, nshard=a.nshard))
    if out.exists(): print(f"shard {i}: {out} exists, skipped", flush=True); continue
    cmd = [sys.executable, str(here / a.script)] + [x.format(shard=i, nshard=a.nshard) for x in rest]
    print(f"shard {i}/{a.nshard}: {' '.join(cmd[1:])}", flush=True)
    rc = subprocess.call(cmd)
    if rc: raise SystemExit(f"shard {i} failed (exit {rc})")
print("RUN_SHARDS_DONE", a.script, flush=True)
