#!/usr/bin/env python
"""Run one experiment script over a fixed shard partition, one shard after another.

  shards.py --nshard N --shards 0,1,2 [--skip-if-exists PATH] -- SCRIPT [ARGS ...]

runs ``SCRIPT ARGS --shard i --nshard N`` for each listed i. A shard whose output already exists
(``PATH`` with ``@SHARD@`` replaced by i) is skipped, so an interrupted run resumes where it stopped.
The partition matters for some experiments: the blocking and substitution controls draw their
spans from one random stream per shard, so the paper's numbers are reproduced exactly only with
the paper's ``--nshard``.
"""
import argparse, subprocess, sys
from pathlib import Path


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: shards.py --nshard N --shards LIST [--skip-if-exists PATH] -- SCRIPT [ARGS]")
    cut = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--nshard", type=int, required=True)
    ap.add_argument("--shards", required=True, help="comma-separated shard indices")
    ap.add_argument("--skip-if-exists", default=None)
    a = ap.parse_args(argv[:cut])
    script, rest = argv[cut + 1], argv[cut + 2:]
    for i in (int(x) for x in a.shards.split(",")):
        if a.skip_if_exists and Path(a.skip_if_exists.replace("@SHARD@", str(i))).exists():
            print(f"shard {i} of {a.nshard}: output exists, skipped", flush=True)
            continue
        cmd = [sys.executable, script, *rest, "--shard", str(i), "--nshard", str(a.nshard)]
        print("running:", " ".join(cmd[1:]), flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            raise SystemExit(f"shard {i} of {a.nshard} failed (exit {rc})")
    print("SHARDS_DONE", flush=True)


if __name__ == "__main__":
    main()
