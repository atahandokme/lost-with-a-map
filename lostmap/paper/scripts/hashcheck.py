#!/usr/bin/env python
"""Check rebuilt inputs against the SHA-256 of the files used for the paper.

  hashcheck.py FILE SHA256 [FILE SHA256 ...]

Fails on the first mismatch unless LOSTMAP_ALLOW_HASH_MISMATCH=1 (then the run continues with your
own data, and its numbers are not the paper's).
"""
import hashlib, os, sys
from pathlib import Path

args = sys.argv[1:]
if not args or len(args) % 2:
    raise SystemExit("usage: hashcheck.py FILE SHA256 [FILE SHA256 ...]")
bad = []
for f, want in zip(args[0::2], args[1::2]):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    got = h.hexdigest()
    print(f"{'ok      ' if got == want else 'MISMATCH'} {f} {got}", flush=True)
    if got != want:
        bad.append(f)
if bad and not os.environ.get("LOSTMAP_ALLOW_HASH_MISMATCH"):
    raise SystemExit(f"{len(bad)} file(s) differ from the paper's inputs: {bad}. Check the upstream copies, "
                     "or set LOSTMAP_ALLOW_HASH_MISMATCH=1 to continue with your own data.")
print("HASHCHECK_DONE")
