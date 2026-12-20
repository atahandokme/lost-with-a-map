#!/usr/bin/env python
"""Turn order and the small world of a smoke run (Sections 3 and 4).

The probes read MultiWOZ turn records from ``$LWAM_DATA/bs1_belief_state/steps.jsonl`` and take the
row order of their label and feature arrays from ``feat/{split}_ids.json``.

  --check             full run: the ordered id lists must be present and cover exactly the turns of
                      steps.jsonl (they come from the dataset's manifests; the order matters).
  --train N --dev M   smoke run: keep N training and M development dialogues (an even stride over
                      the sorted dialogue ids; 20 test dialogues keep the label arrays non-empty), move the complete file to steps.full.jsonl, and write
                      the id lists for the kept turns in the frozen order when it is available,
                      otherwise in file order.

A smoke world is for checking that the pipeline runs. Its numbers are not the paper's.
"""
import argparse, collections, json, os
from pathlib import Path

DAT = Path(os.environ.get("LWAM_DATA", str(Path(__file__).resolve().parents[1] / "data"))) / "bs1_belief_state"
SPLITS = ("train", "dev", "test")


def read(path):
    return [json.loads(line) for line in open(path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--train", type=int, default=0)
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--test", type=int, default=20)
    a = ap.parse_args()
    feat = DAT / "feat"
    feat.mkdir(parents=True, exist_ok=True)
    if a.check:
        rows = read(DAT / "steps.jsonl")
        for s in SPLITS:
            ids = json.load(open(feat / f"{s}_ids.json"))
            have = {r["step_id"] for r in rows if r["split"] == s}
            assert len(ids) == len(set(ids)) and set(ids) == have, f"{s}: id list does not match steps.jsonl"
            print(f"{s}: {len(ids)} turns in frozen order")
        return
    assert a.train > 0 and a.dev > 0, "give --check, or --train N --dev M"
    full = DAT / "steps.full.jsonl"
    if not full.exists():
        os.replace(DAT / "steps.jsonl", full)
    rows = read(full)
    by = collections.defaultdict(set)
    for r in rows:
        by[r["split"]].add(r["dialogue"])
    keep = set()
    for split, n in (("train", a.train), ("dev", a.dev), ("test", a.test)):
        ds = sorted(by[split])
        stride = max(1, len(ds) // n)
        keep |= set(ds[::stride][:n])
    kept = [r for r in rows if r["dialogue"] in keep]
    with open(DAT / "steps.jsonl", "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    ids_kept = {r["step_id"] for r in kept}
    for s in SPLITS:
        frozen = feat / f"{s}_ids.full.json"
        if not frozen.exists() and (feat / f"{s}_ids.json").exists():
            os.replace(feat / f"{s}_ids.json", frozen)
        order = json.load(open(frozen)) if frozen.exists() else [r["step_id"] for r in rows if r["split"] == s]
        ids = [i for i in order if i in ids_kept]
        json.dump(ids, open(feat / f"{s}_ids.json", "w"))
        print(f"{s}: {len({r['dialogue'] for r in kept if r['split'] == s})} dialogues, {len(ids)} turns")
    print("SMOKE_WORLD_DONE")


if __name__ == "__main__":
    main()
