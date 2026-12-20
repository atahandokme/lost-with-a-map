#!/usr/bin/env python
"""Matched pairs: how often is the target slot repeated with both candidates? (Appendix C.2)

  repeated_key_check.py --models MODEL [MODEL ...] [--out FILE]

The binary outcomes of the matched-pair test read the parsed query, in which the last occurrence of a repeated key is
kept. This counts, per checkpoint and masking arm, the eligible queries (both dialogues of every pair) whose target slot is
written more than once, and those in which one occurrence states only the current candidate and another only the
superseded one (lostmap.binding.slot_occurrences and value_in, the binding test's reader). The paper: in the three arms
that enter the contrasts (unmasked, target mask, random-span mask) at most 2 of 428 queries per checkpoint.
Reads results/phase4/stale_source/p4_<model>_<ARM>_shard*.json (steps pairs_<arm>). No model call.
"""
import argparse, collections, glob, json
from pathlib import Path
from lostmap.binding import slot_occurrences, value_in

R = Path(__file__).resolve().parents[2]
ARMS = ("BASE", "TARGET_MASK", "RANDOM_MASK", "UNRELATED_MASK", "CURRENT_MASK"); CONTRAST = ARMS[:3]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--out", default=str(R / "results/phase4/REPEATED_KEY.json"))
    a = ap.parse_args(); res = {}
    for m in a.models:
        per = {}
        for arm in ARMS:
            c = collections.Counter()
            for f in sorted(glob.glob(str(R / f"results/phase4/stale_source/p4_{m}_{arm}_shard*.json"))):
                for p in json.load(open(f))["pairs"]:
                    for tw in ("stale", "current"):
                        t = p[tw]
                        if not t.get("eligible"): continue
                        occ = slot_occurrences(t["query_text"], p["slot"]); c["queries"] += 1; c["slot_repeated"] += len(occ) > 1
                        kinds = {(value_in(t["binding_value"], v), value_in(t["stale_value"], v)) for v in occ}
                        c["both_candidates"] += len(occ) > 1 and (True, False) in kinds and (False, True) in kinds
            if c: per[arm] = dict(c)
        if not per: print(f"{m}: no matched-pair outputs, skipped"); continue
        worst = max(((per[x]["both_candidates"], per[x]["queries"], x) for x in CONTRAST if x in per), default=None)
        res[m] = {"arms": per, "contrast_arms_max": worst and {"queries_with_both_candidates": worst[0], "queries": worst[1], "arm": worst[2]}}
        print(f"{m}: " + "  ".join(f"{x} {v['both_candidates']}/{v['queries']}" for x, v in per.items())
              + (f"  (contrast arms: at most {worst[0]} of {worst[1]})" if worst else "  (no contrast arm)"))
    if not res: raise SystemExit("no matched-pair outputs found: run the pairs_<arm> steps first")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1)); print("wrote", a.out)


if __name__ == "__main__":
    main()
