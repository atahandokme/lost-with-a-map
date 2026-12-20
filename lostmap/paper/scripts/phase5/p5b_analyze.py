#!/usr/bin/env python
"""Stage 5B analysis. READ-ONLY. Populations exactly as preregistered in PREREG_P5B_STALE_REPAIR.md.
usage (from the work directory): p5b_analyze.py [--dir DIR] [model ...]
  models default to llama8b qwen7b, the two checkpoints with 6,000 replay goals; DIR defaults to results/phase5/replay
  (the replay outputs of this work directory)."""
import glob, json, sys, collections
import numpy as np
SEED, NBOOT = 954100, 2000
ARMS = ["STALE_MASK", "CURRENT_MASK", "UNRELATED_MASK", "RANDOM_MASK"]
ARGV = sys.argv[1:]
B = ARGV.pop(ARGV.index("--dir") + 1) if "--dir" in ARGV else "results/phase5/replay"
if "--dir" in ARGV: ARGV.remove("--dir")


def load(m, a):
    o = {}
    for f in sorted(glob.glob(f"{B}/p5rep_{m}_{a}_shard*of*.json")):
        for e in json.load(open(f))["events"]:
            if e.get("eligible"):
                o[e["event_id"]] = e
    return o


def ci(v):
    x = np.asarray([z for z in v if z is not None], float)
    x = x[~np.isnan(x)]
    if not x.size:
        return None, (None, None), 0
    r = np.random.default_rng(SEED)
    d = x[r.integers(0, x.size, (NBOOT, x.size))].mean(1)
    return float(x.mean()), (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))), int(x.size)


def f(e, c, n):
    return "n/a" if e is None else f"{e:.3f} [{c[0]:.3f},{c[1]:.3f}]  n={n}"


for m in (ARGV or ("llama8b", "qwen7b")):
    base = load(m, "BASE")
    if not base:
        continue
    P = [k for k, v in base.items() if v["base_strict_stale"]]          # primary population
    C = [k for k, v in base.items() if v["base_conjunction"]]           # secondary population
    H = [k for k, v in base.items() if v["base_target_correct"] and not v["base_conjunction"]]
    print("\n" + "=" * 96)
    print(f"MODEL {m}   events={len(base)}   primary(strict stale)={len(P)}  "
          f"conjunction={len(C)}  base-correct={len(H)}")

    print(f"\n  PRIMARY  repair rate = P(current value correct under arm | BASE emitted stale)")
    for a in ARMS:
        d = load(m, a)
        k = [x for x in P if x in d]
        print(f"    {a:<16} {f(*ci([d[x]['target_correct'] for x in k]))}")
    print(f"    {'(BASE itself)':<16} {f(*ci([base[x]['target_correct'] for x in P]))}")

    print(f"\n  PRIMARY  repair/harm/unchanged contingency on the {len(P)} strict-stale events")
    for a in ARMS:
        d = load(m, a)
        k = [x for x in P if x in d]
        rep = sum(d[x]["target_correct"] for x in k)
        still = sum(d[x]["strict_stale"] for x in k)
        omit = sum(d[x]["slot_omitted"] and not d[x]["target_correct"] for x in k)
        othr = len(k) - rep - still - omit
        print(f"    {a:<16} repair={rep:<4} still-stale={still:<4} omitted={omit:<4} other={othr:<4} n={len(k)}")

    print(f"\n  HARM  P(becomes wrong under arm | BASE correct), n={len(H)}")
    for a in ARMS:
        d = load(m, a)
        k = [x for x in H if x in d]
        print(f"    {a:<16} {f(*ci([1 - d[x]['target_correct'] for x in k]))}")

    print(f"\n  SECONDARY  conjunction resolution = P(new only | BASE emitted old+new), n={len(C)}")
    for a in ARMS:
        d = load(m, a)
        k = [x for x in C if x in d]
        res = [int(d[x]["target_correct"] and not d[x]["stale_emitted"]) for x in k]
        print(f"    {a:<16} {f(*ci(res))}")

    print(f"\n  DIAGNOSTICS on the primary population (must not be repair-by-omission)")
    for a in ["BASE"] + ARMS:
        d = base if a == "BASE" else load(m, a)
        k = [x for x in P if x in d]
        g = lambda key: np.mean([d[x][key] for x in k if d[x][key] is not None]) if k else float("nan")
        print(f"    {a:<16} omitted={g('slot_omitted'):.3f} parse={g('parse_ok'):.3f} "
              f"domain={g('domain_ok'):.3f} other_preserved={g('other_preserved'):.3f} "
              f"db_equiv={g('db_equiv'):.3f}")

    print(f"\n  LOG-PROB MARGIN (current - stale), paired change vs BASE")
    for a in ARMS:
        d = load(m, a)
        for lab, pop in (("primary", P), ("base-correct", H)):
            k = [x for x in pop if x in d and d[x]["lp_margin"] is not None
                 and base[x]["lp_margin"] is not None]
            if k:
                print(f"    {a:<16} {lab:<13} {f(*ci([d[x]['lp_margin'] - base[x]['lp_margin'] for x in k]))}")
