#!/usr/bin/env python
"""Structural readouts (Section 3.2, Figure 2a, Tables 7 and 8) for one checkpoint.

Runs the frozen decoder fits of v2_e1_anatomy.py that the paper reports, skipping fits whose
output exists, then writes results/belief_v2/structural_{model}.json:

  rank32   supervised (ZB), PCA, shuffled-label (ZBSHUF) and full-dimensional (FULL) micro-F1 for
           slot presence, requests and domains, plus the mean, min and max of the eight random
           rank-32 subspaces (R_954201 to R_954208)                                      (Table 7)
  sweep    per rank r in 1, 2, 4, ..., 256: the three projections and the advantage of the
           supervised one over the better control; supervised slot F1 as a share of FULL (Table 8)

Table 8 prints the smallest advantage over the eight checkpoints; take the minimum over the
checkpoints' files. Scores are on the development split that selected each decoder's weight decay.

  v2_e1_sweep.py --model qwen7b --layer 20           every fit of the paper (44 fits)
  v2_e1_sweep.py --model qwen7b --layer 20 --smoke   FULL and rank 32 with one random subspace
"""
import argparse, json, sys
import importlib.util as iu
from pathlib import Path

HERE = Path(__file__).resolve().parent
RANKS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
RANDOM = tuple(f"R_{s}" for s in range(954201, 954209))
KEYS = {"slot_presence": "slot_presence_f1", "requests": "request_f1", "domains": "domain_f1"}


def load_anatomy():
    s = iu.spec_from_file_location("v2_e1_anatomy", HERE / "v2_e1_anatomy.py")
    m = iu.module_from_spec(s); sys.modules["v2_e1_anatomy"] = m; s.loader.exec_module(m); return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    E1 = load_anatomy(); E1.MODEL = a.model
    if a.smoke:
        fits = [("FULL", 0), ("ZB", 32), ("PCA", 32), ("ZBSHUF", 32), (RANDOM[0], 32)]
    else:
        fits = [("FULL", 0)] + [(arm, r) for r in RANKS for arm in ("ZB", "PCA", "ZBSHUF")] + [(x, 32) for x in RANDOM]
    out = lambda arm, r: E1.OUT / f"e1_{a.model}_{arm}_r{r}_L{a.layer}.json"
    for arm, r in fits:
        if out(arm, r).exists():
            print(f"{arm} r{r}: output exists, skipped", flush=True); continue
        E1.fit(arm, r, a.layer, 0)
    dev = lambda arm, r: json.load(open(out(arm, r)))["dev"] if out(arm, r).exists() else None
    full = dev("FULL", 0)
    res = {"model": a.model, "layer": a.layer, "smoke": a.smoke, "rank32": {}, "sweep": {}}
    for name, k in KEYS.items():
        row = {arm: dev(arm, 32)[k] for arm in ("ZB", "PCA", "ZBSHUF") if dev(arm, 32)}
        row["FULL"] = full[k]
        rnd = [dev(x, 32)[k] for x in RANDOM if dev(x, 32)]
        if rnd: row["random"] = {"mean": sum(rnd) / len(rnd), "min": min(rnd), "max": max(rnd), "n": len(rnd)}
        res["rank32"][name] = row
        res["sweep"][name] = {}
        for r in RANKS:
            d = {arm: dev(arm, r)[k] for arm in ("ZB", "PCA", "ZBSHUF") if dev(arm, r)}
            if len(d) == 3:
                d["advantage"] = d["ZB"] - max(d["PCA"], d["ZBSHUF"])
                if name == "slot_presence": d["share_of_full"] = d["ZB"] / full[k] if full[k] else None
                res["sweep"][name][str(r)] = d
    p = E1.OUT / f"structural_{a.model}.json"
    p.write_text(json.dumps(res, indent=1)); print("E1_SWEEP_DONE", p, flush=True)


if __name__ == "__main__":
    main()
