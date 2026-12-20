#!/usr/bin/env python
"""E5 scoring: paired dialogue-bootstrap contrasts for counterfactual value substitution."""
import json, glob
from pathlib import Path
import numpy as np
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1])); RES = R / "results" / "belief_v2"
BOOT, SEED = 2000, 954100
MODELS = [("qwen7b", "Qwen2.5-7B-Instruct"), ("llama8b", "Llama-3.1-8B-Instruct"),
          ("mistral7b", "Mistral-7B-Instruct-v0.3")]
CONDS = ["untouched", "patch", "patch_random", "patch_wrongspan", "patch_unrelated"]
RHO = {"qwen7b": .904, "mistral7b": .801, "llama8b": .680}

def boot(arr, dial, rng):
    uniq = np.array(sorted(set(dial.tolist()))); idx = {x: np.where(dial == x)[0] for x in uniq}
    bs = [arr[np.concatenate([idx[x] for x in uniq[rng.integers(0, len(uniq), len(uniq))]])].mean() for _ in range(BOOT)]
    return float(arr.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def main():
    global MODELS
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default=None, help="comma-separated checkpoints (default: the first three)")
    sel = ap.parse_args().models
    if sel: MODELS = [(m, dict(MODELS).get(m, m)) for m in sel.split(",")]
    out = {}
    for m, lab in MODELS:
        rec = []
        for f in sorted(glob.glob(str(RES / f"e5_substitution_{m}_L*_shard*.json"))): rec += json.load(open(f))
        rec = [r for r in rec if all(c in r for c in CONDS)]
        if not rec: print(f"{lab}: no complete records"); continue
        d = np.array([r["dialogue"] for r in rec]); rng = np.random.default_rng(SEED)
        F = ("logp_target", "logp_orig", "margin", "says_target", "says_orig",
             "presence_same", "request_same", "domain_same", "other_values_same")
        M = {c: {f: np.array([r[c][f] for r in rec], float) for f in F} for c in CONDS}
        print(f"\n=== {lab}  (n={len(rec)} instances, {len(set(d.tolist()))} dialogues) ===")
        print(f"{'condition':18s} {'logp v_b':>9s} {'logp v_a':>9s} {'margin':>8s} {'says v_b':>9s} {'says v_a':>9s} "
              f"{'presence':>9s} {'requests':>9s} {'domain':>7s} {'other values':>13s}")
        for c in CONDS:
            g = M[c]
            print(f"{c:18s} {g['logp_target'].mean():9.3f} {g['logp_orig'].mean():9.3f} {g['margin'].mean():8.3f} "
                  f"{g['says_target'].mean():9.3f} {g['says_orig'].mean():9.3f} {g['presence_same'].mean():9.4f} "
                  f"{g['request_same'].mean():9.4f} {g['domain_same'].mean():7.4f} {np.nanmean(g['other_values_same']):13.4f}")
        res = {"model": m, "n": len(rec), "n_dialogues": len(set(d.tolist())),
               "cells": {c: {f: float(np.nanmean(M[c][f])) for f in F} for c in CONDS}}
        print("  change from untouched:")
        for c in CONDS[1:]:
            for f, nm in [("logp_target", "log p(v_b)"), ("logp_orig", "log p(v_a)"), ("margin", "margin")]:
                mm, lo, hi = boot(M[c][f] - M["untouched"][f], d, rng)
                print(f"    {c:18s} {nm:12s} {mm:+.4f} [{lo:+.4f},{hi:+.4f}]")
                res.setdefault("vs_untouched", {}).setdefault(c, {})[f] = [mm, lo, hi]
        print("  PRIMARY: counterfactual patch minus each control, on the margin:")
        for c in ["patch_random", "patch_wrongspan", "patch_unrelated"]:
            mm, lo, hi = boot((M["patch"]["margin"] - M["untouched"]["margin"]) - (M[c]["margin"] - M["untouched"]["margin"]), d, rng)
            print(f"    patch minus {c:18s} {mm:+.4f} [{lo:+.4f},{hi:+.4f}]  {'EXCLUDES 0' if lo > 0 or hi < 0 else 'spans 0'}")
            res.setdefault("primary", {})[c] = [mm, lo, hi]
        for c in ["patch_random", "patch_wrongspan"]:
            mm, lo, hi = boot((M["patch"]["says_target"] - M["untouched"]["says_target"]) - (M[c]["says_target"] - M["untouched"]["says_target"]), d, rng)
            print(f"    adoption, patch minus {c:12s} {mm:+.4f} [{lo:+.4f},{hi:+.4f}]")
            res.setdefault("adoption_vs_control", {})[c] = [mm, lo, hi]
        out[m] = res
    print("\n=== descriptive: substitution strength against E4 rho_direct ===")
    print(f"{'model':22s} {'rho_direct':>11s} {'margin swing':>13s} {'adoption gain':>14s}")
    for m, lab in MODELS:
        if m not in out: continue
        sw = out[m]["vs_untouched"]["patch"]["margin"][0]
        ad = out[m]["cells"]["patch"]["says_target"] - out[m]["cells"]["untouched"]["says_target"]
        print(f"{lab:22s} {RHO.get(m, float('nan')):11.3f} {sw:13.3f} {ad:14.3f}")
    json.dump(out, open(RES / "e5_summary.json", "w"), indent=1); print("\nwrote", RES / "e5_summary.json")

if __name__ == "__main__": main()
