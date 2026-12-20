#!/usr/bin/env python
"""E4 scoring: paired dialogue-bootstrap contrasts for the lookback ablation."""
import json, glob
from pathlib import Path
import numpy as np
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1])); RES = R / "results" / "belief_v2"
BOOT, SEED = 2000, 954100
MODELS = [("qwen7b", "Qwen2.5-7B-Instruct"), ("llama8b", "Llama-3.1-8B-Instruct"),
          ("mistral7b", "Mistral-7B-Instruct-v0.3")]
SPANS = ["mention", "same_turn", "other_turn", "random"]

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
        for f in sorted(glob.glob(str(RES / f"e4_lookback_{m}_L*_shard*.json"))): rec += json.load(open(f))
        need = ["untouched"] + [f"{s}|{c}" for s in ("answer_edge", "broad") for c in SPANS]
        rec = [r for r in rec if all(k in r for k in need)]
        if not rec: print(f"{lab}: no complete records"); continue
        d = np.array([r["dialogue"] for r in rec]); rng = np.random.default_rng(SEED)
        M = {k: {f: np.array([r[k][f] for r in rec], float) for f in
                 ("correct", "logp_gold", "rank_gold", "entropy", "pre_probe_correct", "presence_same", "request_same", "domain_same")}
             for k in need}
        print(f"\n=== {lab}  (n={len(rec)} instances, {len(set(d.tolist()))} dialogues) ===")
        print(f"{'condition':22s} {'answer acc':>11s} {'logp gold':>10s} {'rank':>6s} {'entropy':>8s} {'PRE probe':>10s} {'presence kept':>14s}")
        for k in need:
            print(f"{k:22s} {M[k]['correct'].mean():11.4f} {M[k]['logp_gold'].mean():10.3f} {M[k]['rank_gold'].mean():6.2f} "
                  f"{M[k]['entropy'].mean():8.4f} {M[k]['pre_probe_correct'].mean():10.4f} {M[k]['presence_same'].mean():14.4f}")
        res = {"model": m, "n": len(rec), "n_dialogues": len(set(d.tolist())), "cells": {k: {f: float(M[k][f].mean()) for f in M[k]} for k in need}}
        for scope in ("answer_edge", "broad"):
            print(f"  -- {scope}: mention block against untouched, and against each matched control --")
            for f, nm in [("correct", "answer accuracy"), ("logp_gold", "log p(gold)"), ("rank_gold", "gold rank")]:
                mm, lo, hi = boot(M[f"{scope}|mention"][f] - M["untouched"][f], d, rng)
                print(f"    {nm:16s} mention minus untouched  {mm:+.4f} [{lo:+.4f},{hi:+.4f}]")
                res.setdefault("vs_untouched", {}).setdefault(scope, {})[f] = [mm, lo, hi]
                for c in SPANS[1:]:
                    cm, clo, chi = boot((M[f"{scope}|mention"][f] - M["untouched"][f]) - (M[f"{scope}|{c}"][f] - M["untouched"][f]), d, rng)
                    star = "EXCLUDES 0" if clo > 0 or chi < 0 else "spans 0"
                    print(f"    {nm:16s} mention minus {c:11s} {cm:+.4f} [{clo:+.4f},{chi:+.4f}]  {star}")
                    res.setdefault("vs_control", {}).setdefault(scope, {}).setdefault(f, {})[c] = [cm, clo, chi]
        # rho_direct, paired per instance on the answer-accuracy drop
        num = np.abs(M["answer_edge|mention"]["correct"] - M["untouched"]["correct"]).mean()
        den = np.abs(M["broad|mention"]["correct"] - M["untouched"]["correct"]).mean()
        num_l = abs(float((M["answer_edge|mention"]["logp_gold"] - M["untouched"]["logp_gold"]).mean()))
        den_l = abs(float((M["broad|mention"]["logp_gold"] - M["untouched"]["logp_gold"]).mean()))
        a_acc = float((M["answer_edge|mention"]["correct"] - M["untouched"]["correct"]).mean())
        b_acc = float((M["broad|mention"]["correct"] - M["untouched"]["correct"]).mean())
        res["rho_direct"] = {"accuracy": abs(a_acc) / abs(b_acc) if b_acc else None,
                             "logp": num_l / den_l if den_l else None,
                             "answer_edge_delta_acc": a_acc, "broad_delta_acc": b_acc}
        print(f"  rho_direct (descriptive): accuracy {res['rho_direct']['accuracy']:.3f}, log-probability {res['rho_direct']['logp']:.3f}"
              f"   [answer-edge {a_acc:+.4f} against broad {b_acc:+.4f}]")
        out[m] = res
    json.dump(out, open(RES / "e4_summary.json", "w"), indent=1); print("\nwrote", RES / "e4_summary.json")

if __name__ == "__main__": main()
