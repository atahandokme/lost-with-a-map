#!/usr/bin/env python
"""Section 4.3 analysis: per-tau event study of C_old, C_new, D, controls and behavior.

C_old(tau)  = z_BASE - z_MASK_OLD          (>0: old source supports v_old)
C_new(tau)  = z_MASK_NEW - z_BASE          (>0: new source supports v_new)
D(tau)      = C_new - C_old                (prefixes where both exist)
controls    : RAND/SAME/UNREL on the scale of their target (old: z_BASE - z_ctrl; new: z_ctrl - z_BASE)
behavior    : P(old preferred) = P(z > 0); current-acc = [z > 0] for tau < 0, [z < 0] for tau >= 0,
              under BASE, MASK_OLD, MASK_NEW
Intervals   : dialogue-clustered percentile bootstrap, 2000 draws, seed 954100.

usage: cd_analyze.py qwen7b llama8b [--stratum user_introduced|all]
"""
import argparse, collections, glob, json
from pathlib import Path
import numpy as np

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
OUT = R / "results" / "causal_dynamics_v1"
TAUS = (-3, -2, -1, 0, 1, 2, 3, 4)


def boot(vals, dlg, rng, n=2000):
    vals = np.asarray(vals, float)
    if len(vals) == 0: return (None, None, None)
    g = collections.defaultdict(list)
    for i, d in enumerate(dlg): g[d].append(i)
    idx = [np.array(v) for v in g.values()]
    k = len(idx); dr = np.empty(n)
    for b in range(n):
        dr[b] = vals[np.concatenate([idx[j] for j in rng.integers(0, k, k)])].mean()
    return float(vals.mean()), float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="+")
    ap.add_argument("--stratum", default="user_introduced")
    ap.add_argument("--variant", default="all_mentions", choices=["all_mentions", "anchor"]); a = ap.parse_args()
    sub, pfx = ("raw", "cd") if a.variant == "all_mentions" else ("anchor", "cda")
    res = {}
    for m in a.models:
        fs = sorted(glob.glob(str(OUT / sub / m / f"{pfx}_{m}_shard*of*.jsonl")))
        metas = sorted(glob.glob(str(OUT / sub / m / f"{pfx}_{m}_shard*of*.meta.json")))
        assert fs and len(fs) == len(metas) == json.load(open(metas[0]))["nshard"], f"{m}: incomplete shards"
        uni = {json.load(open(x))["universe_sha256"] for x in metas}; assert len(uni) == 1
        rows = [json.loads(l) for f in fs for l in open(f)]
        if a.stratum != "all": rows = [r for r in rows if r["stratum"] == a.stratum]
        rng = np.random.default_rng(954100)
        out = {}
        for tau in TAUS:
            T = [r for r in rows if r["tau"] == tau]
            if not T: continue
            z = lambda r, k: r["z"].get(k)
            def S(fn, keep=lambda r: True):
                sel = [(fn(r), r["dialogue_id"]) for r in T if keep(r)]
                sel = [(v, d) for v, d in sel if v is not None]
                return {"n": len(sel), **dict(zip(("mean", "lo", "hi"), boot([v for v, _ in sel], [d for _, d in sel], rng)))}
            has = lambda k: (lambda r: r["z"].get(k) is not None)
            post = tau >= 0
            acc = lambda k: (lambda r: (float((z(r, k) < 0) if post else (z(r, k) > 0)) if z(r, k) is not None else None))
            out[tau] = {
                "n": len(T), "n_dialogues": len({r["dialogue_id"] for r in T}),
                "z_base": S(lambda r: z(r, "BASE")),
                "C_old": S(lambda r: z(r, "BASE") - z(r, "MASK_OLD")),
                "C_new": S(lambda r: z(r, "MASK_NEW") - z(r, "BASE"), has("MASK_NEW")),
                "D": S(lambda r: (z(r, "MASK_NEW") - z(r, "BASE")) - (z(r, "BASE") - z(r, "MASK_OLD")), has("MASK_NEW")),
                "rand_old": S(lambda r: z(r, "BASE") - z(r, "RAND_OLD"), has("RAND_OLD")),
                "rand_new": S(lambda r: z(r, "RAND_NEW") - z(r, "BASE"), has("RAND_NEW")),
                "same_old": S(lambda r: z(r, "BASE") - z(r, "SAME_OLD"), has("SAME_OLD")),
                "same_new": S(lambda r: z(r, "SAME_NEW") - z(r, "BASE"), has("SAME_NEW")),
                "unrel_old": S(lambda r: z(r, "BASE") - z(r, "UNREL_OLD"), has("UNREL_OLD")),
                "p_old_pref_base": S(lambda r: float(z(r, "BASE") > 0)),
                "acc_base": S(acc("BASE")), "acc_mask_old": S(acc("MASK_OLD")),
                "acc_mask_new": S(acc("MASK_NEW"), has("MASK_NEW")),
            }
        res[m] = out
        f = lambda s: (f"{s['mean']:+6.2f} [{s['lo']:+.2f},{s['hi']:+.2f}]" if s["n"] and s["mean"] is not None else "        n/a        ")
        g = lambda s: (f"{s['mean']:.3f}" if s["n"] and s["mean"] is not None else " n/a ")
        print(f"\n=== {m}  {a.variant}  stratum={a.stratum}  (C in log-prob units; controls on the matched target's scale)")
        print(f"{'tau':>4s} {'n':>4s} {'z_BASE':>22s} {'C_old':>22s} {'C_new (n)':>28s} {'D':>22s} {'rand o/n':>13s} {'same o/n':>13s} {'unrel':>6s} {'acc B/-old/-new':>18s} {'P(old)':>6s}")
        for tau, o in out.items():
            print(f"{tau:+4d} {o['n']:4d} {f(o['z_base'])} {f(o['C_old'])} {f(o['C_new'])} ({o['C_new']['n']:3d}) {f(o['D'])} "
                  f"{o['rand_old']['mean'] or 0:+5.2f}/{(o['rand_new']['mean'] if o['rand_new']['n'] else 0):+5.2f} "
                  f"{o['same_old']['mean'] or 0:+5.2f}/{(o['same_new']['mean'] if o['same_new']['n'] else 0):+5.2f} "
                  f"{o['unrel_old']['mean'] if o['unrel_old']['n'] else float('nan'):+6.2f} "
                  f"{g(o['acc_base'])}/{g(o['acc_mask_old'])}/{g(o['acc_mask_new'])} {g(o['p_old_pref_base'])}")
    (OUT / f"CD_SUMMARY_{a.variant}_{a.stratum}_{'_'.join(a.models)}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
