#!/usr/bin/env python
"""Section 5.3 analysis: does the frozen 5.2 diagnostic profile predict which ORACLE diagnostic intervention repairs
a natural error, WITHIN the same visible phenotype?

repaired   OMISSION: offending slot present AND its value denotes the gold current value
           EXTRA:    offending slot absent
           VALUE:    offending slot's value denotes the gold current value
exact      executable query == gold (goal domain);  db_eq  DB result == gold result (v2 canonical lookup)
collateral among gold slots OTHER than the offending one that were correct in NATIVE, fraction now missing/wrong
new_extra  unsupported slots in the arm that were not in NATIVE
Delta      repair(target profile) - repair(comparison profiles), goal-clustered bootstrap (2000 draws, seed 954100)
Resampling frame (Tables 24 and 25): one numpy default_rng(954100) per checkpoint, used in this order: for each profile
cell (Deployment, Structure, Binding, Ambiguous) a goal-clustered bootstrap of the repair rate over the cell's goals in the
order they first occur in the sorted forcing files, then Deployment minus Structure with the union of their goals,
sorted, resampled jointly. The dataset's manifests/slot_forcing_bootstrap.json records each cell's goal order and the
expected values. The pooled intervals of Section 5.2 and Appendix D.2 come from s53_strict.py.
usage: s53_analyze.py [pilot|full] [model ...]   (models given -> S53_SUMMARY_<mode>_<m1+m2..>.json; the
       default qwen7b+llama8b summary file is written only when no models are given)
"""
import collections, glob, json, sys
from pathlib import Path
import numpy as np

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "scripts/breakpoint")); import s53_run as S
SC = S.SC
MODE = sys.argv[1] if len(sys.argv) > 1 else "full"
MODELS = sys.argv[2:]


def says(a, b): return a is not None and (a == b or S.C.NT.says(str(a), str(b)))


def metrics(r, arm):
    x = r["arms"].get(arm)
    if not x or x.get("no_source") or x.get("unresolved"): return None
    ex, gold, s, nat = SC.normalize(x["exec"]), SC.normalize(r["gold"]), r["slot"], SC.normalize(r["arms"]["NATIVE"]["exec"])
    if r["phenotype"] == "OMISSION_ONLY": rep = int(s in ex and says(ex[s], gold[s]))
    elif r["phenotype"] == "EXTRA_ONLY": rep = int(s not in ex)
    else: rep = int(s in ex and s in gold and says(ex[s], gold[s]))      # value families; a dontcare reference has no current value
    okn = [k for k in gold if k != s and k in nat and says(nat[k], gold[k])]
    coll = (sum(1 for k in okn if not (k in ex and says(ex[k], gold[k]))) / len(okn)) if okn else None
    return {"rep": rep, "exact": SC.exact(x["qdom"], x["exec"], r["dom"], r["gold"]), "db": x["db_equiv"], "coll": coll,
            "new_extra": len([k for k in ex if k not in gold and k not in nat])}


def cboot(vals, groups, rng, n=2000):
    """goal-clustered bootstrap of the mean (vals list, groups list of goal ids)."""
    g = collections.defaultdict(list)
    for v, k in zip(vals, groups): g[k].append(v)
    keys = list(g); arr = [np.array(g[k], float) for k in keys]
    out = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, len(keys), len(keys)); cat = np.concatenate([arr[i] for i in idx]); out[b] = cat.mean()
    return float(np.mean(vals)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def dboot(a, ga, b, gb, rng, n=2000):
    """difference of means between two event groups, clustered by goal (goals resampled jointly)."""
    goals = sorted(set(ga) | set(gb))
    A = collections.defaultdict(list); Bm = collections.defaultdict(list)
    for v, k in zip(a, ga): A[k].append(v)
    for v, k in zip(b, gb): Bm[k].append(v)
    out = []
    for _ in range(n):
        idx = rng.integers(0, len(goals), len(goals)); sa, sb = [], []
        for i in idx: sa += A.get(goals[i], []); sb += Bm.get(goals[i], [])
        if sa and sb: out.append(np.mean(sa) - np.mean(sb))
    return float(np.mean(a) - np.mean(b)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    res = {}
    for m in (MODELS or ("qwen7b", "llama8b")):
        rows = [json.loads(l) for f in sorted(glob.glob(str(R / f"results/section53/{MODE}/{m}/s53_*.jsonl"))) for l in open(f)]
        rows = [r for r in rows if not (r["phenotype"] == "OMISSION_ONLY" and not SC.is_constraint(r["gold"][r["slot"]]))]      # an omitted dontcare slot is not an omission
        if not rows: continue
        rng = np.random.default_rng(954100); res[m] = {}
        print(f"\n==================== {m} ({MODE}, {len(rows)} events) ====================")
        for ph, arm, target, comp in (("OMISSION_ONLY", "FORCE_SLOT", ["DEPLOYMENT"], ["STRUCTURE"]),
                                      ("EXTRA_ONLY", "FORBID_SLOT", ["DEPLOYMENT"], ["STRUCTURE", "AMBIGUOUS"]),
                                      ("OTHER_VALUE_ONLY", "TARGET_SOURCE_SUPPRESS", ["BINDING"], ["STRUCTURE", "DEPLOYMENT"]),
                                      ("STALE_ONLY", "TARGET_SOURCE_SUPPRESS", ["BINDING"], ["STRUCTURE", "DEPLOYMENT"])):
            E = [r for r in rows if r["phenotype"] == ph]
            if not E: continue
            arms = ["NATIVE", arm] + (["RANDOM_SOURCE_CONTROL", "UNRELATED_SOURCE_CONTROL"] if "SOURCE" in arm else [])
            print(f"\n{ph}  (arm {arm}; oracle diagnostic intervention)")
            print(f"  {'profile':11s} {'n':>4s} " + " ".join(f"{a[:14]:>32s}" for a in arms[1:]) + f"  {'dExact':>7s} {'dDBeq':>7s} {'collat':>6s} {'newX':>5s}")
            tab = {}
            for prof in ("DEPLOYMENT", "STRUCTURE", "BINDING", "AMBIGUOUS"):
                P = [r for r in E if r["profile"] == prof]
                if not P: continue
                cells = []
                for a in arms[1:]:
                    ms = [(metrics(r, a), r["seed"]) for r in P]; ms = [(x, g) for x, g in ms if x]
                    if not ms: cells.append(f"{'n/a':>32s}"); continue
                    est, lo, hi = cboot([x["rep"] for x, _ in ms], [g for _, g in ms], rng)
                    ng = len({g for _, g in ms})
                    cells.append(f"{est:6.3f} [{lo:.3f},{hi:.3f}] n={len(ms):3d}/{ng:3d}g")
                    tab.setdefault(prof, {})[a] = {"rep": est, "lo": lo, "hi": hi, "n": len(ms), "n_goals": ng}
                mt = [(metrics(r, arm), metrics(r, "NATIVE")) for r in P]; mt = [(x, y) for x, y in mt if x and y]
                dex = np.mean([x["exact"] - y["exact"] for x, y in mt]) if mt else float("nan")
                ddb = np.mean([x["db"] - y["db"] for x, y in mt]) if mt else float("nan")
                co = [x["coll"] for x, y in mt if x["coll"] is not None]; nx = np.mean([x["new_extra"] for x, y in mt]) if mt else float("nan")
                tab.setdefault(prof, {})["delta"] = {"exact": float(dex), "db": float(ddb), "collateral": float(np.mean(co)) if co else None,
                                                     "new_extra": float(nx), "n": len(P)}
                print(f"  {prof:11s} {len(P):4d} " + " ".join(cells) + f"  {dex:+7.3f} {ddb:+7.3f} {np.mean(co) if co else float('nan'):6.3f} {nx:5.2f}")
            def rep_list(profs):
                xs = [(metrics(r, arm), r["seed"]) for r in E if r["profile"] in profs]; xs = [(x, g) for x, g in xs if x]
                return [x["rep"] for x, _ in xs], [g for _, g in xs]
            a, ga = rep_list(target); b, gb = rep_list(comp)
            if a and b:
                d, lo, hi = dboot(a, ga, b, gb, rng)
                print(f"  PROFILE EFFECT  repair[{'+'.join(target)}] - repair[{'+'.join(comp)}] = {d:+.3f} [{lo:+.3f},{hi:+.3f}]  (n {len(a)} vs {len(b)})")
                tab["profile_effect"] = {"target": target, "comparison": comp, "delta": d, "lo": lo, "hi": hi, "n": [len(a), len(b)]}
            if "SOURCE" in arm:
                for ctl in ("RANDOM_SOURCE_CONTROL", "UNRELATED_SOURCE_CONTROL"):
                    pr = [(metrics(r, arm), metrics(r, ctl), r["seed"]) for r in E]; pr = [(x, y, g) for x, y, g in pr if x and y]
                    if pr:
                        d, lo, hi = cboot([x["rep"] - y["rep"] for x, y, _ in pr], [g for *_, g in pr], rng)
                        print(f"  TARGET - {ctl[:9]} (paired, all profiles) = {d:+.3f} [{lo:+.3f},{hi:+.3f}] n={len(pr)}")
                        tab[f"target_minus_{ctl}"] = {"delta": d, "lo": lo, "hi": hi, "n": len(pr)}
                nos = sum(1 for r in E if r["arms"].get("TARGET_SOURCE_SUPPRESS", {}).get("no_source"))
                print(f"  (events whose wrong value has no visible historical mention: {nos}/{len(E)})")
            res[m][ph] = tab
    (R / ("results/section53/S53_SUMMARY_" + MODE + ("_" + "+".join(MODELS) if MODELS else "") + ".json")).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
