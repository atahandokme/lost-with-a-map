#!/usr/bin/env python
"""Table 35: controller rescue by omission profile, with goal-clustered intervals.

Reads results/breakpoint_v2/RESCUE_<model>_per_event.json (omission_rescue.py) and EVENTS_<model>.jsonl for the
models given, in the given order (the paper: qwen7b llama8b mistral7b olmo7b olmo32b qwen72b llama70b; the pooled
intervals depend on the order). Omissions whose reference value is dontcare are not omissions and are dropped.
Population: the profile step writes one row per missing slot of every omission-only turn (2,871 rows over the seven
checkpoints of the paper). ``eligible`` keeps the rows whose reference value is a real constraint; a reference value
of dontcare states no preference and is not an omission under the corrected scorer (1,630 rows dropped, 1,241 kept:
192 Structure, 348 Ambiguous, 66 Binding, 635 Deployment). Only Binding and Deployment enter Table 35.

Bootstrap order (frozen in the dataset, manifests/table35_bootstrap.json): checkpoints in the order given; within a
checkpoint, goals in increasing numeric order; for the shared-goal interval, goal ids sorted as strings.
Per model and pooled: Binding and Deployment rescue with a goal-clustered bootstrap (2,000 draws, seed 954100;
a draw resamples goals and keeps all of a goal's omissions together), the omission-level interval for comparison,
and Deployment minus Binding (per model; pooled with goals resampled within checkpoints, and with each shared goal
resampled once).
usage: rescue_summary.py MODEL [MODEL ...] [--eligibility strict] [--out results/breakpoint_v2/RESCUE_SUMMARY.json]
"""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "scripts")); import scorer as SC
NB, SEED = 2000, 954100
pct = lambda b: [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
key = lambda e: (e["seed"], e["t"], e["slot"])
cell = lambda Y, gen: Y[gen.integers(0, len(Y), (NB, len(Y)))].sum(1)


def eligible(events, rescue, strict=False):
    """Rescue rows of the omissions whose reference value is a real constraint (dontcare rows are not omissions).
    ``strict``: the sensitivity of Appendix D.2, keeping only turns whose stated draft values all equal the reference
    after the exact scorer's normalization."""
    assert [key(a) + (a["profile"],) for a in events] == [key(b) + (b["profile"],) for b in rescue], "rescue rows do not follow EVENTS"
    exact = lambda e: all(SC.normalize(e["gold"]).get(k) == v for k, v in SC.normalize(e["emitted_vals"] or {}).items())
    return [p for e, p in zip(events, rescue) if SC.is_constraint(e["gold"][e["slot"]]) and (not strict or exact(e))]


def table35(rows):
    """Table 35 from eligible rows: {model: [{seed, profile (upper case), rescued}, ...]} in checkpoint order."""
    models = list(rows); res = {}; allr = {}
    g = {p: np.random.default_rng(SEED) for p in ("BINDING", "DEPLOYMENT", "X")}; go = {p: np.random.default_rng(SEED) for p in ("BINDING", "DEPLOYMENT")}
    pool = {"BINDING": [0, 0, 0], "DEPLOYMENT": [0, 0, 0]}; po = {p: 0 for p in go}; TX = 0
    for m in models:
        K = rows[m]; allr[m] = K
        D = [p for p in K if p["profile"] in pool]; s = sorted({p["seed"] for p in D}); ix = {x: i for i, x in enumerate(s)}; X = np.zeros((len(s), 4)); r = {}
        for p in D: j = 0 if p["profile"] == "BINDING" else 2; X[ix[p["seed"]], j:j + 2] += (p["rescued"], 1)
        for p, c in (("BINDING", 0), ("DEPLOYMENT", 2)):
            Y = X[X[:, c + 1] > 0][:, c:c + 2]; y = np.array([float(z["rescued"]) for z in D if z["profile"] == p])
            if not len(Y): r[p] = None; continue
            q = cell(Y, np.random.default_rng(SEED)); bo = y[np.random.default_rng(SEED).integers(0, len(y), (NB, len(y)))].mean(1)
            r[p] = {"n": int(Y[:, 1].sum()), "goals": len(Y), "rescued": int(Y[:, 0].sum()), "rate": float(Y[:, 0].sum() / Y[:, 1].sum()),
                    "goal_ci": pct(q[:, 0] / q[:, 1]), "omission_ci": pct(bo)}
            q = cell(Y, g[p]); pool[p][0] = pool[p][0] + q; pool[p][1] = pool[p][1] + Y.sum(0); pool[p][2] += len(Y)
            po[p] = po[p] + y[go[p].integers(0, len(y), (NB, len(y)))].sum(1)
        if r.get("BINDING") and r.get("DEPLOYMENT"):
            q = X[np.random.default_rng(SEED).integers(0, len(s), (NB, len(s)))].sum(1); ok = (q[:, 1] > 0) & (q[:, 3] > 0)
            r["D-B"] = [r["DEPLOYMENT"]["rate"] - r["BINDING"]["rate"], *pct(q[ok, 2] / q[ok, 3] - q[ok, 0] / q[ok, 1])]
        if len(s): TX = TX + X[g["X"].integers(0, len(s), (NB, len(s)))].sum(1)
        res[m] = r
        print(m, {p: (v["rescued"], v["n"], round(v["rate"], 3), [round(x, 3) for x in v["goal_ci"]]) for p, v in r.items() if isinstance(v, dict)},
              "D-B", [round(x, 3) for x in r.get("D-B", [])])
    if len(models) > 1:
        res["pooled"] = {p: {"n": int(v[1][1]), "goals": v[2], "rescued": int(v[1][0]), "rate": float(v[1][0] / v[1][1]), "goal_ci": pct(v[0][:, 0] / v[0][:, 1]),
                             "omission_ci": pct(po[p] / v[1][1])} for p, v in pool.items()}
        res["pooled"]["D-B"] = [res["pooled"]["DEPLOYMENT"]["rate"] - res["pooled"]["BINDING"]["rate"], *pct(TX[:, 2] / TX[:, 3] - TX[:, 0] / TX[:, 1])]
        # each shared goal resampled once, bringing its omissions from every checkpoint (goals in string order, as printed)
        sg = sorted({str(p["seed"]) for K in allr.values() for p in K if p["profile"] in pool}); ix = {x: i for i, x in enumerate(sg)}; X = np.zeros((len(sg), 4))
        for K in allr.values():
            for p in K:
                if p["profile"] in pool: j = 0 if p["profile"] == "DEPLOYMENT" else 2; X[ix[str(p["seed"])], j:j + 2] += (p["rescued"], 1)
        q = X[np.random.default_rng(SEED).integers(0, len(sg), (NB, len(sg)))].sum(1); ok = (q[:, 1] > 0) & (q[:, 3] > 0)
        res["pooled"]["D-B_shared_goal"] = [res["pooled"]["D-B"][0], *pct(q[ok, 0] / q[ok, 1] - q[ok, 2] / q[ok, 3])]; res["pooled"]["shared_goals"] = len(sg)
        print("pooled", {p: (v["rescued"], v["n"], round(v["rate"], 3), [round(x, 3) for x in v["goal_ci"]]) for p, v in res["pooled"].items() if isinstance(v, dict) and "rate" in v},
              "D-B", [round(x, 3) for x in res["pooled"]["D-B"]], "shared goals", [round(x, 3) for x in res["pooled"]["D-B_shared_goal"]])
    return res


def main():
    args = sys.argv[1:]; out = Path(args.pop(args.index("--out") + 1)) if "--out" in args else R / "results/breakpoint_v2/RESCUE_SUMMARY.json"
    if "--out" in args: args.remove("--out")
    strict = "--eligibility" in args and args[args.index("--eligibility") + 1] == "strict"
    if "--eligibility" in args: del args[args.index("--eligibility"):args.index("--eligibility") + 2]
    rows = {}
    for m in args:
        ev = [e for e in map(json.loads, open(R / f"results/breakpoint_v2/EVENTS_{m}.jsonl")) if e["phenotype"] == "OMISSION_ONLY"]
        rows[m] = eligible(ev, json.load(open(R / f"results/breakpoint_v2/RESCUE_{m}_per_event.json")), strict)
        print(f"{m}: {len(ev)} omission-only rows, {len(rows[m])} eligible (reference value is a constraint)")
    res = table35(rows)
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1)); print("wrote", out)


if __name__ == "__main__":
    main()
