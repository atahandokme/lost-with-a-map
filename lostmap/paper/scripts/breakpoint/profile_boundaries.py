#!/usr/bin/env python
"""Boundaries of the profile rule (Appendix D.1): do ties at a threshold ever decide a profile?

  profile_boundaries.py MODEL [MODEL ...] [--dataset DIR] [--out FILE]
  (default output results/breakpoint_v2/PROFILE_BOUNDARIES.json; with --dataset, profile_boundaries.json in the current directory)

Rows: the omissions (OMISSION_ONLY turns, missing slot whose reference value is a constraint). Without --dataset they
are read from results/breakpoint_v2/EVENTS_<model>.jsonl with tau_z from CALIBRATION_<model>.json (Section 5 steps
profiles and calibration); with --dataset from omission_profiles/diagnostics.parquet of the released dataset.
Rule: p <= .30 Structure; p < .70 or |z| < tau_z Ambiguous; z < -tau_z Binding; otherwise Deployment.
Counts, per checkpoint and pooled: posteriors exactly .70 or .30, margins exactly -tau_z or +tau_z (where tau_z > 0),
margins exactly 0 with the profile they received and whether the posterior alone gives it (p < .70), and the
smallest posterior among Binding and Deployment omissions (the controller adds a slot at p > .70). No model call.
"""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "scripts"))
import scorer as SC


def rows_from_work(models):
    rows = []
    for m in models:
        ev, cal = R / f"results/breakpoint_v2/EVENTS_{m}.jsonl", R / f"results/breakpoint_v2/CALIBRATION_{m}.json"
        if not ev.exists() or not cal.exists(): print(f"{m}: no profiles or calibration, skipped"); continue
        tau = json.load(open(cal))["tau_z"]
        for e in map(json.loads, open(ev)):
            if e["phenotype"] == "OMISSION_ONLY" and SC.is_constraint(e["gold"].get(e["slot"])):
                rows.append({"model": m, "p": e["S_post"], "z": e["z_final"], "tau": tau, "profile": e["profile"]})
    return rows


def rows_from_dataset(models, root):
    import pyarrow.parquet as pq
    t = pq.read_table(Path(root) / "omission_profiles/diagnostics.parquet").to_pylist()
    return [{"model": r["model"], "p": r["posterior"], "z": r["margin"], "tau": r["tau_z"], "profile": r["profile"].upper()} for r in t if r["model"] in models]


def summary(rs):
    zero = [r for r in rs if r["z"] == 0]
    bd = [r["p"] for r in rs if r["profile"] in ("BINDING", "DEPLOYMENT")]
    return {"omissions": len(rs), "posterior_exactly_.70": sum(r["p"] == .70 for r in rs), "posterior_exactly_.30": sum(r["p"] == .30 for r in rs),
            "margin_undefined": sum(r["z"] is None for r in rs),
            "margin_at_minus_tau": sum(r["tau"] > 0 and r["z"] == -r["tau"] for r in rs), "margin_at_plus_tau": sum(r["tau"] > 0 and r["z"] == r["tau"] for r in rs),
            "margin_exactly_0": len(zero), "margin_0_profiles": sorted(r["profile"] for r in zero),
            "margin_0_decided_by_posterior": sum(r["p"] < .70 for r in zero),
            "binding_or_deployment": len(bd), "binding_or_deployment_at_or_below_.70": sum(p <= .70 for p in bd),
            "binding_or_deployment_min_posterior": min(bd) if bd else None}


def main():
    args = sys.argv[1:]
    out = Path(args.pop(args.index("--out") + 1)) if "--out" in args else None
    if "--out" in args: args.remove("--out")
    data = args.pop(args.index("--dataset") + 1) if "--dataset" in args else None
    if "--dataset" in args: args.remove("--dataset")
    out = out or (Path("profile_boundaries.json") if data else R / "results/breakpoint_v2/PROFILE_BOUNDARIES.json")   # --dataset: the current directory
    if not args: raise SystemExit(__doc__)
    rows = rows_from_dataset(args, data) if data else rows_from_work(args)
    if not rows: raise SystemExit("no omissions found")
    models = [m for m in args if any(r["model"] == m for r in rows)]
    res = {"source": f"dataset {data}" if data else "work directory", "tau_z": {m: next(r["tau"] for r in rows if r["model"] == m) for m in models},
           "per_model": {m: summary([r for r in rows if r["model"] == m]) for m in models}}
    if len(models) > 1: res["pooled"] = summary(rows)
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1))
    for k, v in list(res["per_model"].items()) + ([("pooled", res["pooled"])] if "pooled" in res else []):
        print(f"{k}: {v['omissions']} omissions; p = .70: {v['posterior_exactly_.70']}, p = .30: {v['posterior_exactly_.30']}; z = -tau/+tau: "
              f"{v['margin_at_minus_tau']}/{v['margin_at_plus_tau']}; z = 0: {v['margin_exactly_0']} {v['margin_0_profiles']} "
              f"({v['margin_0_decided_by_posterior']} decided by p); Binding or Deployment with p <= .70: {v['binding_or_deployment_at_or_below_.70']}"
              + (f" (min p {v['binding_or_deployment_min_posterior']:.3f})" if v["binding_or_deployment_min_posterior"] is not None else ""))
    print("wrote", out)


if __name__ == "__main__":
    main()
