#!/usr/bin/env python
"""Section 5.2: calibrate on the v2 simulator DEV turns (frozen to CALIBRATION_<m>.json), then apply unchanged to
test500. Descriptive latent localization only; no causal claim.

Per turn, layer l, slot s:  S_l(s) structure probe, P_l(s) action/deployment readout (probes from bp_fit.py, fitted on
recorded train), z_l(s) conditional value-resolution margin = lp_l(current) - lp_l(competitor), competitor = best
candidate that does NOT denote the current value (NT.says either way); for update events also z_old = vs best
superseded value. Final-layer z is the full model's own teacher-forced margin.

CALIBRATION (sim dev only):
  decision layer l*_F = argmax pooled AUROC on sim dev (S vs gold-active; P vs actually-emitted)
  Platt map at l*_F -> posterior; ACTIVE if post >= .7, INACTIVE if <= .3, else AMBIGUOUS    (band fixed a priori)
  tau_z = smallest tau in {0,.5,1,...,8} such that on sim-dev gold-active EMITTED slots, sign(z_final) agrees with
          "emitted value denotes current" in >= 90% of slots with |z_final| >= tau; |z| < tau is AMBIGUOUS
BREAKPOINTS (clean failures; one label per offending slot):
  OMISSION  S inactive -> STRUCTURE ; S ambiguous -> AMBIGUOUS ; z < -tau -> BINDING ; |z| < tau -> AMBIGUOUS ;
            else DEPLOYMENT (structure present, value resolved, slot not emitted)
  EXTRA     S active -> STRUCTURE (latent state agrees the slot is active) ; S inactive -> DEPLOYMENT ; else AMBIGUOUS
  STALE / OTHER_VALUE  S inactive -> STRUCTURE ; z vs the emitted/superseded value < -tau -> BINDING ;
            > tau -> DEPLOYMENT (current value preferred when forced, wrong value emitted) ; else AMBIGUOUS
usage: LIG_QUERY_PROMPT=v2 bp_analyze.py calibrate|apply --model qwen7b [--sample]
"""
import argparse, collections, glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import bp_common as C
sys.path.insert(0, str(C.R / "scripts" / "breakpoint"))
import bp_phenotypes as PH

OUT = C.R / "results" / "breakpoint_v2"


def load_sim(model, split):
    fs = sorted(glob.glob(str(C.DATA / "sim" / model / f"sim_{split}_shard*of*.json")))
    assert fs and len(fs) == json.load(open(fs[0]))["meta"]["nshard"], f"{model} {split}: incomplete sim shards"
    rows, H = [], []
    for f in fs:
        d = json.load(open(f)); rows += d["rows"]; H.append(np.load(f.replace(".json", ".npy")))
    return rows, np.concatenate(H).astype(np.float32)


def probes(model, root=None):
    path = (root or C.DATA / "probes") / f"{model}.npz"
    from lostmap.probes import check_probe_file      # never apply one model's probe to another
    check_probe_file(path, model)
    z = np.load(path)
    return {k: z[k] for k in z.files}


def apply_probes(Pz, H):
    """-> dict fam -> [n, L, K] probabilities (softmax for DOM)."""
    out = {}
    Xs = (H - Pz["MU"][None]) / Pz["SD"][None]
    for f in ("DOM", "S", "R", "P"):
        if f"W_{f}" not in Pz: continue                      # a probe file may carry the slot-presence family only
        z = np.einsum("nld,ldk->nlk", Xs, Pz[f"W_{f}"]) + Pz[f"B_{f}"][None]
        if f == "DOM":
            z = z - z.max(-1, keepdims=True); e = np.exp(z); out[f] = e / e.sum(-1, keepdims=True)
        else:
            out[f] = 1 / (1 + np.exp(-z))
    return out


def auroc(s, y):
    s, y = np.asarray(s), np.asarray(y)
    if y.min() == y.max(): return float("nan")
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def platt(s, y):
    s = np.asarray(s, float); y = np.asarray(y, float); a, b = 1.0, 0.0
    x = np.log(np.clip(s, 1e-6, 1 - 1e-6) / np.clip(1 - s, 1e-6, 1))
    for _ in range(500):
        p = 1 / (1 + np.exp(-(a * x + b))); g = p - y
        ga, gb = (g * x).mean(), g.mean(); h = (p * (1 - p)).mean() + 1e-6
        a -= ga / (h * (x * x).mean() + 1e-6); b -= gb / h
    return float(a), float(b)


def post(s, ab):
    x = np.log(np.clip(s, 1e-6, 1 - 1e-6) / np.clip(1 - s, 1e-6, 1)); return 1 / (1 + np.exp(-(ab[0] * x + ab[1])))


def zvals(m, layer):
    lp, cur = m["lp"], m["current"]
    if cur not in lp: return None, None
    others = [v for v in lp if not (C.NT.says(v, cur) or C.NT.says(cur, v))]
    zb = (lp[cur][layer] - max(lp[v][layer] for v in others)) if others else None
    olds = [v for v in m["olds"] if v in lp and v in others]
    zo = (lp[cur][layer] - max(lp[v][layer] for v in olds)) if olds else None
    return zb, zo


def slot_items(rows, pr):
    """Per (turn, relevant slot) records with gold-active, emitted, S/P curves and z curves."""
    items = []
    for i, r in enumerate(rows):
        con = C.PP.CONSTRAIN.get(r["dom"], ())
        for s in con:
            if s not in C.SLOTS: continue
            k = C.SLOTS.index(s)
            it = {"i": i, "slot": s, "gold": int(s in r["gold"]), "emitted": int(s in r["emitted"]),
                  "S": pr["S"][i, :, k], "P": pr["P"][i, :, k] if "P" in pr else None}
            m = r["margins"].get(s)
            if m:
                L = len(next(iter(m["lp"].values())))
                it["zb"] = np.array([zvals(m, l)[0] if zvals(m, l)[0] is not None else np.nan for l in range(L)])
                it["zo"] = np.array([zvals(m, l)[1] if zvals(m, l)[1] is not None else np.nan for l in range(L)])
                em = r["emitted_vals"].get(s)
                it["emitted_denotes_current"] = (None if em is None else int(C.NT.says(em, m["current"])))
                if em is not None and m["lp"].get(em) is not None and not C.NT.says(em, m["current"]):
                    it["ze"] = np.array([m["lp"][m["current"]][l] - m["lp"][em][l] for l in range(L)])
            items.append(it)
    return items


def calibrate(model, sample=False):
    """sample: probes from DATA/smoke/probes (bp_fit.py --sample), output to OUT/smoke/; proves the path only."""
    rows, H = load_sim(model, "dev"); pr = apply_probes(probes(model, C.DATA / "smoke" / "probes" if sample else None), H)
    items = slot_items(rows, pr); nL = pr["S"].shape[1]
    cal = {"model": model, "n_turns_dev": len(rows), "n_slot_items_dev": len(items)}
    for fam, lab in (("S", "gold"), ("P", "emitted")):
        if fam not in pr: continue
        au = [auroc([it[fam][l] for it in items], [it[lab] for it in items]) for l in range(nL)]
        l_star = int(np.nanargmax(au))
        ab = platt([it[fam][l_star] for it in items], [it[lab] for it in items])
        cal[fam] = {"auroc_by_layer": au, "layer": l_star, "platt": ab, "band": [0.3, 0.7]}
    zi = [it for it in items if it["gold"] and it["emitted"] and "zb" in it and it.get("emitted_denotes_current") is not None
          and not np.isnan(it["zb"][-1])]
    tau = None
    for t in np.arange(0, 8.01, 0.5):
        sel = [it for it in zi if abs(it["zb"][-1]) >= t]
        if len(sel) >= 30 and np.mean([(it["zb"][-1] > 0) == bool(it["emitted_denotes_current"]) for it in sel]) >= 0.9:
            tau = float(t); break
    cal["tau_z"] = 8.0 if tau is None else tau; cal["tau_z_found"] = tau is not None; cal["n_tau_items"] = len(zi)
    od = OUT / "smoke" if sample else OUT; od.mkdir(parents=True, exist_ok=True)
    f = od / f"CALIBRATION_{model}.json"
    if f.exists(): raise SystemExit(f"REFUSING_OVERWRITE {f} (calibration is frozen once written)")
    f.write_text(json.dumps(cal, indent=1))
    print(f"{model}: S layer {cal['S']['layer']} (dev AUROC {cal['S']['auroc_by_layer'][cal['S']['layer']]:.3f}), tau_z {cal['tau_z']}, wrote {f}")


def state(p, band):
    return "ACTIVE" if p >= band[1] else ("INACTIVE" if p <= band[0] else "AMBIG")


def apply(model):
    cal = json.load(open(OUT / f"CALIBRATION_{model}.json"))
    rows, H = load_sim(model, "test500"); pr = apply_probes(probes(model), H)
    items = slot_items(rows, pr); nL = pr["S"].shape[1]; tau = cal["tau_z"]
    ph = [PH.label({"domain": r["dom"]}, {"gold": r["gold"], "prior_vals": r["prior_vals"],
                                          "qraw": C.CN.parse_query_v2(r["query_text"])[1],
                                          "qdom": C.CN.parse_query_v2(r["query_text"])[0]}) for r in rows]
    bp = collections.Counter(); omis = collections.Counter(); per = collections.defaultdict(collections.Counter)
    events = []
    curves = collections.defaultdict(lambda: collections.defaultdict(list))
    for it in items:
        tags, phen, slots = ph[it["i"]]
        role = slots.get(it["slot"])
        Sp = post(it["S"][cal["S"]["layer"]], cal["S"]["platt"])
        Pp = post(it["P"][cal["P"]["layer"]], cal["P"]["platt"]) if cal.get("P") and it.get("P") is not None else None   # descriptive only
        Ss = state(Sp, cal["S"]["band"])
        # curves for the relevant slot of each phenotype
        grp = None
        if phen == "CORRECT" and it["gold"]: grp = "CORRECT"
        elif phen == "OMISSION_ONLY" and role == "omission": grp = "OMISSION_ONLY"
        elif phen == "EXTRA_ONLY" and role == "extra": grp = "EXTRA_ONLY"
        elif phen == "STALE_ONLY" and role == "strict_stale": grp = "STALE_ONLY"
        elif phen == "OTHER_VALUE_ONLY" and role == "other_value": grp = "OTHER_VALUE_ONLY"
        if grp:
            curves[grp]["S"].append(it["S"])
            if it.get("P") is not None: curves[grp]["P"].append(it["P"])
            if "zb" in it:
                curves[grp]["z_pos"].append(np.where(np.isnan(it["zb"]), np.nan, (it["zb"] > 0).astype(float)))
                curves[grp]["z"].append(it["zb"])
        if grp in (None, "CORRECT"): continue
        if grp == "OMISSION_ONLY":
            z = it.get("zb", np.array([np.nan]))[-1]
            lab = ("STRUCTURE" if Ss == "INACTIVE" else "AMBIGUOUS" if Ss == "AMBIG" or np.isnan(z) or abs(z) < tau
                   else "BINDING" if z < -tau else "DEPLOYMENT")
            omis["n"] += 1; omis["slot_represented"] += int(Ss == "ACTIVE")
            omis["value_resolved"] += int(Ss == "ACTIVE" and not np.isnan(z) and z > tau)
            omis["deployment"] += int(lab == "DEPLOYMENT")
        elif grp == "EXTRA_ONLY":
            lab = "STRUCTURE" if Ss == "ACTIVE" else "DEPLOYMENT" if Ss == "INACTIVE" else "AMBIGUOUS"
        else:
            z = (it.get("zo") if grp == "STALE_ONLY" else it.get("ze", np.array([np.nan])))
            z = np.nan if z is None else z[-1]
            lab = ("STRUCTURE" if Ss == "INACTIVE" else "AMBIGUOUS" if Ss == "AMBIG" or np.isnan(z) or abs(z) < tau
                   else "BINDING" if z < -tau else "DEPLOYMENT")
        per[grp][lab] += 1
        r_ = rows[it["i"]]
        events.append({"seed": r_["seed"], "t": r_["t"], "dom": r_["dom"], "slot": it["slot"], "phenotype": grp,
                       "profile": lab, "S_post": float(Sp), "S_state": Ss, "P_post": (None if Pp is None else float(Pp)),
                       "z_final": (None if "zb" not in it or np.isnan(it["zb"][-1]) else float(it["zb"][-1])),
                       "z_old_final": (None if "zo" not in it or np.isnan(it["zo"][-1]) else float(it["zo"][-1])),
                       "z_emitted_final": (None if "ze" not in it else float(it["ze"][-1])),
                       "gold": r_["gold"], "emitted_vals": r_["emitted_vals"], "query_text": r_["query_text"],
                       "S_curve": [float(x) for x in it["S"]], "P_curve": (None if it.get("P") is None else [float(x) for x in it["P"]])})
    res = {"model": model, "n_turns": len(rows), "calibration": cal,
           "breakpoints": {g: dict(c) for g, c in per.items()}, "omission": dict(omis),
           "curves": {g: {k: np.nanmean(np.stack(v), 0).tolist() for k, v in d.items() if v} | {"n": len(d["S"])}
                      for g, d in curves.items()}}
    if "DOM" in pr and "R" in pr:            # layerwise structure summaries need the full probe file (bp_fit.py)
        res["structure_dom_acc_by_layer"] = [float((pr["DOM"][:, l].argmax(-1) == np.array([C.DOMS.index(r["dom"]) for r in rows])).mean())
                                             for l in range(nL)]
    # layerwise STRUCTURE by turn phenotype: domain accuracy, active-slot micro-F1 (domain's CONSTRAIN slots),
    # request micro-F1 (turn-level requests), probes thresholded at 0.5 (no tuning)
    struct = {}
    for g in ("CORRECT", "OMISSION_ONLY", "EXTRA_ONLY", "STALE_ONLY", "OTHER_VALUE_ONLY", "MIXED"):
        idx = [i for i, x in enumerate(ph) if x[1] == g]
        if not idx or "DOM" not in pr or "R" not in pr: continue
        dg = np.array([C.DOMS.index(rows[i]["dom"]) for i in idx])
        dacc = [float((pr["DOM"][idx, l].argmax(-1) == dg).mean()) for l in range(nL)]
        def f1(fam, truth):
            out = []
            for l in range(nL):
                tp = fp = fn = 0
                for i in idx:
                    keys = truth(rows[i])
                    for k, name in enumerate(C.SLOTS if fam == "S" else C.REQS):
                        if fam == "S" and name not in C.PP.CONSTRAIN.get(rows[i]["dom"], ()): continue
                        p_ = pr[fam][i, l, k] >= 0.5; y = name in keys
                        tp += p_ and y; fp += p_ and not y; fn += (not p_) and y
                out.append(2 * tp / max(2 * tp + fp + fn, 1))
            return out
        struct[g] = {"n_turns": len(idx), "domain_acc": dacc,
                     "slot_microF1": f1("S", lambda r: set(r["gold"])), "request_microF1": f1("R", lambda r: set(r["req"]))}
    res["structure_by_phenotype"] = struct
    (OUT / f"BREAKPOINTS_{model}.json").write_text(json.dumps(res, indent=1))
    with open(OUT / f"EVENTS_{model}.jsonl", "w") as fo:                 # per-event frozen 5.2 profiles (for 5.3)
        for e in events: fo.write(json.dumps(e) + "\n")
    print(f"\n{model}: test500 turns {len(rows)}; frozen S layer {cal['S']['layer']}, tau {tau}")
    for g, c in per.items():
        n = sum(c.values())
        print(f"  {g:17s} n={n:4d}  " + "  ".join(f"{k} {c[k]} ({c[k]/n:.0%})" for k in ("STRUCTURE", "BINDING", "DEPLOYMENT", "AMBIGUOUS")))
    if omis["n"]:
        print(f"  OMISSION: n {omis['n']}  slot still represented {omis['slot_represented']} ({omis['slot_represented']/omis['n']:.0%})"
              f"  value resolved {omis['value_resolved']} ({omis['value_resolved']/omis['n']:.0%})  deployment break {omis['deployment']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["calibrate", "apply"]); ap.add_argument("--model", required=True)
    ap.add_argument("--sample", action="store_true", help="calibrate the sample probe of bp_fit.py --sample (smoke runs)")
    a = ap.parse_args()
    calibrate(a.model, a.sample) if a.step == "calibrate" else apply(a.model)
