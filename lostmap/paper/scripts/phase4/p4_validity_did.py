#!/usr/bin/env python
"""Control-adjusted current-vs-superseded causal effect (validity difference-in-differences).

Offline re-analysis of the FROZEN Phase-IV stale-source twin intervention outputs
(results/phase4/stale_source/). No model inference is run and no intervention is modified.

Design recovered from scripts/phase4/p4_twins.py and p4_arms.py:
  Each pair_id is one constructed dialogue whose two twins share a byte-identical prefix containing
  P1 (the TARGET source span, value V1), an UNREL span (the `area` mention, a different slot, used as
  the matched control) and P2 (value V2). Only the final update cue differs:
      twin "current"  -> "ignore that last change, keep my first"  -> binding = V1, so P1 is CURRENT
      twin "stale"    -> "apply that last change"                  -> binding = V2, so P1 is SUPERSEDED
  TARGET_MASK therefore masks the SAME lexical content at the SAME token positions in both twins, and
  only its validity status moves. That is what makes this a within-source contrast.

Support metric: lp_current, the log-probability the model assigns to that twin's currently binding
value. Delta = lp_current(masked) - lp_current(BASE); loss L = -Delta, so larger = more disruption.

    L_net,current    = L_target,current    - L_control,current
    L_net,superseded = L_target,superseded - L_control,superseded
    D_validity       = L_net,current - L_net,superseded

Bootstrap: the dialogue and the twin pair coincide by construction, so the dialogue-clustered
bootstrap resamples pair_ids. 2000 draws, seed 954100 (the project's frozen configuration).
"""
import json, glob, csv, hashlib, collections
from pathlib import Path
import numpy as np

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
SRC = R / "results/phase4/stale_source"
OUT = R / "results/phase4/validity_did"
MODELS = ["qwen7b", "llama8b", "mistral7b", "olmo7b",
          "mistral24b", "olmo32b", "qwen72b", "llama70b"]
ARMS = ["BASE", "TARGET_MASK", "UNRELATED_MASK", "RANDOM_MASK"]
NB, SEED = 2000, 954100
TWINS = {"current": "current", "superseded": "stale"}     # task name -> file key


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(model, arm):
    fs = sorted(glob.glob(str(SRC / f"p4_{model}_{arm}_shard*.json"))) or \
         sorted(glob.glob(str(SRC / f"p4_{model}_{arm}.json")))
    out, metas = {}, []
    for f in fs:
        d = json.load(open(f)); metas.append(d["meta"])
        for p in d["pairs"]:
            assert p["pair_id"] not in out, f"duplicate pair {p['pair_id']} in {f}"
            out[p["pair_id"]] = p
    return out, metas, fs


def boot_ci(x, nb=NB, seed=SEED):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyse(model, control_arm="UNRELATED_MASK", ep="lp_current"):
    B, mb, fb = load(model, "BASE")
    T, mt, ft = load(model, "TARGET_MASK")
    U, mu, fu = load(model, control_arm)
    ids = sorted(set(B) & set(T) & set(U))
    assert set(B) == set(T) == set(U), f"{model}: arm pair sets differ"
    rows, skipped = [], collections.Counter()
    for pid in ids:
        rec = {"pair_id": pid, "model": model}
        ok = True
        for name, key in TWINS.items():
            b, t, u = B[pid][key], T[pid][key], U[pid][key]
            if not (b["eligible"] and t["eligible"] and u["eligible"]):
                skipped["ineligible"] += 1; ok = False; break
            if None in (b[ep], t[ep], u[ep]):
                skipped["missing_" + ep] += 1; ok = False; break
            rec[f"lp_base_{name}"] = b[ep]
            rec[f"lp_target_{name}"] = t[ep]
            rec[f"lp_control_{name}"] = u[ep]
            rec[f"L_target_{name}"] = b[ep] - t[ep]
            rec[f"L_control_{name}"] = b[ep] - u[ep]
            rec[f"L_net_{name}"] = rec[f"L_target_{name}"] - rec[f"L_control_{name}"]
            rec[f"ntok_target_{name}"] = t["mask"]["n_tok"]
            rec[f"ntok_control_{name}"] = u["mask"]["n_tok"]
        if not ok: continue
        rec["D_validity"] = rec["L_net_current"] - rec["L_net_superseded"]
        rec["len_exact"] = int(rec["ntok_target_current"] == rec["ntok_control_current"] and
                               rec["ntok_target_superseded"] == rec["ntok_control_superseded"])
        rows.append(rec)
    return rows, skipped, {"BASE": (mb, fb), "TARGET_MASK": (mt, ft), control_arm: (mu, fu)}


def summarise(rows, label):
    if not rows: return None
    g = lambda k: [r[k] for r in rows]
    D = g("D_validity")
    lo, hi = boot_ci(D)
    out = {"subset": label, "n_pairs": len(rows),
           "raw_target_current": float(np.mean(g("L_target_current"))),
           "raw_target_superseded": float(np.mean(g("L_target_superseded"))),
           "raw_control_current": float(np.mean(g("L_control_current"))),
           "raw_control_superseded": float(np.mean(g("L_control_superseded"))),
           "adj_current": float(np.mean(g("L_net_current"))),
           "adj_superseded": float(np.mean(g("L_net_superseded"))),
           "D_validity": float(np.mean(D)), "ci_lo": lo, "ci_hi": hi,
           "frac_D_positive": float(np.mean([d > 0 for d in D]))}
    for k, nm in (("L_target_current", "ci_raw_target_current"), ("L_target_superseded", "ci_raw_target_superseded"),
                  ("L_control_current", "ci_raw_control_current"), ("L_control_superseded", "ci_raw_control_superseded"),
                  ("L_net_current", "ci_adj_current"), ("L_net_superseded", "ci_adj_superseded")):
        a, b = boot_ci(g(k)); out[nm + "_lo"], out[nm + "_hi"] = a, b
    return out


def main():
    global MODELS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated checkpoints (default: all eight)")
    MODELS = ap.parse_args().models.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    allrows, table, prov = {}, [], {"models": {}}
    for m in MODELS:
        rows, skipped, metas = analyse(m, "UNRELATED_MASK")
        rows_rand, _, _ = analyse(m, "RANDOM_MASK")
        allrows[m] = rows
        for lab, rs in (("all", rows), ("len_exact", [r for r in rows if r["len_exact"]])):
            s = summarise(rs, lab)
            if s: table.append({"model": m, "control": "UNRELATED_MASK", "endpoint": "lp_current", **s})
        s = summarise(rows_rand, "all")
        if s: table.append({"model": m, "control": "RANDOM_MASK", "endpoint": "lp_current", **s})
        # original primary endpoint, for the reproduction gate
        for ca in ("UNRELATED_MASK", "RANDOM_MASK"):
            rtc, _, _ = analyse(m, ca, ep="target_correct")
            s = summarise(rtc, "all")
            if s: table.append({"model": m, "control": ca, "endpoint": "target_correct", **s})
        prov["models"][m] = {
            "n_pairs": len(rows), "skipped": dict(skipped),
            "pool_hash": metas["BASE"][0][0]["pool_hash"],
            "twins_sha256": metas["BASE"][0][0]["twins_sha256"],
            "mask_sha256": metas["BASE"][0][0]["mask_sha256"],
            "arms_sha256": metas["BASE"][0][0]["arms_sha256"],
            "runner_sha256": metas["BASE"][0][0]["runner_sha256"],
            "belief_state_shown": metas["BASE"][0][0]["belief_state_shown"],
            "source_files": {a: [Path(f).name for f in metas[a][1]] for a in metas},
            "len_exact_pairs": int(sum(r["len_exact"] for r in rows)),
        }
        print(f"[{m}] n={len(rows)} skipped={dict(skipped)} "
              f"D={np.mean([r['D_validity'] for r in rows]):+.3f}", flush=True)

    # macro mean across the ten checkpoints, descriptive
    for control, subset, endpoint in (("UNRELATED_MASK", "all", "lp_current"), ("UNRELATED_MASK", "len_exact", "lp_current"),
                                      ("RANDOM_MASK", "all", "lp_current"), ("UNRELATED_MASK", "all", "target_correct"),
                                      ("RANDOM_MASK", "all", "target_correct")):
        sel = [t for t in table if t["control"] == control and t["subset"] == subset and t.get("endpoint") == endpoint]
        if len(sel) != len(MODELS): continue
        macro = {"model": "MACRO_MEAN_10CKPT", "control": control, "subset": subset, "endpoint": endpoint,
                 "n_pairs": int(np.sum([t["n_pairs"] for t in sel]))}
        for k in ("raw_target_current", "raw_target_superseded", "raw_control_current",
                  "raw_control_superseded", "adj_current", "adj_superseded", "D_validity", "frac_D_positive"):
            macro[k] = float(np.mean([t[k] for t in sel]))
        macro["ci_lo"] = macro["ci_hi"] = None
        table.append(macro)

    cols = ["model", "control", "endpoint", "subset", "n_pairs", "raw_target_current", "raw_target_superseded",
            "raw_control_current", "raw_control_superseded", "adj_current", "adj_superseded",
            "D_validity", "ci_lo", "ci_hi", "frac_D_positive",
            "ci_adj_current_lo", "ci_adj_current_hi", "ci_adj_superseded_lo", "ci_adj_superseded_hi",
            "ci_raw_target_current_lo", "ci_raw_target_current_hi",
            "ci_raw_control_current_lo", "ci_raw_control_current_hi",
            "ci_raw_control_superseded_lo", "ci_raw_control_superseded_hi"]
    with open(OUT / "VALIDITY_DID_RESULTS.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for t in table: w.writerow([t.get(c) for c in cols])

    with open(OUT / "VALIDITY_DID_PER_PAIR.jsonl", "w") as f:
        for m in allrows:
            for r in allrows[m]: f.write(json.dumps(r) + "\n")

    prov.update({
        "task": "Control-adjusted current-vs-superseded causal effect (validity DiD)",
        "generated": __import__("datetime").date.today().isoformat(),
        "source": "results/phase4/stale_source (frozen Phase-IV stale-source twin intervention)",
        "no_new_inference": True, "intervention_unmodified": True,
        "test_controller_data_accessed": False,
        "support_metric": "lp_current = log-probability of that twin's currently binding value",
        "estimand": "D_validity = (L_target_current - L_control_current) - (L_target_superseded - L_control_superseded), L = -Delta",
        "twin_mapping": {"current": "file key 'current' (update cue: ignore last change, keep first -> P1 CURRENT)",
                         "superseded": "file key 'stale' (update cue: apply last change -> P1 SUPERSEDED)"},
        "bootstrap": {"draws": NB, "seed": SEED, "cluster": "pair_id (the constructed dialogue; twins share its prefix)"},
        "controls": {"primary": "UNRELATED_MASK (the area mention, different slot, same speaker role)",
                     "secondary": "RANDOM_MASK (non-value word chosen to match TARGET on token length)"},
        "analysis_script_sha256": sha(R / "scripts/phase4/p4_validity_did.py"),
    })
    json.dump(prov, open(OUT / "VALIDITY_DID_PROVENANCE.json", "w"), indent=1)
    json.dump(table, open(OUT / "VALIDITY_DID_TABLE.json", "w"), indent=1)
    print("\nWROTE", OUT)
    return table, allrows, prov


if __name__ == "__main__":
    main()
