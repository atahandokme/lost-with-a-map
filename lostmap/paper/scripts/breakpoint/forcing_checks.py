#!/usr/bin/env python
"""Slot forcing: margin, probe and database equivalence (Appendix D.2, "Margin and probe" and "Repair criterion and the database").

  forcing_checks.py MODEL [MODEL ...] [--dataset DIR] [--out FILE]
  (default output results/section53/FORCING_CHECKS.json; with --dataset, forcing_checks.json in the current directory)

Rows: every forced omission (OMISSION_ONLY turn, missing slot whose reference value is a constraint). Without --dataset
they are read from the slot-forcing rows of the work directory (results/section53/full/<model>/s53_omex_*.jsonl,
Section 5 step slot_forcing); with --dataset from omission_profiles/diagnostics.parquet of the released dataset
(rows with forcing_available). Repair is the listed-variant criterion of Table 24.

1. Repair by the sign of the value margin z (nonnegative, negative).
2. Does the probe add information? Logistic regressions with checkpoint indicators on the margin alone, on the margin
   plus the logit of the probe posterior, on the probe alone and on the indicators alone; features standardized on the
   training folds, C = 1; five-fold cross-validation with folds grouped by goal (a goal's omissions from every
   checkpoint stay together; the paper's fold assignment is frozen in PAPER_FOLDS below). Out-of-fold AUROC and log loss, and the difference margin + probe minus margin with a
   goal-clustered bootstrap (2,000 resamples, seed 954100). Checkpoint indicators follow the order of MODEL arguments
   (the first is the reference); the paper passes qwen7b llama8b mistral7b olmo7b olmo32b qwen72b.
3. Database equivalence of the forced query against the draft, per checkpoint and profile: omissions whose draft is
   database-equivalent and whose forced query is not (lost), the reverse (gained), and the change in the rate.
With one checkpoint the indicator-only model is skipped; with fewer than five goals the cross-validation is skipped.
No model call.
"""
import glob, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(Path(__file__).parent))
import scorer as SC
from s53_strict import says

NB, SEED = 2000, 954100
PROFILES = ["STRUCTURE", "AMBIGUOUS", "BINDING", "DEPLOYMENT"]
# The paper's goal-to-fold assignment (scikit-learn 1.7.2 GroupKFold(5) under numpy 1.26.4, on a CPU without AVX-512, on the
# 212 goals with a forced omission). GroupKFold orders goals by size and breaks ties with numpy's default sort, whose tie order
# differs between numpy versions and CPUs, so the assignment is frozen here: with numpy 2.2, or numpy 1.26.4 on an AVX-512 CPU,
# only 52 to 54 of the 212 goals keep their fold and the AUROCs move by up to .014. Fold k holds the goals of PAPER_FOLDS[k].
PAPER_FOLDS = [
    [991362, 991669, 991809, 992164, 992166, 992456, 992608, 992725, 993911, 994008, 994860, 995553, 995776, 995952,
     997102, 997376, 998207, 998263, 998307, 999087, 999373, 999438, 1000172, 1000406, 1000413, 1000433, 1001162,
     1001394, 1001603, 1002451, 1002631, 1003088, 1005025, 1006006, 1006537, 1008375, 1008871, 1008987, 1009825,
     1010631, 1010966, 1011028, 1011148],
    [991010, 991063, 991315, 992992, 993777, 993952, 994166, 994987, 995059, 995234, 995903, 996468, 997462, 997682,
     999294, 999448, 999493, 1000320, 1000635, 1000916, 1001346, 1001354, 1001546, 1001607, 1002021, 1003131,
     1003599, 1004864, 1005365, 1005884, 1007426, 1007959, 1008028, 1008490, 1008696, 1009060, 1009472, 1009889,
     1010033, 1010987, 1011133, 1011417, 1012282],
    [991628, 991923, 992775, 992777, 994200, 994658, 994752, 995135, 995257, 996072, 996166, 998166, 999138, 999333,
     1000027, 1000416, 1000906, 1001019, 1001153, 1001589, 1002420, 1002772, 1003782, 1004135, 1004283, 1004698,
     1005423, 1006743, 1006869, 1007884, 1008149, 1008901, 1010059, 1010563, 1010783, 1010876, 1011263, 1011362,
     1011757, 1012174, 1012300, 1012602],
    [992226, 992260, 992451, 992883, 993787, 994939, 995554, 996909, 997196, 997271, 997597, 998496, 998825, 998930,
     999393, 1002443, 1002483, 1002503, 1003221, 1003872, 1004766, 1005010, 1005588, 1006790, 1006883, 1006938,
     1008145, 1008788, 1008998, 1009675, 1010151, 1010184, 1010399, 1010580, 1010648, 1010845, 1010890, 1012160,
     1012191, 1012235, 1012268, 1012425],
    [991259, 991806, 993383, 993601, 993824, 994138, 994373, 994872, 995113, 995424, 995458, 996579, 996679, 997147,
     997555, 998736, 999834, 1000166, 1000281, 1001435, 1001590, 1002553, 1003748, 1004263, 1004495, 1004682,
     1004995, 1005503, 1006183, 1006962, 1008130, 1008143, 1008212, 1009003, 1009168, 1009651, 1010915, 1010983,
     1011414, 1011462, 1011573, 1011766],
]


def rows_from_work(models):
    rows = []
    for m in models:
        files = sorted(glob.glob(str(R / f"results/section53/full/{m}/s53_omex_*.jsonl")))
        if not files: print(f"{m}: no slot-forcing rows, skipped")
        for f in files:
            for line in open(f):
                r = json.loads(line)
                if r["phenotype"] != "OMISSION_ONLY" or not SC.is_constraint(r["gold"].get(r["slot"])): continue
                ex = r["arms"]["FORCE_SLOT"]["exec"]; s = r["slot"]; g = r["gold"][s]
                rows.append({"model": m, "goal": r["seed"], "profile": r["profile"], "z": r["z_final"], "p": r["S_post"],
                             "repaired": int(s in ex and (ex[s] == g or says(ex[s], g))),
                             "draft_db": int(r["arms"]["NATIVE"]["db_equiv"]), "forced_db": int(r["arms"]["FORCE_SLOT"]["db_equiv"])})
    return rows


def rows_from_dataset(models, root):
    import pyarrow.parquet as pq
    t = pq.read_table(Path(root) / "omission_profiles/diagnostics.parquet").to_pylist()
    return [{"model": r["model"], "goal": r["goal_id"], "profile": r["profile"].upper(), "z": r["margin"], "p": r["posterior"],
             "repaired": int(r["forcing_repaired"]), "draft_db": int(r["draft_db_equivalent"]), "forced_db": int(r["forced_query_db_equivalent"])}
            for r in t if r["forcing_available"] and r["model"] in models]


def probe_adds(rows, models):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score
    y = np.array([r["repaired"] for r in rows]); g = np.array([r["goal"] for r in rows])
    if len(set(g)) < 5 or len(set(y)) < 2:
        return {"skipped": f"{len(set(g))} goals, {len(set(y))} outcome classes: too few for five-fold cross-validation"}
    z = np.array([r["z"] for r in rows], float); S = np.clip(np.array([r["p"] for r in rows], float), 1e-4, 1 - 1e-4); lg = np.log(S / (1 - S))
    D = np.eye(len(models))[[models.index(r["model"]) for r in rows]][:, 1:]
    feats = {"margin": np.c_[z, D], "margin + probe": np.c_[z, lg, D], "probe": np.c_[lg, D]}
    if D.shape[1]: feats["checkpoint only"] = D
    fold_of = {x: k for k, f in enumerate(PAPER_FOLDS) for x in f}
    if set(g.tolist()) == set(fold_of):                 # the paper's population: its frozen folds
        fold, folds = np.array([fold_of[x] for x in g]), "the paper's (frozen)"
    else:                                               # GroupKFold's greedy rule with a stable tie order
        ug, inv = np.unique(g, return_inverse=True); n = np.bincount(inv); per = np.zeros(5); gf = np.zeros(len(ug), int)
        for i in np.argsort(n, kind="stable")[::-1]:
            gf[i] = int(np.argmin(per)); per[gf[i]] += n[i]
        fold, folds = gf[inv], "GroupKFold rule, stable tie order"
    oof = {}
    for k, X in feats.items():
        p = np.zeros(len(y))
        for f in range(5):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            p[te] = LogisticRegression(C=1.0, max_iter=2000).fit((X[tr] - mu) / sd, y[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
        oof[k] = p
    res = {k: {"auroc": float(roc_auc_score(y, p)), "log_loss": float(log_loss(y, p))} for k, p in oof.items()}
    ug, inv = np.unique(g, return_inverse=True); idx = [np.where(inv == i)[0] for i in range(len(ug))]; rng = np.random.default_rng(SEED); da, dl = [], []
    for _ in range(NB):
        I = np.concatenate([idx[j] for j in rng.integers(0, len(ug), len(ug))])
        if len(set(y[I])) < 2: continue
        da.append(roc_auc_score(y[I], oof["margin + probe"][I]) - roc_auc_score(y[I], oof["margin"][I]))
        dl.append(log_loss(y[I], oof["margin + probe"][I], labels=[0, 1]) - log_loss(y[I], oof["margin"][I], labels=[0, 1]))
    res["margin + probe minus margin"] = {
        "auroc": [res["margin + probe"]["auroc"] - res["margin"]["auroc"], float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
        "log_loss": [res["margin + probe"]["log_loss"] - res["margin"]["log_loss"], float(np.percentile(dl, 2.5)), float(np.percentile(dl, 97.5))]}
    res["goals"] = len(ug); res["folds"] = folds
    return res


def main():
    args = sys.argv[1:]
    out = Path(args.pop(args.index("--out") + 1)) if "--out" in args else None
    if "--out" in args: args.remove("--out")
    data = args.pop(args.index("--dataset") + 1) if "--dataset" in args else None
    if "--dataset" in args: args.remove("--dataset")
    out = out or (Path("forcing_checks.json") if data else R / "results/section53/FORCING_CHECKS.json")   # --dataset: the current directory
    models = args
    if not models: raise SystemExit(__doc__)
    rows = rows_from_dataset(models, data) if data else rows_from_work(models)
    if not rows: raise SystemExit("no forced omissions found")
    if any(r["z"] is None or r["p"] is None for r in rows): raise SystemExit("a forced omission lacks its margin or posterior")
    models = [m for m in models if any(r["model"] == m for r in rows)]
    nonneg = [r for r in rows if r["z"] >= 0]; neg = [r for r in rows if r["z"] < 0]
    res = {"source": f"dataset {data}" if data else "work directory", "models": models, "forced_omissions": len(rows),
           "repair_by_margin": {"nonnegative": [sum(r["repaired"] for r in nonneg), len(nonneg)], "negative": [sum(r["repaired"] for r in neg), len(neg)]},
           "probe_adds_to_margin": probe_adds(rows, models), "database": {}}
    for m in models:
        res["database"][m] = {}
        for pf in PROFILES:
            rs = [r for r in rows if r["model"] == m and r["profile"] == pf]
            if not rs: continue
            lost = sum(r["draft_db"] and not r["forced_db"] for r in rs); gained = sum(r["forced_db"] and not r["draft_db"] for r in rs)
            res["database"][m][pf] = {"omissions": len(rs), "repaired": sum(r["repaired"] for r in rs), "lost": lost, "gained": gained, "change": (gained - lost) / len(rs)}
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1))
    rb = res["repair_by_margin"]; f = lambda k, n: f"{k / n:.3f} ({k} of {n})" if n else "n/a"
    print(f"{len(rows)} forced omissions; repair {f(*rb['nonnegative'])} for nonnegative margins, {f(*rb['negative'])} for negative ones")
    pa = res["probe_adds_to_margin"]
    if "skipped" in pa: print("cross-validation skipped:", pa["skipped"])
    else:
        print("out-of-fold AUROC: " + ", ".join(f"{k} {v['auroc']:.3f}" for k, v in pa.items() if isinstance(v, dict) and "auroc" in v and k != "margin + probe minus margin"))
        d = pa["margin + probe minus margin"]["auroc"]; print(f"margin + probe minus margin: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
    for m, v in res["database"].items():
        print(m, "  ".join(f"{pf[:4]} n={x['omissions']} lost {x['lost']} gained {x['gained']} change {x['change']:+.3f}" for pf, x in v.items()))
    print("wrote", out)


if __name__ == "__main__":
    main()
