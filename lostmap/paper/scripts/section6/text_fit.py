#!/usr/bin/env python
"""Text selectors, step 3 (CPU): fit a slot-presence classifier on text, with the probe's data and selection rules.

Fit on the probe's 22,083 training sites and labels (texts_train), one L2 strength chosen by mean development cross-entropy
over the 8 slot heads on the 2,441 development sites (grid C in {.001, .01, .1, 1, 10, 100}), then one Platt map per model on
the probe's own calibration turns (texts_simdev_<model>: the 420 simulator development goals). Raw probabilities are written
for every window set.
  --sel bow  tf-idf of word 1-2-grams of the window (min_df 3, sublinear tf), liblinear L2 logistic regression per slot
  --sel enc  the all-mpnet-base-v2 embeddings of text_encode.py, standardized with the training mean and sd, lbfgs L2 logistic
Writes results/section6/text_selectors/sel_<sel>.joblib, sel_<sel>.json (C, development losses, development micro-F1, Platt
map per model) and probs_<sel>_<set>.npy.
usage: text_fit.py --sel bow|enc
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
sys.path.insert(0, str(Path(__file__).parents[1] / "breakpoint"))
import bp_common as C, bp_analyze as A
R = C.R; OUT = R / "results/section6/text_selectors"; CS = (.001, .01, .1, 1., 10., 100.)


def main():
    import joblib
    from joblib import Parallel, delayed
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    ap = argparse.ArgumentParser(); ap.add_argument("--sel", required=True, choices=["bow", "enc"]); a = ap.parse_args()
    if (OUT / f"sel_{a.sel}.json").exists(): raise SystemExit(f"REFUSING_OVERWRITE {OUT / f'sel_{a.sel}.json'}")
    rd = lambda s: [json.loads(l) for l in open(OUT / f"texts_{s}.jsonl")]
    others = sorted(f.name[len("texts_"):-len(".jsonl")] for f in OUT.glob("texts_*.jsonl") if f.name not in ("texts_train.jsonl", "texts_dev.jsonl"))
    SETS = ["train", "dev"] + others; T = {s: rd(s) for s in SETS}; models = [s[len("simdev_"):] for s in others if s.startswith("simdev_")]
    if a.sel == "bow":
        V = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, lowercase=True); X = {"train": V.fit_transform(x["text"] for x in T["train"])}
        for s in SETS[1:]: X[s] = V.transform(x["text"] for x in T[s])
        mk = lambda c: LogisticRegression(C=c, solver="liblinear", max_iter=1000); extra = {"vectorizer": V, "n_features": X["train"].shape[1]}
    else:
        E = {s: np.load(OUT / f"enc_{s}.npy") for s in SETS}; mu, sd = E["train"].mean(0), E["train"].std(0) + 1e-6
        X = {s: (E[s] - mu) / sd for s in SETS}; mk = lambda c: LogisticRegression(C=c, solver="lbfgs", max_iter=2000); extra = {"mu": mu, "sd": sd, "n_features": X["train"].shape[1]}
    Yt = np.array([x["y"] for x in T["train"]]); Yd = np.array([x["y"] for x in T["dev"]])
    def one(j, c): m = mk(c).fit(X["train"], Yt[:, j]); return m.coef_[0], m.intercept_[0]
    raw = lambda W, B, s: 1 / (1 + np.exp(-(np.asarray(X[s] @ W) + B)))
    losses, best, t0 = {}, None, time.time()
    for c in CS:
        Rr = Parallel(n_jobs=8)(delayed(one)(j, c) for j in range(len(C.SLOTS))); W = np.stack([r[0] for r in Rr], 1); B = np.array([r[1] for r in Rr])
        z = np.asarray(X["dev"] @ W) + B; l = float(np.mean(np.logaddexp(0, -z) * Yd + np.logaddexp(0, z) * (1 - Yd))); losses[str(c)] = l
        print(f"  C {c} development loss {l:.5f} {(time.time() - t0) / 60:.1f} min", flush=True)
        if best is None or l < best[0]: best = (l, c, W, B)
    _, c_star, W, B = best; pd_ = raw(W, B, "dev") > .5
    tp, fp, fn = int((pd_ & (Yd == 1)).sum()), int((pd_ & (Yd == 0)).sum()), int((~pd_ & (Yd == 1)).sum())
    meta = {"sel": a.sel, "C": c_star, "dev_losses": losses, "n_train": len(Yt), "n_dev": len(Yd), "dev_microF1_raw>.5": 2 * tp / (2 * tp + fp + fn),
            "dev_counts": [tp, fp, fn], "n_features": int(extra["n_features"]), "platt": {}}
    for m in models:
        pr = raw(W, B, f"simdev_{m}"); s_, y_ = [], []
        for i, r in enumerate(T[f"simdev_{m}"]):
            for s in C.PP.CONSTRAIN.get(r["dom"], ()):
                if s in C.SLOTS: s_.append(pr[i, C.SLOTS.index(s)]); y_.append(int(s in r["gold"]))
        meta["platt"][m] = {"ab": A.platt(s_, y_), "n_turns": len(T[f"simdev_{m}"]), "n_items": len(y_), "auroc": A.auroc(s_, y_)}
    for s in SETS[1:]: np.save(OUT / f"probs_{a.sel}_{s}.npy", raw(W, B, s).astype(np.float32))
    joblib.dump({"W": W, "B": B, **extra}, OUT / f"sel_{a.sel}.joblib"); (OUT / f"sel_{a.sel}.json").write_text(json.dumps(meta, indent=1))
    print("TEXT_FIT_DONE", json.dumps({k: meta[k] for k in ("C", "dev_microF1_raw>.5", "platt")}), flush=True)


if __name__ == "__main__":
    main()
