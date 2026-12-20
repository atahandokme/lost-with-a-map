#!/usr/bin/env python
"""Multi-domain extension, step 4 (CPU): the text heads of SAC-MD-Text, on the same labels as md_fit.py.

  md_text_fit.py

Word 1-2-gram presence features (min_df 3) of the 64-line window, one liblinear logistic regression per output, C in
{.001, .01, .1, 1, 10, 100} per head family by dev loss, Platt map on all dev turns. Test turns are not read.
Writes results/multidomain/readouts/text_md.joblib, text_md.json and text_md_dev.npz (raw dev scores in manifest order).
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import md_common as M
import numpy as np, joblib
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
import bp_analyze as A
CS = (.001, .01, .1, 1., 10., 100.)


def main():
    od = M.OUT / "readouts"; od.mkdir(parents=True, exist_ok=True)
    if (od / "text_md.json").exists(): raise SystemExit(f"{od / 'text_md.json'} exists; refusing to overwrite")
    ctxw = lambda r: "\n".join(M.window(r["context_text"]))
    Tr, De = M.manifest("train"), M.manifest("dev")
    G = lambda rows: [M.split_gold(r["golds"])[0] for r in rows]; Gt, Gd = G(Tr), G(De)
    Y = {"dom": lambda g: [int(d in g) for d in M.DOMS], "dq": lambda g: [int(s in g.get(d, {})) for d, s in M.DQ]}
    V = CountVectorizer(ngram_range=(1, 2), min_df=3, binary=True, lowercase=True); Xt = V.fit_transform(ctxw(r) for r in Tr); Xd = V.transform(ctxw(r) for r in De)
    print("features", Xt.shape, flush=True)

    def one(y, c):
        if len(set(y)) < 2: return np.zeros(Xt.shape[1]), (20.0 if y[0] else -20.0)   # constant label (small smoke samples only)
        m = LogisticRegression(C=c, solver="liblinear", max_iter=300).fit(Xt, y); return m.coef_[0], m.intercept_[0]
    out, meta, raw = {"vectorizer": V, "dq": M.DQ, "doms": M.DOMS}, {}, {"step_ids": np.array([r["step_id"] for r in De])}; t0 = time.time()
    for h in ("dom", "dq"):
        yt = np.array([Y[h](g) for g in Gt]); yd = np.array([Y[h](g) for g in Gd]); best = None; losses = {}
        for c in CS:
            Rr = Parallel(n_jobs=8)(delayed(one)(yt[:, j], c) for j in range(yt.shape[1])); W = np.stack([r[0] for r in Rr], 1); B = np.array([r[1] for r in Rr]); z = np.asarray(Xd @ W) + B
            l = float(np.mean(np.logaddexp(0, -z) * yd + np.logaddexp(0, z) * (1 - yd))); losses[c] = l
            print(f"  {h} C {c} dev loss {l:.5f} {(time.time() - t0) / 60:.1f}m", flush=True)
            if best is None or l < best[0]: best = (l, c, W, B, z)
        r_ = 1 / (1 + np.exp(-best[4])); ab = A.platt(r_.ravel(), yd.ravel()); out[f"W_{h}"], out[f"B_{h}"] = best[2], best[3]; raw[h] = r_
        meta[h] = {"C": best[1], "dev_loss": best[0], "losses": {str(k): v for k, v in losses.items()}, "platt": ab, "pooled_auroc": A.auroc(r_.ravel(), yd.ravel())}
    out["meta"] = meta; joblib.dump(out, od / "text_md.joblib"); np.savez_compressed(od / "text_md_dev.npz", **raw)
    json.dump(meta, open(od / "text_md.json", "w"), indent=1)
    print("MD_TEXT_FIT_DONE", json.dumps({h: (meta[h]["C"], meta[h]["pooled_auroc"]) for h in meta}), flush=True)


if __name__ == "__main__":
    main()
