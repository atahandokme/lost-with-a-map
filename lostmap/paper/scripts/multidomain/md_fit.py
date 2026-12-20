#!/usr/bin/env python
"""Multi-domain extension, step 3: the readout heads of SAC-MD on multi-domain labels.

  md_fit.py --model MODEL

On the decision-layer states of the train turns (md_extract.py), standardized: a domain head (3 outputs: the domain has a
constraint other than dontcare) and per-line slot heads (one output per domain-qualified slot). L2 logistic regression by
L-BFGS (200 iterations), L2 strength in {1e-4, 1e-3, 1e-2, 1e-1} by dev loss, Platt map on all dev turns.
Writes results/multidomain/readouts/<model>.npz (weights, standardization), .json (choices, Platt maps, AUROC) and
<model>_dev_raw.npz (raw dev scores in manifest order, read by md_select.py). GPU if available, otherwise CPU.
The fit is not bit-identical to the paper's: the paper fit the heads on a GPU with the training rows in shard order, and this
script reads them in manifest order (row order alone changes the L-BFGS result slightly). Refitting the Qwen-7B-IT heads this
way on CPU gives the same L2 choices and thresholds but changes 36 of the 6,176 SAC-MD test queries (SAC-MD turn exact .089,
not .088); for Llama-8B-IT 7 queries change and no value of Table 43 changes.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import md_common as M
import numpy as np, torch
import bp_analyze as A
C = M.C
LAMS = (1e-4, 1e-3, 1e-2, 1e-1)


def labels(rows):
    dom, dq = [], []
    for r in rows:
        R_, _O = M.split_gold(r["golds"]); dom.append([int(d in R_) for d in M.DOMS]); dq.append([int(s in R_.get(d, {})) for d, s in M.DQ])
    return {"dom": np.array(dom, np.float32), "dq": np.array(dq, np.float32)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
    od = M.OUT / "readouts"; od.mkdir(parents=True, exist_ok=True); stem = od / a.model
    if Path(str(stem) + ".json").exists(): raise SystemExit(f"{stem}.json exists; refusing to overwrite")
    tr, _, Xt, L = M.drafts_and_states(a.model, "train"); de, _, Xd, Ld = M.drafts_and_states(a.model, "dev")
    assert L == Ld and np.isfinite(Xt).all() and np.isfinite(Xd).all()
    Yt, Yd = labels(tr), labels(de); dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-4; xt, xd = torch.tensor((Xt - mu) / sd, device=dev), torch.tensor((Xd - mu) / sd, device=dev)
    out, meta, raw = {"MU": mu, "SD": sd}, {}, {}
    for h in ("dom", "dq"):
        yt, yd = torch.tensor(Yt[h], device=dev), torch.tensor(Yd[h], device=dev); best = None
        for lam in LAMS:
            w = torch.zeros(xt.shape[1], yt.shape[1], device=dev, requires_grad=True); b = torch.zeros(yt.shape[1], device=dev, requires_grad=True)
            opt = torch.optim.LBFGS([w, b], lr=1, max_iter=200, history_size=20, line_search_fn="strong_wolfe")
            lf = lambda x, y: torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y)
            def closure():
                opt.zero_grad(); l_ = lf(xt, yt) + lam * (w ** 2).sum(); l_.backward(); return l_
            opt.step(closure)
            with torch.no_grad(): dl = float(lf(xd, yd))
            print(f"  {h} lambda {lam} dev loss {dl:.5f}", flush=True)
            if best is None or dl < best[0]: best = (dl, lam, w.detach().cpu().numpy(), b.detach().cpu().numpy())
        W, B = best[2], best[3]; r_ = 1 / (1 + np.exp(-(((Xd - mu) / sd) @ W + B))); ab = A.platt(r_.ravel(), Yd[h].ravel())
        out[f"W_{h}"], out[f"B_{h}"] = W, B; raw[h] = r_
        meta[h] = {"lam": best[1], "dev_loss": best[0], "platt": ab, "auroc": [A.auroc(r_[:, j], Yd[h][:, j]) for j in range(r_.shape[1])],
                   "pooled_auroc": A.auroc(r_.ravel(), Yd[h].ravel())}
    np.savez_compressed(str(stem) + ".npz", **out)
    np.savez_compressed(str(stem) + "_dev_raw.npz", step_ids=np.array([r["step_id"] for r in de]), **raw)
    json.dump({"model": a.model, "layer": Ld, "doms": M.DOMS, "dq": M.DQ, "n_train": len(tr), "n_dev": len(de), "heads": meta}, open(str(stem) + ".json", "w"), indent=1)
    print("MD_FIT_DONE", a.model, " ".join(f"{h} pooled AUROC {meta[h]['pooled_auroc']:.4f}" for h in meta), flush=True)


if __name__ == "__main__":
    main()
