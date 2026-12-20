#!/usr/bin/env python
"""Section 5.2: layerwise frozen probes at SEARCH-PRE (v2), fitted ONLY on recorded MultiWOZ train, hyperparameters
chosen ONLY on recorded dev. Simulator turns are never read here.

Families (every layer l = hidden_states index 0..L):
  DOM   domain, 3-way softmax
  S     gold-active constrained slot, 8 independent logistic heads            (STRUCTURE, "should be active")
  R     requested attribute, 13 independent logistic heads                     (STRUCTURE)
  P     slot emitted in the model's OWN native v2 query, 8 logistic heads      (ACTION / DEPLOYMENT readout)
Features standardized with train mean/sd per layer. Full-batch L-BFGS, L2 in {1e-4, 1e-3, 1e-2, 1e-1} chosen per
(family, layer) by recorded-dev loss. Output: DATA/breakpoint_v2/probes/{model}.npz + a JSON of dev metrics.
usage: LIG_QUERY_PROMPT=v2 bp_fit.py --model qwen7b [--sample]
"""
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import bp_common as C

LAMS = (1e-4, 1e-3, 1e-2, 1e-1)


def load(model, split, src="recorded"):
    fs = sorted(glob.glob(str(C.DATA / src / model / f"rec_{split}_shard*of*.json")),
                key=lambda f: int(f.split("_shard")[1].split("of")[0]))
    rows, arrs = [], []
    for f in fs:
        d = json.load(open(f)); rows += d["rows"]; arrs.append(np.load(f.replace(".json", ".npy"), mmap_mode="r"))
    assert len({json.load(open(f))["meta"]["nshard"] for f in fs}) == 1 and \
        len(fs) == json.load(open(fs[0]))["meta"]["nshard"], f"{model} {split}: incomplete shards"
    return rows, arrs


def labels(rows):
    Y = {"DOM": np.array([C.DOMS.index(r["dom"]) for r in rows]),
         "S": np.array([[int(s in r["cons"]) for s in C.SLOTS] for r in rows], np.float32),
         "R": np.array([[int(q in r["req"]) for q in C.REQS] for r in rows], np.float32),
         "P": np.array([[int(s in r["emitted"]) for s in C.SLOTS] for r in rows], np.float32)}
    return Y


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    ap.add_argument("--sample", action="store_true", help="fit on the small sample written by bp_extract_recorded.py --limit; "
                    "reads and writes under DATA/smoke, apart from the real probes. Proves the path, not a usable probe.")
    a = ap.parse_args(); src = "smoke" if a.sample else "recorded"
    pd = (C.DATA / "smoke" / "probes") if a.sample else (C.DATA / "probes")
    if (pd / f"{a.model}.npz").exists(): raise SystemExit(f"REFUSING_OVERWRITE {pd / (a.model + '.npz')}")
    import torch
    t0 = time.time()
    tr_rows, tr_arr = load(a.model, "train", src); de_rows, de_arr = load(a.model, "dev", src)
    Ytr, Yde = labels(tr_rows), labels(de_rows)
    nL = tr_arr[0].shape[1]; d = tr_arr[0].shape[2]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"meta": {"model": a.model, "n_train": len(tr_rows), "n_dev": len(de_rows), "layers": nL, "d": d,
                    "slots": C.SLOTS, "reqs": C.REQS, "doms": C.DOMS, "lams": LAMS}}
    from lostmap.probes import fit_identity          # which checkpoint this probe belongs to (checked on use)
    out["meta"].update(fit_identity(a.model))
    if out["meta"]["hidden_size"] not in (None, d):
        raise SystemExit(f"features of width {d} do not match {a.model} (hidden size {out['meta']['hidden_size']})")
    W = {f: np.zeros((nL, d, k), np.float32) for f, k in (("DOM", 3), ("S", 8), ("R", len(C.REQS)), ("P", 8))}
    Bv = {f: np.zeros((nL, W[f].shape[2]), np.float32) for f in W}
    MU = np.zeros((nL, d), np.float32); SD = np.zeros((nL, d), np.float32)
    dm = {}
    for l in range(nL):
        Xtr = np.concatenate([np.asarray(x[:, l], np.float32) for x in tr_arr])
        Xde = np.concatenate([np.asarray(x[:, l], np.float32) for x in de_arr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-4
        MU[l], SD[l] = mu, sd
        xt = torch.tensor((Xtr - mu) / sd, device=dev); xd = torch.tensor((Xde - mu) / sd, device=dev)
        for f in ("DOM", "S", "R", "P"):
            yt = torch.tensor(Ytr[f], device=dev); yd = torch.tensor(Yde[f], device=dev)
            K = W[f].shape[2]; best = None
            for lam in LAMS:
                w = torch.zeros(d, K, device=dev, requires_grad=True); b = torch.zeros(K, device=dev, requires_grad=True)
                opt = torch.optim.LBFGS([w, b], lr=1, max_iter=200, history_size=20, line_search_fn="strong_wolfe")
                def loss_fn(x, y):
                    z = x @ w + b
                    return (torch.nn.functional.cross_entropy(z, y.long()) if f == "DOM"
                            else torch.nn.functional.binary_cross_entropy_with_logits(z, y))
                def closure():
                    opt.zero_grad(); L_ = loss_fn(xt, yt) + lam * (w ** 2).sum(); L_.backward(); return L_
                opt.step(closure)
                with torch.no_grad():
                    dl = float(loss_fn(xd, yd))
                if best is None or dl < best[0]: best = (dl, lam, w.detach().cpu().numpy(), b.detach().cpu().numpy())
            W[f][l], Bv[f][l] = best[2], best[3]
            with torch.no_grad():
                zd = xd @ torch.tensor(best[2], device=dev) + torch.tensor(best[3], device=dev)
                if f == "DOM":
                    acc = float((zd.argmax(1) == yd.long()).float().mean()); dm[f"{f}_L{l}"] = {"lam": best[1], "dev_loss": best[0], "dev_acc": acc}
                else:
                    pr = (zd > 0).float(); tp = float((pr * yd).sum()); fp = float((pr * (1 - yd)).sum()); fn = float(((1 - pr) * yd).sum())
                    dm[f"{f}_L{l}"] = {"lam": best[1], "dev_loss": best[0], "dev_microF1": 2 * tp / max(2 * tp + fp + fn, 1)}
        print(f"  layer {l}/{nL-1}: " + "  ".join(f"{f} {dm[f'{f}_L{l}'].get('dev_acc', dm[f'{f}_L{l}'].get('dev_microF1')):.3f}"
                                                for f in ("DOM", "S", "R", "P")) + f"  ({(time.time()-t0)/60:.1f} min)", flush=True)
    pd.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pd / f"{a.model}.npz", MU=MU, SD=SD, **{f"W_{f}": W[f] for f in W}, **{f"B_{f}": Bv[f] for f in Bv})
    out["dev_metrics"] = dm
    (pd / f"{a.model}.json").write_text(json.dumps(out, indent=1))
    print(f"BP_FIT_DONE {a.model}")


if __name__ == "__main__":
    main()
