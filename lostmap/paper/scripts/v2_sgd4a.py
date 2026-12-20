#!/usr/bin/env python
"""SGD-4A: append. Is the OLD value still readable at its old historical site after the
rebind, while the NEW value is readable at its new site?

Forced choice between the event's own two values, so chance is exactly 0.5 and the two
candidates are matched on service, slot and dialogue. Each event contributes both sites,
so v_old is the target at the old site and the distractor at the new site (and vice
versa). Any systematic property of old-vs-new values therefore cancels by construction.
"""
import argparse, json, collections
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
import importlib.util as iu, sys
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
SGD = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + "/sgd"))
OUT = R / "results" / "belief_v2" / "sgd"
SEED = 954100; NBOOT = 2000; NCTRL = 20

def load_vecs(m):
    ho, hn, hp, meta = [], [], [], []
    files = sorted(SGD.glob(f"sgd4s_vec_{m}_shard*.npz"))      # the paper's runs: shards 0 to 3; a smoke run may hold fewer
    assert files, f"no sgd4s_vec_{m}_shard*.npz under {SGD}"
    for f in files:
        z = np.load(f, allow_pickle=True)
        ho.append(z["h_old"].astype(np.float32)); hn.append(z["h_new"].astype(np.float32))
        hp.append(z["h_pre"].astype(np.float32)); meta += [json.loads(s) for s in z["meta"]]
    return np.concatenate(ho), np.concatenate(hn), np.concatenate(hp), meta

def value_emb(model_key, vals):
    """Mean-pooled frozen input embedding of each value string, L2 normalized."""
    import belief_models as BM
    B = BM.load(model_key)
    E = B.model.get_input_embeddings().weight.detach().float()
    out = []
    for v in vals:
        ids = B.tok(v, add_special_tokens=False)["input_ids"]
        if not ids: ids = [B.tok.unk_token_id or 0]
        out.append(E[torch.tensor(ids, device=E.device)].mean(0).cpu().numpy())
    A = np.stack(out); return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)

def fit_probe(X, Tgt, Dis, dev, dim_out, epochs=300):
    """Linear map to value space, softmax over the event's own two candidates."""
    mu, sg = X.mean(0), X.std(0) + 1e-6
    A = torch.tensor((X - mu) / sg, device=dev)
    T = torch.tensor(Tgt, device=dev); D = torch.tensor(Dis, device=dev)
    W = nn.Linear(A.shape[1], dim_out).to(dev)
    o = torch.optim.AdamW(W.parameters(), lr=1e-3, weight_decay=1e-3)
    for _ in range(epochs):
        o.zero_grad()
        P = F.normalize(W(A), dim=-1)
        s = torch.stack([(P * T).sum(-1), (P * D).sum(-1)], -1) * 10.0
        F.cross_entropy(s, torch.zeros(len(A), dtype=torch.long, device=dev)).backward(); o.step()
    return W, mu, sg

def score(W, mu, sg, X, Tgt, Dis, dev):
    """Per-row 1.0 when the target value outscores the distractor."""
    with torch.no_grad():
        P = F.normalize(W(torch.tensor((X - mu) / sg, device=dev)), dim=-1)
        st = (P * torch.tensor(Tgt, device=dev)).sum(-1)
        sd = (P * torch.tensor(Dis, device=dev)).sum(-1)
    return (st > sd).float().cpu().numpy()

def boot(per_row, dlg, rng):
    """Dialogue-level bootstrap CI over a vector of per-event correctness."""
    groups = collections.defaultdict(list)
    for i, d in enumerate(dlg): groups[d].append(i)
    keys = list(groups); idx = [np.array(groups[k]) for k in keys]
    draws = np.empty(NBOOT)
    for b in range(NBOOT):
        pick = rng.integers(0, len(keys), len(keys))
        draws[b] = per_row[np.concatenate([idx[p] for p in pick])].mean()
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
    dev = "cuda"; torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    HO, HN, HP, meta = load_vecs(a.model)
    print(f"  {a.model}: {len(meta)} events", flush=True)
    vals = sorted({m["v_old"] for m in meta} | {m["v_new"] for m in meta})
    EMB = value_emb(a.model, vals); vi = {v: i for i, v in enumerate(vals)}
    io = np.array([vi[m["v_old"]] for m in meta]); iN = np.array([vi[m["v_new"]] for m in meta])
    Eo, En = EMB[io], EMB[iN]
    dlg = np.array([m["event_id"].split("|")[0] for m in meta])
    ud = sorted(set(dlg)); rng.shuffle(ud); cut = int(.6 * len(ud))
    fitd, vald = set(ud[:cut]), set(ud[cut:])
    f = np.array([i for i, d in enumerate(dlg) if d in fitd])
    v = np.array([i for i, d in enumerate(dlg) if d in vald])
    print(f"  fit {len(f)} events / {len(fitd)} dlg   val {len(v)} events / {len(vald)} dlg", flush=True)

    # Train on both sites: target is the value actually mentioned there.
    Xf = np.concatenate([HO[f], HN[f]]); Tf = np.concatenate([Eo[f], En[f]]); Df = np.concatenate([En[f], Eo[f]])
    W, mu, sg = fit_probe(Xf, Tf, Df, dev, EMB.shape[1])

    res = {"model": a.model, "n_events": len(meta), "n_fit": len(f), "n_val": len(v),
           "n_dlg_val": len(vald), "chance": 0.5, "sites": {}, "controls": {}, "strata": {}}
    rows = {"old_site": score(W, mu, sg, HO[v], Eo[v], En[v], dev),
            "new_site": score(W, mu, sg, HN[v], En[v], Eo[v], dev),
            "pre_prefers_new": score(W, mu, sg, HP[v], En[v], Eo[v], dev)}
    for k, r in rows.items():
        lo, hi = boot(r, dlg[v], np.random.default_rng(SEED))
        res["sites"][k] = {"acc": float(r.mean()), "ci": [lo, hi], "n": int(len(r))}
        print(f"    {k:16s} {r.mean():.3f}  [{lo:.3f}, {hi:.3f}]", flush=True)

    # Control: replace the distractor with a value drawn from an unrelated event. A probe
    # reading value content still wins; one exploiting a site cue does not change.
    for site, X, T in (("old_site", HO, Eo), ("new_site", HN, En)):
        accs = []
        for c in range(NCTRL):
            g = np.random.default_rng(SEED + c)
            perm = g.permutation(len(v))
            keep = perm != np.arange(len(v))
            accs.append(score(W, mu, sg, X[v][keep], T[v][keep], EMB[g.integers(0, len(vals), keep.sum())], dev).mean())
        res["controls"][f"{site}_random_distractor"] = {"mean": float(np.mean(accs)),
                                                        "min": float(np.min(accs)), "max": float(np.max(accs)),
                                                        "n_draws": NCTRL}
        print(f"    ctrl {site:10s} random-distractor {np.mean(accs):.3f} "
              f"[min {np.min(accs):.3f}, max {np.max(accs):.3f}] over {NCTRL} draws", flush=True)

    # Cross-site generalization: fit on one site only, test on the other.
    Wo, muo, sgo = fit_probe(HO[f], Eo[f], En[f], dev, EMB.shape[1])
    Wn, mun, sgn = fit_probe(HN[f], En[f], Eo[f], dev, EMB.shape[1])
    res["controls"]["fit_new_test_old"] = float(score(Wn, mun, sgn, HO[v], Eo[v], En[v], dev).mean())
    res["controls"]["fit_old_test_new"] = float(score(Wo, muo, sgo, HN[v], En[v], Eo[v], dev).mean())
    print(f"    cross-site: fit-new/test-old {res['controls']['fit_new_test_old']:.3f}   "
          f"fit-old/test-new {res['controls']['fit_old_test_new']:.3f}", flush=True)

    # Persistence: stratify by OLD-value distance, not new-value distance.
    ko = np.array([m["k_old"] for m in meta])[v]
    for lab, lo_, hi_ in (("k1_2", 1, 2), ("k3_5", 3, 5), ("k6plus", 6, 999)):
        s = (ko >= lo_) & (ko <= hi_)
        if s.sum() < 15: continue
        d = {"n": int(s.sum())}
        for k, r in rows.items():
            lo, hi = boot(r[s], dlg[v][s], np.random.default_rng(SEED))
            d[k] = {"acc": float(r[s].mean()), "ci": [lo, hi]}
        res["strata"][lab] = d
        print(f"    {lab:7s} n={d['n']:4d}  old {d['old_site']['acc']:.3f}  "
              f"new {d['new_site']['acc']:.3f}  pre->new {d['pre_prefers_new']['acc']:.3f}", flush=True)
    json.dump(res, open(OUT / f"sgd4a_{a.model}.json", "w"), indent=1)
    print("SGD4A_DONE")

if __name__ == "__main__": main()
