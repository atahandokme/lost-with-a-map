#!/usr/bin/env python
"""Nonlinear current-binding readout at the decision site, under the SAME protocol as the frozen linear
readout (scripts/binding/dev_readout.py): same DEV items, anchor layer, extraction, value embeddings,
inner split by value pair, selection on dev-sel recency-incongruent accuracy, then one-shot TEST scoring
on binding_items_test.jsonl (COMMIT, 960 items). Two nonlinear families:
  MLP-H : score(h,v) = MLP(h)^T e_v      (nonlinear in the state, same value interface as the linear readout)
  MLP-J : score(h,v) = MLP([h ; e_v])    (jointly nonlinear)
The frozen linear W is scored on the identical extracted TEST states for a like-for-like comparison.
Writes results/diag/mlp_readout_{model}.json only."""
import argparse, json, sys, time, math
from pathlib import Path
import numpy as np
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2])); sys.path.insert(0, str(R / "scripts/binding")); sys.path.insert(0, str(R / "scripts"))
import dev_readout as DR
HID = (64, 256, 1024); WDS = DR.WDS
def wilson(k, n, z=1.96):
    if n == 0: return float("nan"), (float("nan"), float("nan"))
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return p, (c - h, c + h)
def fit_eval(kind, Hf, Cf, Sf, Hv, Cv, Sv, hid, wd, torch, dev, seed=DR.SEED):
    torch.manual_seed(seed); dh, de = Hf.shape[1], Cf.shape[1]
    if kind == "MLP-H": net = torch.nn.Sequential(torch.nn.Linear(dh, hid), torch.nn.ReLU(), torch.nn.Linear(hid, de)).to(dev)
    else: net = torch.nn.Sequential(torch.nn.Linear(dh + de, hid), torch.nn.ReLU(), torch.nn.Linear(hid, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=DR.LR, weight_decay=wd)
    T = lambda x: torch.tensor(x, device=dev)
    hf, cf, sf, hv, cv, sv = map(T, (Hf, Cf, Sf, Hv, Cv, Sv))
    def score(h, c, s):
        if kind == "MLP-H": g = net(h); return (g * c).sum(-1), (g * s).sum(-1)
        return net(torch.cat([h, c], -1)).squeeze(-1), net(torch.cat([h, s], -1)).squeeze(-1)
    tgt = torch.zeros(hf.shape[0], dtype=torch.long, device=dev)
    for _ in range(DR.EPOCHS):
        opt.zero_grad(); a, b = score(hf, cf, sf); loss = torch.nn.functional.cross_entropy(torch.stack([a, b], -1), tgt); loss.backward(); opt.step()
    with torch.no_grad():
        a, b = score(hv, cv, sv); acc = (a > b).float().cpu().numpy()
    return acc, net, score
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-item", default=None, help="also write the linear readout's correctness per test item (JSONL, public item ids)"); a = ap.parse_args()
    items = [json.loads(l) for l in open(R / "results/binding/binding_items_dev.jsonl") if l.strip()]
    test = [json.loads(l) for l in open(R / "results/binding/binding_items_test.jsonl") if l.strip()]
    if a.limit: items, test = items[:a.limit], test[:a.limit]
    layer = DR.ANCHOR[a.model]; BM = DR._L("bm", R / "scripts" / "belief_models.py"); backend = BM.load(a.model); torch = backend.torch; dev = "cuda"
    vals = sorted({v for it in items + test for v in (it["current"], it["stale"])}); EV = {v: DR.value_embedding(backend, v, torch) for v in vals}
    print(f"  {a.model}: {len(items)} dev, {len(test)} test items, layer L{layer}, {len(EV)} values", flush=True)
    H = DR.extract(a.model, items, backend, torch, layer); Ht = DR.extract(a.model, test, backend, torch, layer)
    C = np.stack([EV[it["current"]] for it in items]); S = np.stack([EV[it["stale"]] for it in items])
    Ct = np.stack([EV[it["current"]] for it in test]); St = np.stack([EV[it["stale"]] for it in test])
    pairs = sorted({tuple(sorted((it["v1"], it["v2"]))) for it in items}); rng = np.random.default_rng(DR.SEED); rng.shuffle(pairs)
    cut = int(round(DR.FIT_FRAC * len(pairs))); fitp = set(pairs[:cut])
    isfit = np.array([tuple(sorted((it["v1"], it["v2"])) ) in fitp for it in items]); inc = np.array([not it["recency_congruent"] for it in items])
    tinc = np.array([not it["recency_congruent"] for it in test])
    out = {"model": a.model, "layer": layer, "n_dev": len(items), "n_test": len(test), "families": {}}
    # frozen linear readout on the identical test states
    z = np.load(R / f"results/binding/readout/readout_{a.model}.npz", allow_pickle=True); W = z["W"]
    ok = (np.einsum("id,de,ie->i", Ht, W, Ct) > np.einsum("id,de,ie->i", Ht, W, St))
    def block(ok):
        p, ci = wilson(int(ok.sum()), len(ok)); pi, cii = wilson(int(ok[tinc].sum()), int(tinc.sum())); pc, cic = wilson(int(ok[~tinc].sum()), int((~tinc).sum()))
        return {"test_acc": p, "wilson95": list(ci), "test_acc_incongruent": pi, "wilson95_incongruent": list(cii), "test_acc_congruent": pc}
    out["families"]["LINEAR-frozen"] = {"selected": {"rank": int(z["W"].shape[1]) if W.ndim == 2 else None}, **block(ok)}
    print(f"  LINEAR (frozen W) test acc {ok.mean():.4f}  incongruent {ok[tinc].mean():.4f}", flush=True)
    if a.per_item:   # public ids of binding_pairs: pair i = items 2i (member A) and 2i+1 (member B) in the frozen file order
        rows = []
        for i, (it, c) in enumerate(zip(test, ok)):
            assert it["member"] == ("A" if i % 2 == 0 else "B"), f"item {i} breaks the pair order"
            rows.append({"item_id": f"bind-test-{i // 2:04d}-{it['member'].lower()}", "pair_id": f"bind-test-{i // 2:04d}",
                         "cue_family": it["cue_family"], "recency_congruent": bool(it["recency_congruent"]), "readout_correct": bool(c)})
        Path(a.per_item).parent.mkdir(parents=True, exist_ok=True)
        Path(a.per_item).write_text("".join(json.dumps(r) + "\n" for r in rows)); print("wrote", a.per_item, len(rows), "items", flush=True)
    for kind in ("MLP-H", "MLP-J"):
        grid, best = [], None
        for hid in HID:
            for wd in WDS:
                acc, net, score = fit_eval(kind, H[isfit], C[isfit], S[isfit], H[~isfit], C[~isfit], S[~isfit], hid, wd, torch, dev)
                sel_inc = float(acc[inc[~isfit]].mean()); row = {"hidden": hid, "weight_decay": wd, "dev_sel_acc_all": float(acc.mean()), "dev_sel_acc_recency_incongruent": sel_inc}; grid.append(row)
                print(f"    {kind} hid {hid:>5} wd {wd:<7} sel_all {row['dev_sel_acc_all']:.4f} sel_INC {sel_inc:.4f}", flush=True)
                if best is None or (sel_inc, -hid) > (best["dev_sel_acc_recency_incongruent"], -best["hidden"]): best = dict(row); best["_score"] = score
        with torch.no_grad():
            T = lambda x: torch.tensor(x, device=dev); a_, b_ = best["_score"](T(Ht), T(Ct), T(St)); okm = (a_ > b_).cpu().numpy()
        sel = {k: v for k, v in best.items() if k != "_score"}
        out["families"][kind] = {"selected": sel, "grid": grid, **block(okm)}
        print(f"  {kind}: selected hid {sel['hidden']} wd {sel['weight_decay']} (dev-sel inc {sel['dev_sel_acc_recency_incongruent']:.4f}) -> TEST acc {okm.mean():.4f}  incongruent {okm[tinc].mean():.4f}", flush=True)
    json.dump(out, open(R / f"results/diag/mlp_readout_{a.model}.json", "w"), indent=1); print("MLP_READOUT_DONE", a.model)
if __name__ == "__main__": main()
