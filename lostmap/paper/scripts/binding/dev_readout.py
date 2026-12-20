#!/usr/bin/env python
"""DEV-ONLY training and selection of the preregistered current-binding readout.

Touches the DEV split only. It never reads binding_items_test.jsonl, never runs NAT-UPDATE, and never
performs a causal patch. TEST decoding is a separate, later, separately approved stage.

READOUT, exactly as preregistered:

    s(h, v) = h^T W e_v ,     prediction = argmax over the item's OWN two candidates

so chance is exactly .500, there is no positional class index to learn, and the readout must transfer to
value pairs it never saw. W is low rank, factored as A B^T, and is the only thing trained.

SITE, exactly as frozen elsewhere in this campaign: `belief_models.encode` returns L_b, the token length of
the prompt before the suffix, so `L_b - 1` is the pre-response position. That is the decision site, the same
index `v2_sgd_cache.py` uses for PRE.

LAYER: the frozen belief_models.DEPTHS .71 anchor, and nothing else is extracted, so no layer can be mined.

LAYER INDEXING, stated explicitly because two conventions coexist in this repository and they differ by one.
`belief_models.hs(out, L)` returns `hidden_states[L + 1]`, the output of decoder block L, which is the
MultiWOZ convention used by run_belief_b4_extract, E5 and the NAT-CAUSAL write_hook. `v2_sgd_cache.py`
instead indexes `hidden_states[L]` directly, the output of block L-1. This experiment is MultiWOZ-flavoured
and uses `hs`, the block-L-output convention, and the manifest records which was used so no later comparison
can silently be off by one layer.

e_v, exactly as frozen in the preregistration: mean-pooled INPUT embeddings of the value string, tokenized
with the evaluated model's own tokenizer, add_special_tokens=False, a single leading space, unweighted mean,
no contextualization, no forward pass, computed once and cached.

INNER SPLIT. DEV is split by VALUE PAIR into dev-fit and dev-sel, disjoint, so the selection criterion is
never evaluated on the pairs the weights were fit on. Selection is on dev-sel accuracy restricted to
recency-incongruent items, which is the quantity the primary TEST endpoint measures; ties break toward the
lower rank.

usage: dev_readout.py --model M [--out results/binding/readout]
"""
import argparse, collections, hashlib, json, sys, time
from pathlib import Path
import importlib.util as iu
import numpy as np

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]

SEED = 954100
RANKS = (2, 4, 8, 16, 32, 64, 128, 256, 512)          # frozen E1/SGD-1 rank grid
WDS = (1e-4, 1e-3, 1e-2)                               # anchored on the frozen probe's 1e-4
LR, EPOCHS = 1e-2, 80                                  # frozen probe convention (v2_sgd_localize)
FIT_FRAC = 0.7
from lostmap.registry import analysis_layers  # noqa: E402
ANCHOR = analysis_layers()                             # analysis layer of each checkpoint (Table 2, configs/models.yaml)


def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m
    s.loader.exec_module(m); return m


def value_embedding(backend, value, torch):
    """Frozen: own tokenizer, no specials, ONE leading space, unweighted mean over input embeddings."""
    ids = backend.tok(" " + value, add_special_tokens=False)["input_ids"]
    E = backend.model.get_input_embeddings().weight
    v = E[torch.tensor(ids, device=E.device)].float().mean(0)
    return v.detach().cpu().numpy()


def extract(model, items, backend, torch, layer):
    H = np.zeros((len(items), backend.hidden), dtype=np.float32)
    t0 = time.time()
    for i, it in enumerate(items):
        ids, off, c_off, L_b, base = backend.encode(it["text"])
        o = backend.forward(ids)
        h = backend.hs(o, layer)[0, L_b - 1]
        H[i] = h.float().cpu().numpy()
        if (i + 1) % 250 == 0:
            print(f"    {i+1}/{len(items)}  {(time.time()-t0)/60:.1f} min", flush=True)
    return H


def train_eval(Hf, Cf, Sf, Hv, Cv, Sv, rank, wd, torch, dev, seed=SEED):
    """Factored low-rank W = A B^T, 2AFC cross-entropy over the item's own two candidates."""
    torch.manual_seed(seed)
    dh, de = Hf.shape[1], Cf.shape[1]
    A = torch.nn.Linear(dh, rank, bias=False).to(dev)
    B = torch.nn.Linear(de, rank, bias=False).to(dev)
    opt = torch.optim.AdamW(list(A.parameters()) + list(B.parameters()), lr=LR, weight_decay=wd)
    hf = torch.tensor(Hf, device=dev); cf = torch.tensor(Cf, device=dev); sf = torch.tensor(Sf, device=dev)
    hv = torch.tensor(Hv, device=dev); cv = torch.tensor(Cv, device=dev); sv = torch.tensor(Sv, device=dev)
    tgt = torch.zeros(hf.shape[0], dtype=torch.long, device=dev)
    for _ in range(EPOCHS):
        opt.zero_grad()
        ah = A(hf)
        logits = torch.stack([(ah * B(cf)).sum(-1), (ah * B(sf)).sum(-1)], -1)
        torch.nn.functional.cross_entropy(logits, tgt).backward()
        opt.step()
    with torch.no_grad():
        av = A(hv)
        lv = torch.stack([(av * B(cv)).sum(-1), (av * B(sv)).sum(-1)], -1)
        acc = (lv.argmax(-1) == 0).float().cpu().numpy()
        W = (A.weight.T @ B.weight).detach().cpu().numpy()      # [dh, de]
    return acc, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=str(R / "results" / "binding" / "readout"))
    ap.add_argument("--limit", type=int, default=0, help="smoke test only; never used for a frozen readout")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    items = [json.loads(l) for l in open(R / "results/binding/binding_items_dev.jsonl") if l.strip()]
    if a.limit: items = items[:a.limit]
    layer = ANCHOR[a.model]
    print(f"  {a.model}: {len(items)} DEV items, anchor layer L{layer} (frozen DEPTHS .71)", flush=True)

    BM = _L("bm", R / "scripts" / "belief_models.py")
    backend = BM.load(a.model)
    torch = backend.torch
    dev = "cuda"

    vals = sorted({v for it in items for v in (it["current"], it["stale"])})
    EV = {v: value_embedding(backend, v, torch) for v in vals}
    print(f"  value embeddings: {len(EV)} values, dim {len(next(iter(EV.values())))}", flush=True)

    H = extract(a.model, items, backend, torch, layer)
    C = np.stack([EV[it["current"]] for it in items])
    S = np.stack([EV[it["stale"]] for it in items])

    # inner split by VALUE PAIR, disjoint
    pairs = sorted({tuple(sorted((it["v1"], it["v2"]))) for it in items})
    rng = np.random.default_rng(SEED); rng.shuffle(pairs)
    cut = int(round(FIT_FRAC * len(pairs))); fitp = set(pairs[:cut])
    isfit = np.array([tuple(sorted((it["v1"], it["v2"]))) in fitp for it in items])
    inc = np.array([not it["recency_congruent"] for it in items])
    selmask = (~isfit) & inc
    print(f"  inner split: fit {isfit.sum()} items ({len(fitp)} pairs), "
          f"sel {(~isfit).sum()} items, sel-incongruent {selmask.sum()}", flush=True)

    grid, best = [], None
    for rank in RANKS:
        for wd in WDS:
            acc_all, W = train_eval(H[isfit], C[isfit], S[isfit], H[~isfit], C[~isfit], S[~isfit],
                                    rank, wd, torch, dev)
            sel_inc = acc_all[inc[~isfit]].mean()
            row = {"rank": rank, "weight_decay": wd,
                   "dev_sel_acc_all": float(acc_all.mean()),
                   "dev_sel_acc_recency_incongruent": float(sel_inc),
                   "dev_sel_acc_recency_congruent": float(acc_all[~inc[~isfit]].mean())}
            grid.append(row)
            print(f"    rank {rank:>4} wd {wd:<7} sel_all {row['dev_sel_acc_all']:.4f}  "
                  f"sel_INCONGRUENT {sel_inc:.4f}", flush=True)
            # selection: highest dev-sel recency-incongruent accuracy, ties -> lower rank
            if best is None or (sel_inc, -rank) > (best["dev_sel_acc_recency_incongruent"], -best["rank"]):
                best = dict(row); best["W"] = W

    print(f"\n  SELECTED rank {best['rank']} wd {best['weight_decay']}  "
          f"dev_sel_incongruent {best['dev_sel_acc_recency_incongruent']:.4f}", flush=True)

    # ---- DEV validity checks, all on DEV only --------------------------------------------------------
    W = best["W"]
    sc = (H @ W * C).sum(-1); ss = (H @ W * S).sum(-1)
    pred_ok = (sc > ss)
    checks = {}
    # IN-SAMPLE numbers are labelled as such: W was fit on the dev-fit pairs, so accuracy over all DEV
    # items is optimistic and must never be quoted as a DEV result.
    checks["readout_IN_SAMPLE_all_dev"] = float(pred_ok.mean())
    checks["readout_IN_SAMPLE_incongruent"] = float(pred_ok[inc].mean())
    # HELD-OUT within DEV: value pairs the weights never saw. This is the honest DEV number.
    checks["readout_heldout_sel_all"] = float(pred_ok[~isfit].mean())
    checks["readout_heldout_sel_incongruent"] = float(pred_ok[(~isfit) & inc].mean())
    checks["position_baseline"] = float(np.mean([it["current_position"] == 1 for it in items]))
    checks["recency_baseline_all"] = float(np.mean([it["recency_congruent"] for it in items]))
    checks["recency_baseline_incongruent"] = 0.0
    # bag-of-values: no state at all. identical candidate sets within a twin, so it must be exactly .500
    cnt = collections.Counter()
    for it in items: cnt[(tuple(sorted((it["v1"], it["v2"]))), it["current"])] += 1
    bag = []
    for it in items:
        k = tuple(sorted((it["v1"], it["v2"])))
        bag.append(cnt[(k, it["current"])] / (cnt[(k, it["v1"])] + cnt[(k, it["v2"])]))
    checks["bag_of_values"] = float(np.mean(bag))
    # shuffled supervision: permute which candidate is labelled current
    rs = np.random.default_rng(SEED)
    perm = rs.permutation(len(items))
    Cs, Ss = C.copy(), S.copy()
    flip = rs.random(len(items)) < 0.5
    Cs[flip], Ss[flip] = S[flip], C[flip]
    acc_sh, _ = train_eval(H[isfit], Cs[isfit], Ss[isfit], H[~isfit], Cs[~isfit], Ss[~isfit],
                           best["rank"], best["weight_decay"], torch, dev)
    checks["shuffled_supervision"] = float(acc_sh.mean())
    for k, v in checks.items():
        print(f"    {k:<34} {v:.4f}", flush=True)

    wsha = hashlib.sha256(W.tobytes()).hexdigest()
    cfg = {"model": a.model, "layer": layer, "site": "decision site, L_b - 1 (pre-response)",
           "layer_indexing": "belief_models.hs(out, L) = hidden_states[L+1] = output of decoder block L "
                             "(MultiWOZ convention; NOT the v2_sgd_cache hidden_states[L] convention)",
           "rank": best["rank"], "weight_decay": best["weight_decay"],
           "lr": LR, "epochs": EPOCHS, "seed": SEED, "ranks_grid": list(RANKS), "wd_grid": list(WDS),
           "selection_criterion": "highest dev-sel accuracy on recency-incongruent items; ties -> lower rank"}
    np.savez_compressed(out / f"readout_{a.model}.npz", W=W,
                        values=np.array(vals), EV=np.stack([EV[v] for v in vals]))
    rep = {**cfg, "grid": grid, "dev_checks": checks,
           "weights_sha256": wsha,
           "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
           "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "dev_split_digest": hashlib.sha256(
               open(R / "results/binding/binding_items_dev.jsonl", "rb").read()).hexdigest(),
           "n_dev_items": len(items), "hidden": int(H.shape[1]), "value_dim": int(C.shape[1]),
           "tokenizer": BM.MODELS[a.model]["path"],
           "value_embedding": ("mean-pooled input embeddings, own tokenizer, add_special_tokens=False, "
                               "one leading space, unweighted mean, no contextualization")}
    (out / f"readout_{a.model}.json").write_text(json.dumps(rep, indent=1))
    print(f"\n  weights sha256 {wsha[:32]}")
    print(f"DEV_READOUT_DONE {a.model} -> {out}/readout_{a.model}.json")


if __name__ == "__main__":
    main()
