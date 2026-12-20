#!/usr/bin/env python
"""E3: position by layer localization of exact value bindings.

Where does the identity of a stated value live? One multinomial probe per slot over that slot's value
classes, fit on train instances at a given position and layer, evaluated on dev. Positions run from
the value's own token span through the pre-response position several turns later. Layer 0 is the
input embedding and is the lexical-position sanity check.

Primary measurement is the full hidden state on NON-DEFAULT values, with all values secondary, and
the three frozen value strata reported separately. Primary statistic per model:

    delta_local = Acc(mention span) - Acc(pre-response, k >= 3)

with a dialogue-level bootstrap. Probes never see evaluation dialogues.
"""
import argparse, json, collections, sys
import numpy as np
from pathlib import Path
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1])); sys.path.insert(0, str(R / "src"))
from latent_geometry import paths as lg  # noqa
DAT = lg.local_data_root() / "bs1_belief_state"; V2 = lg.local_data_root() / "belief_v2"
ART = lg.local_data_root() / "belief"; OUT = R / "results" / "belief_v2"; OUT.mkdir(exist_ok=True)
MIN_TRAIN, MIN_DEV = 150, 30; EPOCHS, LR, WD, SEED, BOOT = 60, 5e-3, 1e-4, 0, 2000
BUCKETS = [("k0", 0, 0), ("k1", 1, 1), ("k2", 2, 2), ("k3", 3, 3), ("k45", 4, 5), ("k6+", 6, 99)]
POSITIONS = ["MENTION_MEAN", "MENTION_LAST", "USRLAST"] + [f"PRE_{n}" for n, _, _ in BUCKETS]
STRATUM = {"area": "categorical", "pricerange": "categorical", "food": "categorical", "type": "categorical",
           "internet": "categorical", "parking": "categorical", "day": "categorical", "bookday": "categorical",
           "department": "categorical", "name": "entity", "departure": "entity", "destination": "entity",
           "leaveat": "time", "arriveby": "time", "booktime": "time", "stars": "numeric",
           "bookpeople": "numeric", "bookstay": "numeric"}

def stratum(slot):
    s = STRATUM.get(slot.split("-", 1)[1], "other")
    return "time/numeric" if s in ("time", "numeric") else ("entity/location" if s == "entity" else s)

def canon(v): return v[0].strip().lower() if isinstance(v, list) else str(v).strip().lower()

def load_shards(d, pat):
    meta, vecs = [], collections.defaultdict(list)
    for p in sorted(d.glob(pat)):
        z = np.load(p, allow_pickle=True)
        m = [json.loads(x) for x in z["meta"]]
        if not m: continue
        meta += m
        for k in z.files:
            if k != "meta": vecs[k].append(z[k])
    return meta, {k: np.concatenate(v) for k, v in vecs.items()}

def fit_eval(Xtr, ytr, Xde, yde, nclass, torch, dev, maj):
    torch.manual_seed(SEED)
    Xtr = torch.tensor(Xtr, dtype=torch.float32, device=dev); Xde = torch.tensor(Xde, dtype=torch.float32, device=dev)
    m, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr = (Xtr - m) / sd; Xde = (Xde - m) / sd
    yt = torch.tensor(ytr, device=dev)
    W = torch.zeros(Xtr.shape[1], nclass, device=dev, requires_grad=True); b = torch.zeros(nclass, device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=LR, weight_decay=WD)
    for _ in range(EPOCHS):
        loss = torch.nn.functional.cross_entropy(Xtr @ W + b, yt); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): pred = (Xde @ W + b).argmax(1).cpu().numpy()
    return (pred == yde).astype(np.float64), (yde != maj)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--arm", default="FULL")
    ap.add_argument("--rank", type=int, default=512); a = ap.parse_args()
    import torch; dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = V2 / a.model
    lab = np.load(ART / "labels.npz", allow_pickle=True); vocab = json.loads(str(lab["vocab"]))
    mm, mv = load_shards(D, "mentions_shard*.npz"); pm, pv = load_shards(D, "pre_shard*.npz")
    layers = sorted(int(k.rsplit("_L", 1)[1]) for k in pv if k.startswith("PRE_L"))
    hid = pv[f"PRE_L{layers[-1]}"].shape[1]
    P = None if a.arm == "FULL" else np.linalg.qr(np.random.default_rng(954201).standard_normal((hid, a.rank)))[0].astype(np.float32)
    def proj(X): return X.astype(np.float32) if P is None else X.astype(np.float32) @ P
    rows = [json.loads(l) for l in open(DAT / "steps.jsonl")]
    sv = {(r["dialogue"], r["k"]): r["slot_values"] for r in rows}
    mt = {(m["dialogue"], m["slot"], m["value"]): m["mention_turn"] for m in mm}
    pre_idx = {(m["dialogue"], m["k"]): i for i, m in enumerate(pm)}
    split_of = {m["dialogue"]: m["split"] for m in pm}
    inst = collections.defaultdict(list)          # (position, slot) -> (row, class, split, dialogue)
    for i, m in enumerate(mm):
        s, v = m["slot"], m["value"]
        if v not in vocab.get(s, []): continue
        for pos in ("MENTION_MEAN", "MENTION_LAST", "USRLAST"):
            inst[(pos, s)].append((i, vocab[s].index(v), m["split"], m["dialogue"]))
    for (d, k), slots in sv.items():
        if (d, k) not in pre_idx: continue
        i = pre_idx[(d, k)]
        for s, v in slots.items():
            cv = canon(v)
            if cv not in vocab.get(s, []): continue
            t0 = mt.get((d, s, cv))
            if t0 is None or t0 > k: continue
            for nme, lo, hi in BUCKETS:
                if lo <= k - t0 <= hi: inst[(f"PRE_{nme}", s)].append((i, vocab[s].index(cv), split_of[d], d))
    # majority class per slot from train mention instances
    maj = {}
    for s in vocab:
        tr = [c for _, c, sp, _ in inst.get(("MENTION_MEAN", s), []) if sp == "train"]
        if tr: maj[s] = int(np.bincount(tr, minlength=len(vocab[s])).argmax())
    res = {"model": a.model, "arm": a.arm, "layers": layers, "hidden": int(hid), "cells": {}}
    rng = np.random.default_rng(954100)
    print(f"{a.model}: {len(mm)} mention instances, {len(pm)} turns, layers {layers}, hidden {hid}", flush=True)
    keep = {}
    for li in layers:
        Mv = {p: proj(mv[f"{p}_L{li}"]) for p in ("MENTION_MEAN", "MENTION_LAST", "USRLAST")}
        Pv = proj(pv[f"PRE_L{li}"])
        for pos in POSITIONS:
            X = Mv[pos] if pos in Mv else Pv
            ok_all, nd_all, dl_all, st_all, per_slot = [], [], [], [], {}
            for s in vocab:
                items = inst.get((pos, s), [])
                tr = [(i, c) for i, c, sp, _ in items if sp == "train"]
                de = [(i, c, d) for i, c, sp, d in items if sp == "dev"]
                if len(tr) < MIN_TRAIN or len(de) < MIN_DEV or len(vocab[s]) < 2 or s not in maj: continue
                ok, nd = fit_eval(X[[i for i, _ in tr]], np.array([c for _, c in tr]),
                                  X[[i for i, _, _ in de]], np.array([c for _, c, _ in de]), len(vocab[s]), torch, dev, maj[s])
                ok_all.append(ok); nd_all.append(nd); dl_all.append(np.array([d for _, _, d in de])); st_all.append(np.array([stratum(s)] * len(de)))
                per_slot[s] = {"all": float(ok.mean()), "nondefault": float(ok[nd].mean()) if nd.any() else None, "n": len(de)}
            if not ok_all: continue
            ok = np.concatenate(ok_all); nd = np.concatenate(nd_all); dl = np.concatenate(dl_all); st = np.concatenate(st_all)
            cell = {"n": int(len(ok)), "n_slots": len(per_slot), "acc_all": float(ok.mean()),
                    "acc_nondefault": float(ok[nd].mean()) if nd.any() else None,
                    "by_stratum": {t: float(ok[nd & (st == t)].mean()) for t in sorted(set(st.tolist())) if (nd & (st == t)).any()},
                    "per_slot": per_slot}
            res["cells"][f"L{li}|{pos}"] = cell
            keep[(li, pos)] = (ok, nd, dl)
            print(f"  L{li:2d} {pos:14s} all {cell['acc_all']:.4f}  non-default {cell['acc_nondefault'] if cell['acc_nondefault'] is None else round(cell['acc_nondefault'],4)}  "
                  + "  ".join(f"{t} {v:.3f}" for t, v in cell["by_stratum"].items()), flush=True)
    # primary statistic per layer: mention span minus later pre-response, non-default, dialogue bootstrap
    res["delta_local"] = {}
    for li in layers:
        A = keep.get((li, "MENTION_MEAN")); B = keep.get((li, "PRE_k3"))
        if A is None or B is None: continue
        (oa, na, da), (ob, nb, db) = A, B
        ua = np.array(sorted(set(da.tolist()) | set(db.tolist())))
        ia = {d: np.where(da == d)[0] for d in ua}; ib = {d: np.where(db == d)[0] for d in ua}
        bs = []
        for _ in range(BOOT):
            ds = ua[rng.integers(0, len(ua), len(ua))]
            xa = np.concatenate([ia[d] for d in ds]); xb = np.concatenate([ib[d] for d in ds])
            va = oa[xa][na[xa]]; vb = ob[xb][nb[xb]]
            if len(va) and len(vb): bs.append(va.mean() - vb.mean())
        d0 = oa[na].mean() - ob[nb].mean()
        res["delta_local"][f"L{li}"] = {"delta": float(d0), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                        "mention": float(oa[na].mean()), "pre_k3": float(ob[nb].mean())}
        print(f"  delta_local L{li}: mention {oa[na].mean():.4f} minus pre-response k>=3 {ob[nb].mean():.4f} = {d0:+.4f} "
              f"[{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}]", flush=True)
    json.dump(res, open(OUT / f"e3_localization_{a.model}_{a.arm}.json", "w"), indent=1)
    print("E3_DONE")

if __name__ == "__main__": main()
