#!/usr/bin/env python
"""Paired historical-mention vs decision-site exact-value localization.

Replicates scripts/v2_e3_localization.py exactly (same probes, same training
discipline, same bootstrap seed/draws), then restricts BOTH positions to the
instances present at BOTH, joined on (dialogue, slot, canonical value).
"""
import argparse, json, collections, sys
import numpy as np
from pathlib import Path
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1])); sys.path.insert(0, str(R / "src"))
from latent_geometry import paths as lg  # noqa
DAT = lg.local_data_root() / "bs1_belief_state"; V2 = lg.local_data_root() / "belief_v2"
ART = lg.local_data_root() / "belief"
MIN_TRAIN, MIN_DEV = 150, 30; EPOCHS, LR, WD, SEED, BOOT = 60, 5e-3, 1e-4, 0, 2000
BUCKETS = [("k0", 0, 0), ("k1", 1, 1), ("k2", 2, 2), ("k3", 3, 3), ("k45", 4, 5), ("k6+", 6, 99)]
STRATUM = {"area":"categorical","pricerange":"categorical","food":"categorical","type":"categorical",
           "internet":"categorical","parking":"categorical","day":"categorical","bookday":"categorical",
           "department":"categorical","name":"entity","departure":"entity","destination":"entity",
           "leaveat":"time","arriveby":"time","booktime":"time","stars":"numeric",
           "bookpeople":"numeric","bookstay":"numeric"}
from lostmap.registry import analysis_layers  # noqa: E402
ANCHOR = analysis_layers()                             # analysis layer of each checkpoint (Table 2, configs/models.yaml)

def stratum(slot):
    s = STRATUM.get(slot.split("-", 1)[1], "other")
    return "time/numeric" if s in ("time","numeric") else ("entity/location" if s=="entity" else s)

def canon(v): return v[0].strip().lower() if isinstance(v, list) else str(v).strip().lower()

def load_meta(d, pat):
    meta = []
    for p in sorted(d.glob(pat)):
        z = np.load(p, allow_pickle=True)
        meta += [json.loads(x) for x in z["meta"]]
    return meta

def load_shards(d, pat, want):
    """want: set of vector keys to materialise (memory control)."""
    meta, vecs = [], collections.defaultdict(list)
    for p in sorted(d.glob(pat)):
        z = np.load(p, allow_pickle=True)
        m = [json.loads(x) for x in z["meta"]]
        if not m: continue
        meta += m
        for k in z.files:
            if k != "meta" and k in want: vecs[k].append(z[k])
    return meta, {k: np.concatenate(v) for k, v in vecs.items()}

def build_inst(mm, pm, vocab, steps_rows):
    """Exact replication of the original instance construction, plus join keys."""
    sv = {(r["dialogue"], r["k"]): r["slot_values"] for r in steps_rows}
    mt = {(m["dialogue"], m["slot"], m["value"]): m["mention_turn"] for m in mm}
    pre_idx = {(m["dialogue"], m["k"]): i for i, m in enumerate(pm)}
    split_of = {m["dialogue"]: m["split"] for m in pm}
    inst = collections.defaultdict(list)   # (pos, slot) -> (row, class, split, dialogue, key)
    for i, m in enumerate(mm):
        s, v = m["slot"], m["value"]
        if v not in vocab.get(s, []): continue
        key = (m["dialogue"], s, v)
        for pos in ("MENTION_MEAN", "MENTION_LAST", "USRLAST"):
            inst[(pos, s)].append((i, vocab[s].index(v), m["split"], m["dialogue"], key))
    for (d, k), slots in sv.items():
        if (d, k) not in pre_idx: continue
        i = pre_idx[(d, k)]
        for s, v in slots.items():
            cv = canon(v)
            if cv not in vocab.get(s, []): continue
            t0 = mt.get((d, s, cv))
            if t0 is None or t0 > k: continue
            key = (d, s, cv)
            for nme, lo, hi in BUCKETS:
                if lo <= k - t0 <= hi:
                    inst[(f"PRE_{nme}", s)].append((i, vocab[s].index(cv), split_of[d], d, key))
    return inst, mt

def fit_predict(Xtr, ytr, Xde, yde, nclass, torch, dev):
    """Byte-identical to v2_e3_localization.fit_eval, but returns per-instance correctness."""
    torch.manual_seed(SEED)
    Xtr = torch.tensor(Xtr, dtype=torch.float32, device=dev); Xde = torch.tensor(Xde, dtype=torch.float32, device=dev)
    m, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr = (Xtr - m) / sd; Xde = (Xde - m) / sd
    yt = torch.tensor(ytr, device=dev)
    W = torch.zeros(Xtr.shape[1], nclass, device=dev, requires_grad=True)
    b = torch.zeros(nclass, device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=LR, weight_decay=WD)
    for _ in range(EPOCHS):
        loss = torch.nn.functional.cross_entropy(Xtr @ W + b, yt); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): pred = (Xde @ W + b).argmax(1).cpu().numpy()
    return (pred == yde).astype(np.float64)

def boot_ci(stat_fn, dials, rng, n=BOOT):
    u = np.array(sorted(dials)); bs = []
    for _ in range(n):
        ds = u[rng.integers(0, len(u), len(u))]
        v = stat_fn(ds)
        if v is not None: bs.append(v)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), bs

def mcnemar_exact(b, c):
    """Two-sided exact binomial test on discordant pairs."""
    from math import comb
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / (2.0 ** n) * 2.0
    return float(min(1.0, p))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--min-instances", default=None, help="smoke runs only: per-slot floors TRAIN,DEV (default 150,30)")
    a = ap.parse_args()
    global MIN_TRAIN, MIN_DEV
    if a.min_instances: MIN_TRAIN, MIN_DEV = (int(x) for x in a.min_instances.split(","))
    import torch; dev = "cuda" if torch.cuda.is_available() else "cpu"
    L = a.layer if a.layer is not None else ANCHOR[a.model]
    D = V2 / a.model
    lab = np.load(ART / "labels.npz", allow_pickle=True); vocab = json.loads(str(lab["vocab"]))
    steps = [json.loads(l) for l in open(DAT / "steps.jsonl")]
    want_m = {f"MENTION_MEAN_L{L}", f"MENTION_LAST_L{L}"}
    mm, mv = load_shards(D, "mentions_shard*.npz", want_m)
    pm, pv = load_shards(D, "pre_shard*.npz", {f"PRE_L{L}"})
    inst, _ = build_inst(mm, pm, vocab, steps)
    maj = {}
    for s in vocab:
        tr = [c for _, c, sp, _, _ in inst.get(("MENTION_MEAN", s), []) if sp == "train"]
        if tr: maj[s] = int(np.bincount(tr, minlength=len(vocab[s])).argmax())

    POS = {"MENTION_MEAN": mv.get(f"MENTION_MEAN_L{L}"), "MENTION_LAST": mv.get(f"MENTION_LAST_L{L}"),
           "PRE_k3": pv.get(f"PRE_L{L}")}
    per_pos = {}
    for pos, X in POS.items():
        X = X.astype(np.float32)
        recs = {}
        for s in vocab:
            items = inst.get((pos, s), [])
            tr = [(i, c) for i, c, sp, _, _ in items if sp == "train"]
            de = [(i, c, d, k) for i, c, sp, d, k in items if sp == "dev"]
            if len(tr) < MIN_TRAIN or len(de) < MIN_DEV or len(vocab[s]) < 2 or s not in maj: continue
            yde = np.array([c for _, c, _, _ in de])
            ok = fit_predict(X[[i for i, _ in tr]], np.array([c for _, c in tr]),
                             X[[i for i, _, _, _ in de]], yde, len(vocab[s]), torch, dev)
            recs[s] = {"ok": ok, "nd": (yde != maj[s]), "dial": np.array([d for _, _, d, _ in de]),
                       "key": [k for _, _, _, k in de], "cls": yde}
        per_pos[pos] = recs
        print(f"  fitted {pos:13s} slots={len(recs)} dev_n={sum(len(r['ok']) for r in recs.values())}", flush=True)

    json.dump({"model": a.model, "layer": L,
               "per_pos": {p: {s: {"ok": r["ok"].tolist(), "nd": r["nd"].tolist(),
                                   "dial": r["dial"].tolist(), "key": ["|".join(k) for k in r["key"]],
                                   "cls": r["cls"].tolist()} for s, r in v.items()} for p, v in per_pos.items()}},
              open(a.out, "w"))
    print("PAIR_PROBE_DONE", a.model, flush=True)

if __name__ == "__main__": main()
