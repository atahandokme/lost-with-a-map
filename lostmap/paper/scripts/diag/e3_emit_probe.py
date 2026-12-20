#!/usr/bin/env python
"""Fit the frozen E3 value probe (v2_e3_paired_localization.fit_predict, same layer, seed, epochs) at three positions on the
IDENTICAL PRE_k3 instance set: MENTION_MEAN, PRE_k3 (decision site), EMIT_k3 (value-emission position). Reports accuracy,
non-default accuracy, dialogue bootstrap CIs of EMIT - PRE, and exact McNemar. Output: results/diag/E3_EMIT_{model}.json"""
import argparse, json, sys, collections
from math import lgamma, log, exp
def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    lc = lambda n, k: lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
    return min(1.0, 2 * sum(exp(lc(n, k) + n * log(.5)) for k in range(0, min(b, c) + 1)))
import numpy as np
from pathlib import Path
import importlib.util as iu
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2])); sys.path.insert(0, str(R / "src"))
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
PL = _L("e3pair", R / "scripts/v2_e3_paired_localization.py"); DAT, V2, ART = PL.DAT, PL.V2, PL.ART
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--layer", type=int, default=None)
ap.add_argument("--min-instances", default=None, help="smoke runs only: per-slot floors TRAIN,DEV (default 150,30)"); a = ap.parse_args()
if a.min_instances: PL.MIN_TRAIN, PL.MIN_DEV = (int(x) for x in a.min_instances.split(","))
import torch; dev = "cuda" if torch.cuda.is_available() else "cpu"
L = a.layer if a.layer is not None else PL.ANCHOR[a.model]; D = V2 / a.model
lab = np.load(ART / "labels.npz", allow_pickle=True); vocab = json.loads(str(lab["vocab"])); steps = [json.loads(l) for l in open(DAT / "steps.jsonl")]
mm, mv = PL.load_shards(D, "mentions_shard*.npz", {f"MENTION_MEAN_L{L}"}); pm, pv = PL.load_shards(D, "pre_shard*.npz", {f"PRE_L{L}"})
em, ev = PL.load_shards(D, "emit_k3_shard*.npz", {f"EMIT_L{L}"}); inst, _ = PL.build_inst(mm, pm, vocab, steps)
emit_idx = {(m["dialogue"], m["k"], m["slot"], m["value"]): i for i, m in enumerate(em)}
ment_idx = {}
for i, m in enumerate(mm): ment_idx.setdefault((m["dialogue"], m["slot"], m["value"]), i)
X = {"MENTION_MEAN": mv[f"MENTION_MEAN_L{L}"].astype(np.float32), "PRE_k3": pv[f"PRE_L{L}"].astype(np.float32), "EMIT_k3": ev[f"EMIT_L{L}"].astype(np.float32)}
maj = {}
for s in vocab:
    tr = [c for _, c, sp, _, _ in inst.get(("MENTION_MEAN", s), []) if sp == "train"]
    if tr: maj[s] = int(np.bincount(tr, minlength=len(vocab[s])).argmax())
res = {"model": a.model, "layer": L, "slots": {}, "n_emit_rows": len(em)}; per = {p: {} for p in X}
for s in vocab:
    items = inst.get(("PRE_k3", s), [])
    rows = []   # (pre_i, emit_i, ment_i, cls, split, dialogue)
    for i, c, sp, d, key in items:
        e = emit_idx.get((d, pm[i]["k"], s, key[2])); m_ = ment_idx.get(key)
        if e is None or m_ is None: continue
        rows.append((i, e, m_, c, sp, d))
    tr = [r for r in rows if r[4] == "train"]; de = [r for r in rows if r[4] == "dev"]
    if len(tr) < PL.MIN_TRAIN or len(de) < PL.MIN_DEV or len(vocab[s]) < 2 or s not in maj: continue
    yde = np.array([r[3] for r in de]); ytr = np.array([r[3] for r in tr]); dial = np.array([r[5] for r in de])
    for p, col in (("MENTION_MEAN", 2), ("PRE_k3", 0), ("EMIT_k3", 1)):
        ok = PL.fit_predict(X[p][[r[col] for r in tr]], ytr, X[p][[r[col] for r in de]], yde, len(vocab[s]), torch, dev)
        per[p][s] = {"ok": np.asarray(ok), "nd": yde != maj[s], "dial": dial}
    res["slots"][s] = {"n_train": len(tr), "n_dev": len(de)}
    print(f"  {s:22s} train {len(tr):5d} dev {len(de):4d}  " + "  ".join(f"{p} {per[p][s]['ok'].mean():.3f}" for p in X), flush=True)
def pooled(p, nd_only):
    ok = np.concatenate([v["ok"][v["nd"]] if nd_only else v["ok"] for v in per[p].values()]); return ok
def dials(p, nd_only): return np.concatenate([v["dial"][v["nd"]] if nd_only else v["dial"] for v in per[p].values()])
rng = np.random.default_rng(PL.SEED)
for nd in (False, True):
    tag = "nondefault" if nd else "all"; acc = {p: float(pooled(p, nd).mean()) for p in X}; n = int(len(pooled("PRE_k3", nd)))
    okP, okE, okM = pooled("PRE_k3", nd), pooled("EMIT_k3", nd), pooled("MENTION_MEAN", nd); dl = dials("PRE_k3", nd); ud = np.unique(dl)
    gi = {d: np.where(dl == d)[0] for d in ud}; bs = []
    for _ in range(PL.BOOT):
        pick = rng.choice(ud, len(ud)); sel = np.concatenate([gi[d] for d in pick]); bs.append(okE[sel].mean() - okP[sel].mean())
    b = int(((okE == 1) & (okP == 0)).sum()); c = int(((okE == 0) & (okP == 1)).sum())
    res[tag] = {"n": n, "acc": acc, "emit_minus_pre": acc["EMIT_k3"] - acc["PRE_k3"], "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "mention_minus_emit": acc["MENTION_MEAN"] - acc["EMIT_k3"], "mcnemar_b_c": [b, c], "mcnemar_p": mcnemar_exact(b, c)}
    print(f"{a.model} [{tag}] n={n}  mention {acc['MENTION_MEAN']:.3f}  decision-site {acc['PRE_k3']:.3f}  emission {acc['EMIT_k3']:.3f}  emit-pre {res[tag]['emit_minus_pre']:+.3f} {res[tag]['ci']}  McNemar p={res[tag]['mcnemar_p']:.2e}")
Path(R / "results/diag").mkdir(exist_ok=True); json.dump(res, open(R / f"results/diag/E3_EMIT_{a.model}.json", "w"), indent=1); print("E3_EMIT_DONE", a.model)
