#!/usr/bin/env python
"""SGD-2/3: historical value localization and distance-stratified retention.

Same probe protocol at two sites: the frozen current PRE, and the token span of the value's most
recent literal mention. Only rows with a reliably anchored mention are used.
"""
import argparse, json, collections
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
SGD = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + "/sgd"))
OUT = Path(__file__).resolve().parents[1] / "results" / "belief_v2" / "sgd"
SEED = 954100

def load(m, sp):
    P, Mn, M = [], [], []
    for sh in (0, 1):
        z = np.load(SGD / f"cache_{m}_{sp}_shard{sh}.npz", allow_pickle=True)
        P.append(z["PRE"].astype(np.float32)); Mn.append(z["MEN"].astype(np.float32))
        M += [json.loads(s) for s in z["meta"]]
    return np.concatenate(P), np.concatenate(Mn), M

def probe(Xf, yf, Xv, yv, dev, epochs=80):
    mu, sg = Xf.mean(0), Xf.std(0) + 1e-6
    A = torch.tensor((Xf - mu) / sg, device=dev, dtype=torch.float32)
    B = torch.tensor((Xv - mu) / sg, device=dev, dtype=torch.float32)
    W = nn.Linear(A.shape[1], int(max(yf.max(), yv.max())) + 1).to(dev)
    t = torch.tensor(yf, device=dev).long()
    o = torch.optim.AdamW(W.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        o.zero_grad(); F.cross_entropy(W(A), t).backward(); o.step()
    with torch.no_grad(): return float((W(B).argmax(-1).cpu().numpy() == yv).mean())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
    dev = "cuda"; torch.manual_seed(SEED); np.random.seed(SEED)
    Pf, Nf, Mf = load(a.model, "fit"); Pv, Nv, Mv = load(a.model, "val")
    vocab = collections.defaultdict(collections.Counter)
    for m in Mf:
        if m["men_ok"] and m["men_slot"]: vocab[f'{m["service"]}-{m["men_slot"]}'][m["V"][m["men_slot"]]] += 1
    vv = {k: sorted(c) for k, c in vocab.items() if len(c) >= 2 and sum(c.values()) >= 60}
    print(f"  {a.model}: {len(vv)} anchored V-slots; fit men_ok {np.mean([m['men_ok'] for m in Mf]):.3f}", flush=True)
    res = {"model": a.model, "slots": {}}
    tot = collections.Counter(); acc = collections.defaultdict(lambda: [0.0, 0])
    for key, vals in vv.items():
        sv, sl = key.rsplit("-", 1); vi = {v: i for i, v in enumerate(vals)}
        fi = [j for j, m in enumerate(Mf) if m["men_ok"] and m["men_slot"] == sl and m["service"] == sv and m["V"].get(sl) in vi]
        vj = [j for j, m in enumerate(Mv) if m["men_ok"] and m["men_slot"] == sl and m["service"] == sv and m["V"].get(sl) in vi]
        if len(fi) < 60 or len(vj) < 20: continue
        yf = np.array([vi[Mf[j]["V"][sl]] for j in fi]); yv = np.array([vi[Mv[j]["V"][sl]] for j in vj])
        maj = collections.Counter(yv).most_common(1)[0][1] / len(yv)
        s_pre = probe(Pf[fi], yf, Pv[vj], yv, dev)
        s_men = probe(Nf[fi], yf, Nv[vj], yv, dev)
        res["slots"][key] = {"n_fit": len(fi), "n_val": len(vj), "majority": maj, "pre": s_pre, "men": s_men}
        acc["pre"][0] += s_pre * len(vj); acc["pre"][1] += len(vj)
        acc["men"][0] += s_men * len(vj); acc["men"][1] += len(vj)
        acc["maj"][0] += maj * len(vj); acc["maj"][1] += len(vj)
        # distance strata
        for lab, lo, hi in (("k1_2", 1, 2), ("k3_5", 3, 5), ("k6plus", 6, 999)):
            fk = [j for j in fi if Mf[j]["men_dist"] is not None and lo <= Mf[j]["men_dist"] <= hi]
            vk = [j for j in vj if Mv[j]["men_dist"] is not None and lo <= Mv[j]["men_dist"] <= hi]
            if len(fk) < 40 or len(vk) < 15: continue
            yfk = np.array([vi[Mf[j]["V"][sl]] for j in fk]); yvk = np.array([vi[Mv[j]["V"][sl]] for j in vk])
            acc[f"pre_{lab}"][0] += probe(Pf[fk], yfk, Pv[vk], yvk, dev) * len(vk); acc[f"pre_{lab}"][1] += len(vk)
            acc[f"men_{lab}"][0] += probe(Nf[fk], yfk, Nv[vk], yvk, dev) * len(vk); acc[f"men_{lab}"][1] += len(vk)
            acc[f"maj_{lab}"][0] += (collections.Counter(yvk).most_common(1)[0][1] / len(yvk)) * len(vk); acc[f"maj_{lab}"][1] += len(vk)
    g = lambda k: acc[k][0] / acc[k][1] if acc[k][1] else float("nan")
    res["pooled"] = {"n_slots": len(res["slots"]), "n_val": acc["pre"][1],
                     "majority": g("maj"), "pre": g("pre"), "men": g("men"), "gap": g("men") - g("pre")}
    res["strata"] = {lab: {"majority": g(f"maj_{lab}"), "pre": g(f"pre_{lab}"), "men": g(f"men_{lab}"),
                           "n": acc[f"pre_{lab}"][1]} for lab in ("k1_2", "k3_5", "k6plus")}
    print(f"  POOLED over {res['pooled']['n_slots']} slots, n_val={res['pooled']['n_val']}")
    print(f"    majority {res['pooled']['majority']:.3f}   PRE {res['pooled']['pre']:.3f}   MENTION {res['pooled']['men']:.3f}   gap {res['pooled']['gap']:+.3f}")
    for lab, d in res["strata"].items():
        print(f"    {lab:7s} n={d['n']:5d}  majority {d['majority']:.3f}  PRE {d['pre']:.3f}  MENTION {d['men']:.3f}  gap {d['men']-d['pre']:+.3f}")
    json.dump(res, open(OUT / f"sgd2_localize_{a.model}.json", "w"), indent=1)
    print("SGD2_DONE")

if __name__ == "__main__": main()
