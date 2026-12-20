#!/usr/bin/env python
"""Phase 3: paired vs unpaired statistics from per-instance probe records."""
import json, sys, collections
import numpy as np
from math import comb

BOOT, BSEED = 2000, 954100           # prespecified in v2_e3_localization.py

def mcnemar_exact(b, c):
    """Two-sided exact binomial test on discordant pairs, computed in log space."""
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    from math import lgamma, log, exp
    ln2 = log(2.0)
    terms = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) - n * ln2 for i in range(k + 1)]
    mx = max(terms)
    tail = mx + log(sum(exp(t - mx) for t in terms))
    return float(min(1.0, 2.0 * exp(tail)))

def flat(per_pos, pos):
    """Return dict key -> (ok, nd, dial) plus flat arrays, for one position."""
    ok, nd, dl, ky = [], [], [], []
    for s, r in per_pos[pos].items():
        ok += r["ok"]; nd += r["nd"]; dl += r["dial"]; ky += r["key"]
    return np.array(ok), np.array(nd, dtype=bool), np.array(dl), np.array(ky)

def analyze(path):
    d = json.load(open(path)); m, L = d["model"], d["layer"]
    pp = d["per_pos"]
    okA, ndA, dlA, kyA = flat(pp, "MENTION_MEAN")
    okL, ndL, dlL, kyL = flat(pp, "MENTION_LAST")
    okB, ndB, dlB, kyB = flat(pp, "PRE_k3")
    out = {"model": m, "layer": L}

    # ---- unpaired estimate (each position on its own instances) ----
    out["unpaired"] = {"n_mention": int(len(okA)), "n_pre": int(len(okB)),
        "mention": float(okA[ndA].mean()), "last": float(okL[ndL].mean()),
        "pre": float(okB[ndB].mean()), "gap": float(okA[ndA].mean() - okB[ndB].mean()),
        "n_mention_nd": int(ndA.sum()), "n_pre_nd": int(ndB.sum())}

    # ---- paired population: keys present at BOTH positions ----
    setB = set(kyB.tolist())
    selA = np.array([k in setB for k in kyA])
    posA = {k: i for i, k in enumerate(kyA.tolist())}
    orderA = np.array([posA[k] for k in kyB.tolist()])   # align A to B's order
    pA, pnA, pdA = okA[orderA], ndA[orderA], dlA[orderA]
    pLa = okL[orderA]; pnLa = ndL[np.array([{k:i for i,k in enumerate(kyL.tolist())}[k] for k in kyB.tolist()])]
    pLv = okL[np.array([{k:i for i,k in enumerate(kyL.tolist())}[k] for k in kyB.tolist()])]
    pB, pnB, pdB = okB, ndB, dlB
    assert (pnA == pnB).all(), "non-default mask must agree under pairing"
    nd = pnA
    out["paired"] = {"n": int(len(pB)), "n_nd": int(nd.sum()),
        "mention": float(pA[nd].mean()), "last": float(pLv[nd].mean()),
        "pre": float(pB[nd].mean()), "gap": float(pA[nd].mean() - pB[nd].mean())}

    # ---- instances dropped from the mention arm by pairing ----
    dropA = ~selA
    out["mention_only"] = {"n": int(dropA.sum()), "n_nd": int((ndA & dropA).sum()),
        "mention": float(okA[ndA & dropA].mean()) if (ndA & dropA).any() else None}

    # ---- paired dialogue-level bootstrap (same resample drives both arms) ----
    rng = np.random.default_rng(BSEED)
    u = np.array(sorted(set(pdA.tolist())))
    idx = {x: np.where(pdA == x)[0] for x in u}
    bs = []
    for _ in range(BOOT):
        ds = u[rng.integers(0, len(u), len(u))]
        xi = np.concatenate([idx[x] for x in ds])
        sel = xi[nd[xi]]
        if len(sel): bs.append(pA[sel].mean() - pB[sel].mean())
    out["paired"]["ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    out["paired"]["n_dialogues"] = int(len(u))

    # ---- exact binomial McNemar on paired non-default items ----
    a1, b1 = pA[nd].astype(bool), pB[nd].astype(bool)
    b = int((a1 & ~b1).sum()); c = int((~a1 & b1).sum())
    out["mcnemar"] = {"mention_only_correct": b, "pre_only_correct": c,
        "both_correct": int((a1 & b1).sum()), "neither": int((~a1 & ~b1).sum()),
        "p_exact": mcnemar_exact(b, c)}
    return out

if __name__ == "__main__":
    rows = [analyze(p) for p in sys.argv[1:]]
    json.dump(rows, open("paired_localization_summary.json","w"), indent=1)
    print(f"{'model':11s} {'L':>3s} | {'UNPAIRED':>26s} | {'PAIRED':>26s}")
    print(f"{'':11s} {'':>3s} | {'ment':>7s} {'pre':>7s} {'gap':>8s} | {'ment':>7s} {'pre':>7s} {'gap':>8s}")
    for r in rows:
        u, p = r["unpaired"], r["paired"]
        print(f"{r['model']:11s} {r['layer']:3d} | {u['mention']:7.4f} {u['pre']:7.4f} {u['gap']:+8.4f} | "
              f"{p['mention']:7.4f} {p['pre']:7.4f} {p['gap']:+8.4f}")
