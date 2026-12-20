#!/usr/bin/env python
"""Slot forcing under both repair criteria (Section 5.2, Appendix D.2, Tables 24 to 26).

Reads the slot-forcing rows of s53_run.py (results/section53/full/<model>/s53_omex_*.jsonl) and keeps
omissions only: OMISSION_ONLY turns, one row per missing slot whose reference value is a constraint
(a slot whose reference value is dontcare is not an omission).

  listed-variant criterion (the paper's)  the forced slot is in the executed query and its value equals
                                          the reference value or one of its listed wording variants
  strict criterion                        the executed value equals the reference value after the
                                          parser's normalization

Per model and pooled: repairs and omissions per profile under both criteria, and the profile
differences (Deployment minus Structure, Deployment minus Binding, Structure minus Binding) with a
goal-clustered bootstrap (2,000 resamples, seed 954100; the pooled row resamples each shared goal
once, goals in increasing order, and is also given with goals resampled within each checkpoint).
A difference is null when a profile has no omission; nothing is imputed.
--eligibility strict  the sensitivity of Appendix D.2: keep only turns whose stated draft values all equal the
                      reference after the exact scorer's normalization (removes wording variants such as free wifi)
usage: s53_strict.py MODEL [MODEL ...] [--eligibility strict] [--out results/section53/S53_STRICT.json]
"""
import collections, glob, json, re, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "scripts")); import scorer as SC

VARIANTS = {"yes": ("yes", "free", "available", "included"), "no": ("no", "none", "without"), "centre": ("centre", "center", "central"),
            "guesthouse": ("guesthouse", "guest house"), "moderate": ("moderate", "moderately"), "cheap": ("cheap", "budget", "inexpensive"),
            "expensive": ("expensive", "upscale", "pricey")}
PROFILES = ["STRUCTURE", "DEPLOYMENT", "BINDING", "AMBIGUOUS"]; NB, SEED = 2000, 954100


def says(text, v):
    t = str(text).lower(); return any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in VARIANTS.get(str(v).lower(), (str(v).lower(),)))


def contrast(rs, key, a, b):
    seeds = sorted({r["seed"] for r in rs}); ix = {s: i for i, s in enumerate(seeds)}; X = np.zeros((len(seeds), 4))
    for r in rs:
        if r["profile"] == a: X[ix[r["seed"]], 0] += r[key]; X[ix[r["seed"]], 1] += 1
        if r["profile"] == b: X[ix[r["seed"]], 2] += r[key]; X[ix[r["seed"]], 3] += 1
    t = X.sum(0)
    if not t[1] or not t[3]: return None
    I = np.random.default_rng(SEED).integers(0, len(seeds), (NB, len(seeds))); B = X[I].sum(1); ok = (B[:, 1] > 0) & (B[:, 3] > 0)
    d = B[ok, 0] / B[ok, 1] - B[ok, 2] / B[ok, 3]
    return {"difference": float(t[0] / t[1] - t[2] / t[3]), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "omissions": [int(t[1]), int(t[3])], "repaired": [int(t[0]), int(t[2])]}


def contrast_within(rs, key, a, b):
    """Pooled difference with goals resampled within each checkpoint (one generator, checkpoints in sorted order,
    goals in increasing order within a checkpoint; the paper's second pooled interval)."""
    ks = sorted({(r["model"], r["seed"]) for r in rs}); ix = {k: i for i, k in enumerate(ks)}; X = np.zeros((len(ks), 2, 2))
    for r in rs:
        if r["profile"] in (a, b): X[ix[(r["model"], r["seed"])], (a, b).index(r["profile"])] += (r[key], 1)
    T = X.sum(0)
    if not T[0, 1] or not T[1, 1]: return None
    g = np.random.default_rng(SEED); B = 0
    for m in sorted({k[0] for k in ks}):
        I = np.array([i for i, k in enumerate(ks) if k[0] == m]); B = B + X[I][g.integers(0, len(I), (NB, len(I)))].sum(1)
    ok = (B[:, 0, 1] > 0) & (B[:, 1, 1] > 0); d = B[ok, 0, 0] / B[ok, 0, 1] - B[ok, 1, 0] / B[ok, 1, 1]
    return {"difference": float(T[0, 0] / T[0, 1] - T[1, 0] / T[1, 1]), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "omissions": [int(T[0, 1]), int(T[1, 1])], "repaired": [int(T[0, 0]), int(T[1, 0])]}


def strictly_eligible(r):
    """Sensitivity rule of Appendix D.2: every value the draft states equals the reference after the exact scorer's normalization."""
    ref = SC.normalize(r["gold"])
    return all(ref.get(k) == v for k, v in SC.normalize(r["arms"]["NATIVE"]["exec"] or {}).items())


def main():
    args = sys.argv[1:]; out = Path(args.pop(args.index("--out") + 1)) if "--out" in args else R / "results/section53/S53_STRICT.json"
    if "--out" in args: args.remove("--out")
    strict_turns = "--eligibility" in args and args[args.index("--eligibility") + 1] == "strict"
    if "--eligibility" in args: del args[args.index("--eligibility"):args.index("--eligibility") + 2]
    rows = []
    for m in args:
        files = sorted(glob.glob(str(R / f"results/section53/full/{m}/s53_omex_*.jsonl")))
        if not files: print(f"{m}: no slot-forcing rows, skipped"); continue
        for f in files:
            for line in open(f):
                r = json.loads(line)
                if r["phenotype"] != "OMISSION_ONLY" or not SC.is_constraint(r["gold"].get(r["slot"])): continue
                if strict_turns and not strictly_eligible(r): continue
                ex = r["arms"]["FORCE_SLOT"]["exec"]; s = r["slot"]; g = r["gold"][s]
                rows.append({"model": m, "seed": r["seed"], "t": r["t"], "slot": s, "profile": r["profile"],
                             "listed": int(s in ex and (ex[s] == g or says(ex[s], g))), "strict": int(SC.normalize(ex).get(s) == SC.normalize({s: g}).get(s))})
    res = {"rows": len(rows), "eligibility": "strict (Appendix D.2 sensitivity)" if strict_turns else "the paper's rule", "per_model": {}}
    for m in sorted({r["model"] for r in rows}) + (["pooled"] if len({r["model"] for r in rows}) > 1 else []):
        rs = [r for r in rows if m == "pooled" or r["model"] == m]
        res["per_model"][m] = {"repairs": {p: {"omissions": sum(r["profile"] == p for r in rs), "listed": sum(r["listed"] for r in rs if r["profile"] == p),
                                               "strict": sum(r["strict"] for r in rs if r["profile"] == p)} for p in PROFILES},
                               "differences": {k: {f"{a}-{b}": contrast(rs, k, a, b) for a, b in (("DEPLOYMENT", "STRUCTURE"), ("DEPLOYMENT", "BINDING"), ("STRUCTURE", "BINDING"))}
                                               for k in ("listed", "strict")}}
        if m == "pooled":
            res["per_model"][m]["differences_within_checkpoints"] = {k: {f"{a}-{b}": contrast_within(rs, k, a, b) for a, b in (("DEPLOYMENT", "STRUCTURE"), ("DEPLOYMENT", "BINDING"), ("STRUCTURE", "BINDING"))}
                                                                     for k in ("listed", "strict")}
        print(m, "  ".join(f"{p[:4]} {v['listed']}/{v['strict']}/{v['omissions']}" for p, v in res["per_model"][m]["repairs"].items()), "(listed/strict/omissions)")
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1)); print("wrote", out)


if __name__ == "__main__":
    main()
