#!/usr/bin/env python
"""Fixed-cohort D(tau) from the logged Section 4.3 event study (SGD, user-introduced stratum, as the paper).
Fixed cohort = events with a row at every lag 0..4 (MASK_NEW defined at each). Variants: single_anchor (mask the original mentions only, the paper's primary) and
all_mentions (mask every visible mention, logged as the `raw` run). Restated = more than one visible v_new mention at that lag. Bounded endpoint: P(v_new) = 1/(1+exp(z)), the two-candidate
probability from the logged margin z = log P(old) - log P(new); it is NOT an unconditional emission rate. Dialogue-clustered bootstrap, 2,000 draws, seed 954100."""
import argparse, collections, glob, json, sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; CD = R / "results/causal_dynamics_v1"; out = CD / "fixed_cohort"; out.mkdir(parents=True, exist_ok=True)
_ap = argparse.ArgumentParser(); _ap.add_argument("--models", default="qwen7b,llama8b"); MODELS = _ap.parse_args().models.split(",")
LAGS = (0, 1, 2, 3, 4)
def boot(v, d, n=2000):
    if not len(v): return (0, None, None, None)
    g = collections.defaultdict(list)
    for x, k in zip(v, d): g[k].append(x)
    S_, N_ = np.array([sum(x) for x in g.values()], float), np.array([len(x) for x in g.values()], float); rng = np.random.default_rng(954100); b = np.empty(n)
    for i in range(n):
        ix = rng.integers(0, len(S_), len(S_)); b[i] = S_[ix].sum() / N_[ix].sum()
    return (len(v), float(np.mean(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
f = lambda t: f"{t[1]:+.3f} [{t[2]:+.3f}, {t[3]:+.3f}] (n={t[0]})" if t[0] else "n=0"
sig = lambda z: 1 / (1 + np.exp(np.clip(z, -50, 50)))
L = ["# Fixed-cohort D(tau)", ""]; J = {}
for m in MODELS:
    data = {}
    for var, sub, pfx in (("single_anchor", "anchor", "cda"), ("all_mentions", "raw", "cd")):
        data[var] = [r for fn in glob.glob(str(CD / sub / m / f"{pfx}_{m}_shard*of*.jsonl")) for r in map(json.loads, open(fn)) if r["stratum"] == "user_introduced"]
    by = collections.defaultdict(dict)
    for r in data["single_anchor"]:
        if r["tau"] in LAGS and r["z"].get("MASK_NEW") is not None: by[r["event_id"]][r["tau"]] = r
    cohort = {e for e, d in by.items() if all(t in d for t in LAGS)}
    allev = {r["event_id"] for r in data["single_anchor"] if r["tau"] == 0}
    L += [f"## {m}", "", f"Fixed cohort: {len(cohort)} of {len(allev)} events at lag 0 have every lag 0 to 4.", ""]
    for var in data:
        T = [r for r in data[var] if r["event_id"] in cohort and r["tau"] in LAGS and r["z"].get("MASK_NEW") is not None]
        L += [f"**{var}**", "", "| Lag | n | D, fixed cohort | D, all available events | C_old | C_new | Random-span control (old / new) | dP(v_new): mask old | dP(v_new): mask new |", "|---|---|---|---|---|---|---|---|---|"]
        for tau in LAGS:
            X = [r for r in T if r["tau"] == tau]; d = [r["dialogue_id"] for r in X]; z = lambda r, k: r["z"][k]
            Dv = [(z(r, "MASK_NEW") - z(r, "BASE")) - (z(r, "BASE") - z(r, "MASK_OLD")) for r in X]
            Avail = [r for r in data[var] if r["tau"] == tau and r["z"].get("MASK_NEW") is not None]
            DA = boot([(z(r, "MASK_NEW") - z(r, "BASE")) - (z(r, "BASE") - z(r, "MASK_OLD")) for r in Avail], [r["dialogue_id"] for r in Avail])
            ro = [r for r in X if r["z"].get("RAND_OLD") is not None]; rn = [r for r in X if r["z"].get("RAND_NEW") is not None]
            L.append(f"| {tau} | {len(X)} | {f(boot(Dv, d))} | {f(DA)} | {f(boot([z(r,'BASE')-z(r,'MASK_OLD') for r in X], d))} | {f(boot([z(r,'MASK_NEW')-z(r,'BASE') for r in X], d))} | {f(boot([z(r,'BASE')-z(r,'RAND_OLD') for r in ro], [r['dialogue_id'] for r in ro]))} / {f(boot([z(r,'RAND_NEW')-z(r,'BASE') for r in rn], [r['dialogue_id'] for r in rn]))} | {f(boot([sig(z(r,'MASK_OLD'))-sig(z(r,'BASE')) for r in X], d))} | {f(boot([sig(z(r,'MASK_NEW'))-sig(z(r,'BASE')) for r in X], d))} |")
        L.append("")
    T = [r for r in data["single_anchor"] if r["event_id"] in cohort and r["tau"] in LAGS and r["z"].get("MASK_NEW") is not None]
    L += ["**Restatement stratification (single_anchor, fixed cohort).** The logged field counts visible v_new mentions, and does not separate user from system restatements.", "", "| Lag | D, v_new not restated | D, v_new restated | Restated - not restated, unpaired |", "|---|---|---|---|"]
    for tau in LAGS:
        X = [r for r in T if r["tau"] == tau]; dv = lambda r: (r["z"]["MASK_NEW"] - r["z"]["BASE"]) - (r["z"]["BASE"] - r["z"]["MASK_OLD"])
        a = [r for r in X if r.get("n_new_visible", 0) <= r.get("n_new_mentions", 1)]; b = [r for r in X if r.get("n_new_visible", 0) > r.get("n_new_mentions", 1)]
        ma = boot([dv(r) for r in a], [r["dialogue_id"] for r in a]); mb = boot([dv(r) for r in b], [r["dialogue_id"] for r in b])
        L.append(f"| {tau} | {f(ma)} | {f(mb)} | {(mb[1]-ma[1]):+.3f} |" if ma[0] and mb[0] else f"| {tau} | {f(ma)} | {f(mb)} | undefined |")
    L.append("")
(out / "results.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
