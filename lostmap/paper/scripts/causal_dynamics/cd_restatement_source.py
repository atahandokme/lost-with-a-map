#!/usr/bin/env python
"""Restatement stratification of the fixed cohort, split by who restated the new value. Same logged fixed cohort, D and bootstrap as cd_fixed_cohort.py. Source comes from the dialogue text: the visible window is rebuilt as cd_run_anchor.py builds it, every whole-word v_new mention is found with the same regex, and the anchor mention (first mention in the update turn) is removed. The rebuilt count must equal the logged n_new_visible on every row. Strata: none, user only, system only, both."""
import argparse, collections, glob, json, re
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; CD = R / "results/causal_dynamics_v1"; out = CD / "fixed_cohort"; out.mkdir(parents=True, exist_ok=True)
SGD = Path(__import__("os").environ.get("LWAM_DATA", str(R / "data"))) / "sgd"; CTX = 64; LAGS = (0, 1, 2, 3, 4)
_ap = argparse.ArgumentParser(); _ap.add_argument("--models", default="qwen7b,llama8b"); MODELS = _ap.parse_args().models.split(",")
raw = {d["dialogue_id"]: d for d in json.load(open(SGD / "data" / "dialogues.json"))}
def boot(v, d, n=2000):
    if not len(v): return (0, None, None, None)
    g = collections.defaultdict(list)
    for x, k in zip(v, d): g[k].append(x)
    S_, N_ = np.array([sum(x) for x in g.values()], float), np.array([len(x) for x in g.values()], float); rng = np.random.default_rng(954100); b = np.empty(n)
    for i in range(n):
        ix = rng.integers(0, len(S_), len(S_)); b[i] = S_[ix].sum() / N_[ix].sum()
    return (len(v), float(np.mean(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
f = lambda t: f"{t[1]:+.3f} [{t[2]:+.3f}, {t[3]:+.3f}] (n={t[0]})" if t[0] else "n=0"
def source(r):
    turns = raw[r["dialogue_id"]]["turns"]; u = r["u"]; first = max(0, u + 1 - CTX); upd = u - 2 * r["tau"]
    pat = re.compile(r"(?<![a-z0-9])" + re.escape(r["v_new"]) + r"(?![a-z0-9])"); us = sy = n = 0; anchored = False
    for i in range(first, u + 1):
        ln = f"{turns[i]['speaker'].capitalize()}: {turns[i]['utterance']}"; off = ln.index(": ") + 2
        for m in pat.finditer(ln.lower()):
            if m.start() < off: continue
            n += 1
            if i == upd and not anchored: anchored = True; continue
            if turns[i]["speaker"] == "user": us += 1
            else: sy += 1
    return n, us, sy
L = ["# Restatement stratification split by source", "", "Fixed cohort and D as in `results.md`, single_anchor, SGD user-introduced events. Source from dialogue text; the update-turn anchor mention is not counted. Dialogue-clustered bootstrap, seed 954100, 2,000 draws. Strata are observational: restatement is not assigned, and later lags contain more restated events.", ""]; J = {}
for m in MODELS:
    data = [r for fn in glob.glob(str(CD / "anchor" / m / f"cda_{m}_shard*of*.jsonl")) for r in map(json.loads, open(fn)) if r["stratum"] == "user_introduced"]
    by = collections.defaultdict(dict)
    for r in data:
        if r["tau"] in LAGS and r["z"].get("MASK_NEW") is not None: by[r["event_id"]][r["tau"]] = r
    cohort = {e for e, d in by.items() if all(t in d for t in LAGS)}
    T = [r for r in data if r["event_id"] in cohort and r["tau"] in LAGS and r["z"].get("MASK_NEW") is not None]; bad = 0; S = {}
    for r in T:
        n, us, sy = source(r); bad += n != r["n_new_visible"]; S[id(r)] = "none" if not us and not sy else ("both" if us and sy else ("user" if us else "system"))
    assert bad == 0, (m, bad, len(T))
    dv = lambda r: (r["z"]["MASK_NEW"] - r["z"]["BASE"]) - (r["z"]["BASE"] - r["z"]["MASK_OLD"])
    L += [f"## {m}", "", f"Fixed cohort {len(cohort)} events. Rebuilt mention count equals logged `n_new_visible` on {len(T)} of {len(T)} rows.", "", "| Lag | n | D, not restated | D, user only | D, system only | D, both |", "|---|---|---|---|---|---|"]; J[m] = {}
    for tau in LAGS:
        X = [r for r in T if r["tau"] == tau]; c = {}
        for k in ("none", "user", "system", "both"):
            Y = [r for r in X if S[id(r)] == k]; c[k] = boot([dv(r) for r in Y], [r["dialogue_id"] for r in Y])
        J[m][tau] = c; L.append(f"| {tau} | {len(X)} | {f(c['none'])} | {f(c['user'])} | {f(c['system'])} | {f(c['both'])} |")
    L.append("")
(out / "restatement_source.md").write_text("\n".join(L) + "\n"); json.dump(J, open(out / "restatement_source.json", "w"), indent=1); print("\n".join(L))
