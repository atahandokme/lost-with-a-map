#!/usr/bin/env python
"""Equation 1 with a fixed outcome, from the matched-pair logs (results/phase4/stale_source). No inference.
Control = RANDOM_MASK (the control of Equation 1). Writes results/phase4/fixed_orientation/.
usage: p4_fixed_orientation.py [--models qwen7b,llama8b,...]   (default: the eight checkpoints of the paper)
Y   (paper)   = target_correct: greedy query emits the twin's binding value (v1 in current twin, v2 in superseded twin)
Y'  (primary) = 1[greedy query emits v1] in both twins = target_correct (current), stale_emitted (superseded)
Y'' (second.) = 1[lp(v1) > lp(v2)] in both twins = lp_current > lp_stale (current), lp_stale > lp_current (superseded)
L_a^c = Y(BASE) - Y(arm a) per pair (decrease), D = (L_T^cur - L_R^cur) - (L_T^sup - L_R^sup).
Graded: z = lp(v1) - lp(v2) in both twins, Delta = z(TARGET) - z(BASE) (paper's graded table), reported beside it.
Pair bootstrap, 2,000 draws, seed 954100, one rng stream per statistic (as p4_validity_did.boot_ci)."""
import argparse, glob, json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; SRC = R / "results/phase4/stale_source"; OUT = R / "results/phase4/fixed_orientation"
MODELS = [("qwen7b", "Qwen-7B-IT"), ("llama8b", "Llama-8B-IT"), ("mistral7b", "Mistral-7B-IT"), ("olmo7b", "OLMo-7B-IT"),
          ("mistral24b", "Mistral-24B-IT"), ("olmo32b", "OLMo-32B-IT"), ("qwen72b", "Qwen-72B-IT"), ("llama70b", "Llama-70B-IT")]
try:                                     # models added to the registry (LOSTMAP_CONFIGS) come after the paper's eight
    from lostmap import registry as _reg
    MODELS += [(k, e["name"]) for k, e in _reg.models().items() if k not in dict(MODELS)]
except ImportError:
    pass
NB, SEED = 2000, 954100
_ap = argparse.ArgumentParser(); _ap.add_argument("--models", default=",".join(k for k, _ in MODELS))
_keep = _ap.parse_args().models.split(","); MODELS = [(k, n) for k, n in MODELS if k in _keep]; OUT.mkdir(parents=True, exist_ok=True)
# D_validity as printed in the paper (Table 19); used only to report whether a full run reproduces it
PAPER_D = {"qwen7b": .8598, "llama8b": .5607, "mistral7b": .6121, "olmo7b": .0514, "mistral24b": .6916, "olmo32b": .7009, "qwen72b": .5187, "llama70b": .6589}


def load(m, arm):
    out = {}
    for f in sorted(glob.glob(str(SRC / f"p4_{m}_{arm}_shard*.json"))):
        for p in json.load(open(f))["pairs"]:
            assert p["pair_id"] not in out; out[p["pair_id"]] = p
    return out


def ci(x):
    x = np.asarray(x, float); b = x[np.random.default_rng(SEED).integers(0, len(x), (NB, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def Y(rec, twin, kind):
    if kind == "paper": return rec["target_correct"]
    if kind == "emit_v1": return rec["target_correct"] if twin == "current" else rec["stale_emitted"]
    if kind == "lp_v1": return int(rec["lp_current"] > rec["lp_stale"]) if twin == "current" else int(rec["lp_stale"] > rec["lp_current"])


def zv1(rec, twin): return (rec["lp_current"] - rec["lp_stale"]) if twin == "current" else (rec["lp_stale"] - rec["lp_current"])


res = {}
for m, nm in MODELS:
    B, T, Rm = load(m, "BASE"), load(m, "TARGET_MASK"), load(m, "RANDOM_MASK"); assert set(B) == set(T) == set(Rm)
    ids = [p for p in sorted(B) if all(A[p][t]["eligible"] and A[p][t]["lp_current"] is not None and A[p][t]["lp_stale"] is not None
                                        for A in (B, T, Rm) for t in ("current", "stale"))]
    for p in ids: assert B[p]["current"]["binding_value"] == B[p]["stale"]["stale_value"] == B[p]["v1"]   # v1 = target source value in both twins
    r = {"name": nm, "n_pairs": len(ids)}
    for kind in ("paper", "emit_v1", "lp_v1"):
        terms = {}
        for c, tw in (("cur", "current"), ("sup", "stale")):
            terms[f"Y_base_{c}"] = [Y(B[p][tw], tw, kind) for p in ids]
            for a, A in (("target", T), ("random", Rm)):
                terms[f"L_{a}_{c}"] = [Y(B[p][tw], tw, kind) - Y(A[p][tw], tw, kind) for p in ids]
        D = [(terms["L_target_cur"][i] - terms["L_random_cur"][i]) - (terms["L_target_sup"][i] - terms["L_random_sup"][i]) for i in range(len(ids))]
        r[kind] = {k: ci(v) for k, v in terms.items()}; r[kind]["D"] = ci(D)
    g = {}
    for c, tw in (("cur", "current"), ("sup", "stale")):
        for a, A in (("target", T), ("random", Rm)):
            g[f"Delta_{a}_{c}"] = [zv1(A[p][tw], tw) - zv1(B[p][tw], tw) for p in ids]
    g["sup_minus_cur_target"] = [g["Delta_target_sup"][i] - g["Delta_target_cur"][i] for i in range(len(ids))]
    g["sup_minus_cur_random"] = [g["Delta_random_sup"][i] - g["Delta_random_cur"][i] for i in range(len(ids))]
    g["DiD"] = [g["sup_minus_cur_target"][i] - g["sup_minus_cur_random"][i] for i in range(len(ids))]
    r["graded"] = {k: ci(v) for k, v in g.items()}
    r["paper_D_reproduced"] = abs(r["paper"]["D"][0] - PAPER_D[m]) < 5e-5 if m in PAPER_D else None   # None: not a paper model
    res[m] = r
macro = {k: float(np.mean([res[m][k]["D"][0] for m, _ in MODELS])) for k in ("paper", "emit_v1", "lp_v1")}
macro["graded_target_cur"] = float(np.mean([res[m]["graded"]["Delta_target_cur"][0] for m, _ in MODELS]))
macro["graded_target_sup"] = float(np.mean([res[m]["graded"]["Delta_target_sup"][0] for m, _ in MODELS]))
json.dump({"models": res, "macro": macro}, open(OUT / "fixed_orientation.json", "w"), indent=1)
f = lambda t, s="+": f"{t[0]:{s}.3f} [{t[1]:{s}.3f}, {t[2]:{s}.3f}]"
o = ["# Equation 1 with a fixed outcome", "",
     "Source: matched-pair logs `results/phase4/stale_source/` (no inference), RANDOM_MASK control as in Equation 1. "
     "Pair bootstrap 2,000, seed 954100. v1 = the value at the masked target source in both twins (asserted on every pair).", "",
     "**Loss as implemented** (`scripts/phase4/p4_validity_did.py`, `analyse`): `L = b[ep] - t[ep]`, i.e. L_a^c = Y(unmasked) - Y(masked by a), the "
     "decrease in Y. Y in the paper's Table is `target_correct` from `scripts/phase4/p4_run.py` line 104: the greedy SEARCH query emits a value "
     "that `NT.says` matches the twin's binding value (v1 in the current twin, v2 in the superseded twin). So Y is a greedy-emission indicator, "
     "not an argmax over the two candidate log-probs.", "",
     "Orientations: **paper** Y = emits the currently valid value; **fixed (primary)** Y' = emits v1 in both twins; **fixed, log-prob** Y'' = lp(v1) > lp(v2) in both twins.", ""]
o += ["## Condition-specific terms, paper orientation (Y = emits the currently valid value)", "",
      "| Model | Y base cur | Y base sup | L_target^cur | L_random^cur | L_target^sup | L_random^sup | D (paper) |", "|---|---|---|---|---|---|---|---|"]
for m, nm in MODELS:
    x = res[m]["paper"]; o.append(f"| {nm} | {x['Y_base_cur'][0]:.3f} | {x['Y_base_sup'][0]:.3f} | {f(x['L_target_cur'])} | {f(x['L_random_cur'])} | {f(x['L_target_sup'])} | {f(x['L_random_sup'])} | {f(x['D'])} |")
o += ["", "Paper D reproduced to 4 decimals on all paper models: " + str(all(res[m]["paper_D_reproduced"] for m, _ in MODELS if m in PAPER_D)) + ".", ""]
for kind, title in (("emit_v1", "Fixed orientation, primary: Y' = greedy query emits v1 in both twins"), ("lp_v1", "Fixed orientation, secondary: Y'' = lp(v1) > lp(v2) in both twins")):
    o += [f"## {title}", "", "| Model | Y' base cur | Y' base sup | L_target^cur | L_random^cur | L_target^sup | L_random^sup | D' |", "|---|---|---|---|---|---|---|---|"]
    for m, nm in MODELS:
        x = res[m][kind]; o.append(f"| {nm} | {x['Y_base_cur'][0]:.3f} | {x['Y_base_sup'][0]:.3f} | {f(x['L_target_cur'])} | {f(x['L_random_cur'])} | {f(x['L_target_sup'])} | {f(x['L_random_sup'])} | {f(x['D'])} |")
    o += [f"| Macro | | | | | | | {macro[kind]:+.3f} |", ""]
o += ["## Graded support, z = log P(v1) - log P(v2) in both twins (already fixed orientation)", "",
      "| Model | Delta_target^cur | Delta_target^sup | Sup - Cur (target) | Sup - Cur (random) | DiD vs random |", "|---|---|---|---|---|---|"]
for m, nm in MODELS:
    x = res[m]["graded"]; o.append(f"| {nm} | {f(x['Delta_target_cur'])} | {f(x['Delta_target_sup'])} | {f(x['sup_minus_cur_target'])} | {f(x['sup_minus_cur_random'])} | {f(x['DiD'])} |")
o += [f"| Macro | {macro['graded_target_cur']:+.3f} | {macro['graded_target_sup']:+.3f} | | | |", ""]
(OUT / "fixed_orientation.md").write_text("\n".join(o) + "\n"); print("\n".join(o))
