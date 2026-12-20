#!/usr/bin/env python
"""Text selectors, step 4 (CPU, no model call): the same controller with the selection signal from each selector.

Fixed prefix: every arm starts from the same logged Base LM draft, window and user evidence; only the slot probabilities
differ. Arms: Base (the draft), SAC-P (the probe on the decision-layer state), SAC-Text-BoW and SAC-Text-Enc (text_fit.py,
Platt map per model), T5-pres (p = 1 for the slots T5-DST predicts for the draft's domain). The edit is the frozen .70/.50
controller (selector_attribution_replay.lsx_execute: protection, resolution, legality, compile, fallback).
  --pop test  logged TEST1000 Base LM turns (results/section6/<runs>/<model>/BASE); states from decision_states.py --pop test,
              whose regenerated draft is checked against the logged draft
  --pop e11   human-authored turns; states from decision_states.py --pop e11; the regenerated draft is checked against the
              logged one and SAC-P against realtext_replay.py where those rows exist
Writes results/section6/text_selectors/replay_<pop>_<model>.json.
usage: text_replay.py --model MODEL --pop test|e11 [--runs results/section6/runs] [--sels bow,enc]
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "breakpoint"))
import bp_common as C, bp_analyze as A
import s53_run as S, s6_run as X, s6_resolve2 as RS2
from selector_attribution_replay import lsx_execute
PP, CN = C.PP, C.CN; R = C.R; OUT = R / "results/section6/text_selectors"


def stored_states(m, pop):
    """key -> decision-layer state and regenerated draft (decision_states.py)."""
    HS, RG = {}, {}
    for f in glob.glob(str(OUT / f"states_{pop}_{m}_shard*of*.json")):
        d = json.load(open(f)); H = np.load(f.replace(".json", ".npy"))
        for i, r in enumerate(d["rows"]): HS[r["key"]] = H[i]; RG[r["key"]] = r["draft_regen"]
    return HS, RG


def test_states(m, runs):
    """key 'seed#t' -> (state, logged turn, goal, regenerated draft)."""
    HS, RG = stored_states(m, "test"); out = {}
    for f in sorted(glob.glob(str(R / runs / m / "BASE" / "test1000_shard*.json"))):
        for g in json.load(open(f))["goals"]:
            for tr in g["turns"]:
                k = f"{g['seed']}#{tr['t']}"
                if tr.get("eval") and k in HS: out[k] = (HS[k], tr, g, RG[k])
    return out


def main(states=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--pop", required=True, choices=["test", "e11"])
    ap.add_argument("--runs", default="results/section6/runs"); ap.add_argument("--sels", default="bow,enc"); a = ap.parse_args()
    m = a.model; db = PP.load_db(); VOC = C.value_vocab(); gate = X.Gate(m); SELS = a.sels.split(","); suf = f"test_{m}" if a.pop == "test" else "e11"
    T = [json.loads(l) for l in open(OUT / f"texts_{suf}.jsonl")]
    PR = {s: np.load(OUT / f"probs_{s}_{suf}.npy") for s in SELS}; PL = {s: json.load(open(OUT / f"sel_{s}.json"))["platt"][m]["ab"] for s in SELS}
    T5 = json.load(open(OUT / f"t5_{suf}.json"))
    chk = {"sacp_match": 0, "sacp_mismatch": [], "regen_match": 0, "regen_mismatch": 0, "no_state": 0}
    if a.pop == "test":
        ST = states(m) if states else test_states(m, a.runs)
    else:
        P = {p["step_id"]: p for p in json.load(open(R / "results/section6/realtext/REALTEXT_POPULATION.json"))}
        HS, RG = states(m) if states else stored_states(m, "e11")
        LG = {r["step_id"]: r for f in glob.glob(str(R / f"results/section6/realtext/{m}/*/realtext_shard*.json")) for r in json.load(open(f))["rows"]}
    rec = lambda q, dom, gold: (lambda s: {"text": q, "qdom": s["qdom"], "exec": s["exec"], "exact": s["exact"], "db": s["db_equiv"]})(S.score(q, dom, gold, db))
    rows = []
    for i, x in enumerate(T):
        k = x["key"]; ref = None
        if a.pop == "test":
            if k not in ST: chk["no_state"] += 1; continue
            hs, tr, g, regen = ST[k]; dom, gold, q = g["domain"], tr["gold"], tr["query_text"]; qdom, qraw = tr["qdom"], tr["qraw"] or {}; clus = str(g["seed"])
            if regen is not None: chk["regen_match" if regen == q else "regen_mismatch"] += 1
        else:
            if k not in HS: chk["no_state"] += 1; continue
            it = P[k]; hs = HS[k]; dom, gold = it["domain"], it["gold"]; q = LG[k]["base_text"] if k in LG else RG[k]; clus = it["dialogue"]
            qdom, qraw = CN.parse_query_v2(q); qraw = qraw or {}
            if k in LG: chk["regen_match" if RG[k] == q else "regen_mismatch"] += 1; ref = LG[k].get("sac_text")
        win = x["text"].split("\n"); valid = qdom in C.DOMS; E = [s for s in PP.CONSTRAIN.get(qdom, ()) if s in C.SLOTS] if valid else []
        ev = {s: RS2.evidence(qdom, s, win) for s in E}
        r = {"key": k, "cluster": clus, "domain": dom, "gold": gold, "draft_qdom": qdom, "draft_qraw": qraw, "E": E, "Base": rec(q, dom, gold), "p": {}, "log": {}}
        rawP = 1 / (1 + np.exp(-(((hs.astype(np.float32) - gate.MU) / gate.SD) @ gate.W + gate.B)))
        P_ = {"SAC-P": {s: float(A.post(rawP[C.SLOTS.index(s)], gate.platt)) for s in E}}
        for s in SELS: P_[f"SAC-Text-{'BoW' if s == 'bow' else s.capitalize()}"] = {z: float(A.post(PR[s][i, C.SLOTS.index(z)], PL[s])) for z in E}
        t5s = (T5[k]["state"].get(qdom) or {}) if valid else {}; P_["T5-pres"] = {z: (1.0 if z in t5s else 0.0) for z in E}
        for arm, p in P_.items():
            ex, lg = q, None
            if valid: txt, lg = lsx_execute(qdom, qraw, ev, p, VOC, db); ex = txt if txt is not None else q
            r[arm] = rec(ex, dom, gold); r["p"][arm] = p
            r["log"][arm] = {kk: lg[kk] for kk in ("proposed_add", "proposed_del", "vetoed", "executed_add", "executed_del", "add_unresolved", "rebinds", "keep_native_illegal")} if lg else None
        if ref is not None:
            if r["SAC-P"]["text"] == ref: chk["sacp_match"] += 1
            else: chk["sacp_mismatch"].append({"key": k, "replay": r["SAC-P"]["text"], "logged": ref})
        rows.append(r)
    chk["n"] = len(rows); chk["sacp_mismatch_n"] = len(chk["sacp_mismatch"])
    (OUT / f"replay_{a.pop}_{m}.json").write_text(json.dumps({"meta": {"model": m, "pop": a.pop, "sels": SELS, "platt": PL, "gate_platt": gate.platt, "layer": gate.L, "checks": chk}, "rows": rows}, default=str))
    print("TEXT_REPLAY_DONE", m, a.pop, {k: v for k, v in chk.items() if k != "sacp_mismatch"}, flush=True)


if __name__ == "__main__":
    main()
