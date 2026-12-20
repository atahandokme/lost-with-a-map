#!/usr/bin/env python
"""Multi-domain extension, step 6 (CPU): Base-MD, SAC-MD and SAC-MD-Text on the test turns at the thresholds chosen on dev.

  md_eval.py --model MODEL

Reads the test drafts and states (md_extract.py --draft), the readout heads (md_fit.py), the text heads (md_text_fit.py)
and the thresholds (md_select.py); heads are applied, never refit. Every turn is scored with md_common.score_md.
Writes results/multidomain/eval/<model>.json (per turn: text, score, edit log).
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import md_controller as K
import numpy as np, joblib
import bp_analyze as A
MD, C = K.MD, K.C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args(); m = a.model
    Te, drafts, H, L = MD.drafts_and_states(m, "test"); N = len(Te); db = K.PP.load_db(); VOC = C.value_vocab()
    if any(d is None for d in drafts): raise SystemExit("test states were extracted without --draft")
    rd = MD.OUT / "readouts"; meta = json.load(open(rd / f"{m}.json")); W = np.load(rd / f"{m}.npz"); sel = json.load(open(MD.OUT / "selection" / f"{m}.json"))
    if meta["layer"] != L: raise SystemExit("states and readout heads come from different layers")
    Z = (H - W["MU"]) / W["SD"]
    P = {h: A.post(1 / (1 + np.exp(-(Z @ W[f"W_{h}"] + W[f"B_{h}"]))), meta["heads"][h]["platt"]) for h in ("dom", "dq")}
    T = joblib.load(rd / "text_md.joblib"); Xt = T["vectorizer"].transform("\n".join(MD.window(r["context_text"])) for r in Te)
    if [tuple(x) for x in T["dq"]] != MD.DQ or tuple(T["doms"]) != MD.DOMS: raise SystemExit("text heads do not match the slot list")
    PT = {h: A.post(1 / (1 + np.exp(-(np.asarray(Xt @ T[f"W_{h}"]) + T[f"B_{h}"]))), T["meta"][h]["platt"]) for h in ("dom", "dq")}
    ev = K.Evidence(Te); ARMS = {"Base-MD": (drafts, None)}
    for name, Pm in (("SAC-MD", P), ("SAC-MD-Text", PT)):
        td, tl = sel["sources"][name]["tau_dom"], sel["sources"][name]["tau_dom_del"]; R, Lg = [], []
        for i in range(N):
            t, l = K.sac_md(drafts[i], ev(i), *K.posteriors(Pm["dom"], Pm["dq"], i), td, tl, VOC, db); R.append(t); Lg.append(l)
        ARMS[name] = (R, Lg)
    out = {"model": m, "split": "test", "thresholds": {k: sel["sources"][k] for k in ("SAC-MD", "SAC-MD-Text")}, "ids": [r["step_id"] for r in Te], "arms": {}}
    for name, (R, Lg) in ARMS.items():
        out["arms"][name] = {"text": R, "score": [MD.score_md(t, r["golds"], db) for t, r in zip(R, Te)], "log": Lg}
        multi = [s["exact"] for s, r in zip(out["arms"][name]["score"], Te) if r["flag"] == "multi"]
        print(f"{m} {name}: multi-domain turn exact {np.mean(multi) if multi else float('nan'):.3f} ({len(multi)} turns)", flush=True)
    od = MD.OUT / "eval"; od.mkdir(parents=True, exist_ok=True); json.dump(out, open(od / f"{m}.json", "w"), default=float)
    print("MD_EVAL_DONE", m, flush=True)


if __name__ == "__main__":
    main()
