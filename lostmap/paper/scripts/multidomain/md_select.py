#!/usr/bin/env python
"""Multi-domain extension, step 5 (CPU): the domain thresholds of SAC-MD and SAC-MD-Text, chosen on dev turns only.

  md_select.py --model MODEL

Grid: tau_dom in {.3, ..., .9} (add a domain), tau_dom_del in {.02, .05, .1, .2, .3} (remove a drafted domain); the line
thresholds stay at (.70, .50). Choice: the highest multi-domain turn exact among settings whose single-domain turn exact
is at least that of the legality-filtered Base-MD draft minus .01 (ties: higher tau_dom, then lower tau_dom_del).
Reads the dev drafts (md_extract.py --draft), the readout heads (md_fit.py) and the text heads (md_text_fit.py).
Writes results/multidomain/selection/<model>.json; the paper's choices: Qwen-7B-IT SAC-MD (.6, .02), SAC-MD-Text (.7, .02);
Llama-8B-IT SAC-MD (.7, .02), SAC-MD-Text (.9, .02).
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import md_controller as K
import numpy as np
import bp_analyze as A
MD, C = K.MD, K.C
TD, TL = (.3, .4, .5, .6, .7, .8, .9), (.02, .05, .1, .2, .3)
PAPER = {"qwen7b": {"SAC-MD": (.6, .02), "SAC-MD-Text": (.7, .02)}, "llama8b": {"SAC-MD": (.7, .02), "SAC-MD-Text": (.9, .02)}}


def dev_posteriors(model, De):
    idx = {r["step_id"]: i for i, r in enumerate(De)}
    def align(z, ids):
        o = np.zeros_like(z); o[[idx[str(i)] for i in ids]] = z; return o
    rd = MD.OUT / "readouts"; meta = json.load(open(rd / f"{model}.json")); Z = np.load(rd / f"{model}_dev_raw.npz")
    TM = json.load(open(rd / "text_md.json")); ZT = np.load(rd / "text_md_dev.npz")
    if [tuple(x) for x in meta["dq"]] != MD.DQ: raise SystemExit("readout heads do not match the slot list")
    return {"SAC-MD": {h: align(A.post(Z[h], meta["heads"][h]["platt"]), Z["step_ids"]) for h in ("dom", "dq")},
            "SAC-MD-Text": {h: align(A.post(ZT[h], TM[h]["platt"]), ZT["step_ids"]) for h in ("dom", "dq")}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args(); m = a.model
    De, drafts, _H, _L = MD.drafts_and_states(m, "dev"); N = len(De); db = K.PP.load_db(); VOC = C.value_vocab()
    if any(d is None for d in drafts): raise SystemExit("dev states were extracted without --draft")
    full = N == 6219 and m in PAPER                     # the paper's dev population: compare with its choices
    P = dev_posteriors(m, De); multi = np.array([r["flag"] == "multi" for r in De]); ev = K.Evidence(De); SC = {}
    def sc(i, text):
        if (i, text) not in SC: SC[(i, text)] = MD.score_md(text, De[i]["golds"], db)
        return SC[(i, text)]
    ex = lambda texts: np.array([sc(i, t)["exact"] for i, t in enumerate(texts)], float)
    xBL = ex([K.legal_draft(d, VOC, db) for d in drafts]); xB = ex(drafts)
    def choose(tab):
        fl = xBL[~multi].mean() - .01; ok = [(k, v) for k, v in tab.items() if v[~multi].mean() >= fl] or list(tab.items())
        return max(ok, key=lambda kv: (round(kv[1][multi].mean(), 10), kv[0][0], -kv[0][1]))[0]
    res = {"model": m, "grid": {"tau_dom": TD, "tau_dom_del": TL}, "dev_turns": N, "multi": int(multi.sum()),
           "base_md": {"multi": xB[multi].mean(), "single": xB[~multi].mean()}, "base_md_legal": {"multi": xBL[multi].mean(), "single": xBL[~multi].mean()}, "sources": {}}
    for src, Pm in P.items():
        tab = {}
        for td in TD:
            for tl in TL:
                R = [K.sac_md(drafts[i], ev(i), *K.posteriors(Pm["dom"], Pm["dq"], i), td, tl, VOC, db)[0] for i in range(N)]; tab[(td, tl)] = ex(R)
                print(f"{m} {src} tau_dom {td} tau_dom_del {tl}: multi {tab[(td, tl)][multi].mean():.4f} single {tab[(td, tl)][~multi].mean():.4f}", flush=True)
        best = choose(tab)
        res["sources"][src] = {"tau_dom": best[0], "tau_dom_del": best[1], "multi_exact": tab[best][multi].mean(), "single_exact": tab[best][~multi].mean(),
                               "equals_paper": (best == PAPER[m][src]) if full else None}
        print(f"{m} {src}: chose tau_dom {best[0]}, tau_dom_del {best[1]}" + (f" (paper {PAPER[m][src]})" if full else ""), flush=True)
    od = MD.OUT / "selection"; od.mkdir(parents=True, exist_ok=True); json.dump(res, open(od / f"{m}.json", "w"), indent=1, default=float)
    print("MD_SELECT_DONE", m, flush=True)


if __name__ == "__main__":
    main()
