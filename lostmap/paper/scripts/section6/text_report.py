#!/usr/bin/env python
"""Text selectors, step 5: Tables 31 to 33 from the replays of text_replay.py.

Corrected scorer (dontcare removed from both sides, free read as yes; the draft's domain must be the reference domain).
TEST1000 fixed prefix: exact and DB-eq averaged over each goal's turns, then goals; preservation and repair pooled; destructive
edits per goal; goal-clustered bootstrap. Human-authored turns: means over turns; dialogue-clustered bootstrap. One resample
index per population, shared by all arms (2,000 draws, seed 954100). Also the selector quality (micro-F1 of p >= .5 against
the reference slots of the draft's domain) and the edit rates.
usage: text_report.py MODEL [MODEL ...]      (writes results/section6/text_selectors/TEXT_SELECTORS.json)
"""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; OUT = R / "results/section6/text_selectors"; NB, SEED = 2000, 954100
ARMS = ["Base", "SAC-P", "SAC-Text-BoW", "SAC-Text-Enc", "T5-pres"]; SELS = ARMS[1:]; OTHER = ["SAC-Text-BoW", "SAC-Text-Enc", "T5-pres"]
nd = lambda d: {k: ("yes" if k in ("parking", "internet") and v == "free" else v) for k, v in (d or {}).items() if v != "dontcare"}
ex = lambda r, a: int(r[a]["qdom"] == r["domain"] and nd(r[a]["exec"]) == nd(r["gold"]))


def stats(rows, pop):
    cl = sorted({r["cluster"] for r in rows}); ci_ = {c: i for i, c in enumerate(cl)}; K = len(cl)
    S = {a: {k: np.zeros(K) for k in ("n", "E", "DB", "pn", "pd", "rn", "rd", "destr")} for a in ARMS}
    for r in rows:
        j = ci_[r["cluster"]]; b = ex(r, "Base")
        for a in ARMS:
            e = ex(r, a); s = S[a]; s["n"][j] += 1; s["E"][j] += e; s["DB"][j] += int(r[a]["db"]); s["pd"][j] += b; s["pn"][j] += e * b
            s["rd"][j] += 1 - b; s["rn"][j] += e * (1 - b); s["destr"][j] += b * (1 - e)
    def met(s, ix):
        sm = lambda k: s[k][ix].sum(-1)
        if pop == "test": Ex, DB, De = (s["E"] / s["n"])[ix].mean(-1), (s["DB"] / s["n"])[ix].mean(-1), sm("destr") / ix.shape[-1]
        else: Ex, DB, De = sm("E") / sm("n"), sm("DB") / sm("n"), sm("destr") / sm("n")
        return {"Exact": Ex, "DB-eq": DB, "Preservation": sm("pn") / sm("pd"), "Repair": sm("rn") / sm("rd"), "Destructive": De}
    full = np.arange(K); IX = np.random.default_rng(SEED).integers(0, K, (NB, K))
    point = {a: {k: float(v) for k, v in met(S[a], full).items()} for a in ARMS}; bs = {a: met(S[a], IX) for a in ARMS}
    diff = {x: {k: [point["SAC-P"][k] - point[x][k], float(np.percentile(bs["SAC-P"][k] - bs[x][k], 2.5)), float(np.percentile(bs["SAC-P"][k] - bs[x][k], 97.5))]
                for k in point["SAC-P"]} for x in OTHER + ["Base"]}
    return point, diff, K


def selq(rows):
    out = {}
    for a in SELS:
        tp = fp = fn = 0; adds = dels = 0
        for r in rows:
            g = nd(r["gold"]) if r["draft_qdom"] == r["domain"] else {}
            for s, p in r["p"][a].items():
                y = int(s in g); h = int(p >= .5); tp += h * y; fp += h * (1 - y); fn += (1 - h) * y
            lg = r["log"][a]
            if lg: adds += len(lg["executed_add"]); dels += len(lg["executed_del"])
        out[a] = {"microF1_p>=.5": 2 * tp / max(2 * tp + fp + fn, 1), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                  "adds_per_turn": adds / len(rows), "dels_per_turn": dels / len(rows)}
    return out


def main():
    J = {}
    for pop in ("test", "e11"):
        for m in sys.argv[1:]:
            f = OUT / f"replay_{pop}_{m}.json"
            if not f.exists(): continue
            d = json.load(open(f)); rows = d["rows"]; point, diff, K = stats(rows, pop)
            J[f"{pop}|{m}"] = {"point": point, "diff": diff, "clusters": K, "n_turns": len(rows), "checks": {k: v for k, v in d["meta"]["checks"].items() if k != "sacp_mismatch"}, "selector_quality": selq(rows)}
            print(f"{pop} {m}: {len(rows)} turns, {K} clusters | Exact " + "  ".join(f"{a} {point[a]['Exact']:.3f}" for a in ARMS))
            for x in OTHER: print(f"   SAC-P minus {x}: Exact {diff[x]['Exact'][0]:+.3f} [{diff[x]['Exact'][1]:+.3f}, {diff[x]['Exact'][2]:+.3f}]")
    (OUT / "TEXT_SELECTORS.json").write_text(json.dumps(J, indent=1))


if __name__ == "__main__":
    main()
