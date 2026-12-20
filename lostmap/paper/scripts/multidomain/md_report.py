#!/usr/bin/env python
"""Multi-domain extension, last step (CPU): Table 43 and the contrasts of Appendix E.6.

  md_report.py MODEL [MODEL ...] [--out FILE]      (the paper: qwen7b llama8b; default results/multidomain/TABLE43.json)

On the multi-domain test turns: turn exact, per-domain exact and domain-set F1 (also per-domain database equivalence and
slot F1) for Base-MD, SAC-MD-Text and SAC-MD (md_eval.py), T5-DST-MD (md_t5_decode.py, one tracker for every backbone)
and PDST-MD with k = 0 and k = 10 (md_pdst.py). Contrasts on multi-domain turn exact: SAC-MD minus Base-MD, SAC-MD minus
SAC-MD-Text (the criterion fixed before test scoring: positive with an interval excluding zero on both models) and
T5-DST-MD minus SAC-MD. Dialogue-clustered bootstrap over the dialogues of all test turns, 2,000 resamples, seed 954100.
Arms whose files are missing are listed and left out.
"""
import glob, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import md_common as MD
import numpy as np
NB, SEED = 2000, 954100
ARMS = ["Base-MD", "SAC-MD-Text", "SAC-MD", "T5-DST-MD", "PDST-MD k=0", "PDST-MD k=10"]


def main():
    models = sys.argv[1:]
    out_file = Path(models.pop(models.index("--out") + 1)) if "--out" in models else MD.OUT / "TABLE43.json"
    if "--out" in models: models.remove("--out")
    if not models: raise SystemExit(__doc__)
    db = MD.PP.load_db(); Rows = MD.manifest("test"); ID = [r["step_id"] for r in Rows]; multi = np.array([r["flag"] == "multi" for r in Rows])
    U, INV = np.unique(np.array([r["dialogue"] for r in Rows]), return_inverse=True); IDX = np.random.default_rng(SEED).integers(0, len(U), (NB, len(U)))

    def bratio(num, den, mask):
        n_, d_ = np.bincount(INV[mask], num[mask], len(U)), np.bincount(INV[mask], den[mask], len(U)); b = n_[IDX].sum(1) / np.maximum(d_[IDX].sum(1), 1)
        return float(num[mask].sum() / max(den[mask].sum(), 1)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    def bdiff(x, y, mask):
        d = x - y; n_, c_ = np.bincount(INV[mask], d[mask], len(U)), np.bincount(INV[mask], minlength=len(U)).astype(float); b = n_[IDX].sum(1) / np.maximum(c_[IDX].sum(1), 1)
        return float(d[mask].mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    def arrs(S):
        g = lambda fn: np.array([fn(s) for s in S], float)
        return {"exact": g(lambda s: s["exact"]), "pe_n": g(lambda s: sum(s["per_exact"].values())), "pe_d": g(lambda s: len(s["per_exact"])), "pdb_n": g(lambda s: sum(s["per_db"].values())),
                "dom_n": g(lambda s: 2 * s["dom_tp"]), "dom_d": g(lambda s: 2 * s["dom_tp"] + s["dom_fp"] + s["dom_fn"]), "sl_n": g(lambda s: 2 * s["tp"]), "sl_d": g(lambda s: 2 * s["tp"] + s["fp"] + s["fn"])}
    ones = np.ones(len(Rows))
    row = lambda A: {"turn_exact": bratio(A["exact"], ones, multi), "per_domain_exact": bratio(A["pe_n"], A["pe_d"], multi), "per_domain_db": bratio(A["pdb_n"], A["pe_d"], multi),
                     "domain_set_f1": bratio(A["dom_n"], A["dom_d"], multi), "slot_f1": bratio(A["sl_n"], A["sl_d"], multi)}
    by_id = lambda rows, key: (lambda d: [d[i] for i in ID])({r["step_id"]: r[key] for r in rows})
    T5 = None; f = MD.OUT / "t5dst_md_test.json"
    if f.exists():
        J = json.load(open(f)); raw = by_id(J["rows"], "raw")
        T5 = [MD.score_md("" if x.strip() == "none" else "\n".join(p.strip() for p in x.split(" | ")), r["golds"], db) for x, r in zip(raw, Rows)]
    res = {"multi_domain_turns": int(multi.sum()), "test_turns": len(Rows), "dialogues": len(U), "models": {}}
    for m in models:
        Sc, miss = {}, []
        f = MD.OUT / "eval" / f"{m}.json"
        if f.exists():
            E = json.load(open(f)); assert E["ids"] == ID, f
            for n in ("Base-MD", "SAC-MD-Text", "SAC-MD"): Sc[n] = E["arms"][n]["score"]
        else: miss += ["Base-MD", "SAC-MD-Text", "SAC-MD"]
        if T5 is not None: Sc["T5-DST-MD"] = T5
        else: miss.append("T5-DST-MD")
        for k in (0, 10):
            fs = sorted(glob.glob(str(MD.OUT / "pdst" / f"{m}_k{k}" / "test_shard*of*.json"))); J = [json.load(open(x)) for x in fs]
            rows = [r for j in J for r in j["rows"]]
            if not J or len(J) != J[0]["nshard"] or sorted(r["step_id"] for r in rows) != sorted(ID): miss.append(f"PDST-MD k={k}"); continue
            Sc[f"PDST-MD k={k}"] = [MD.score_md(t, r["golds"], db) for t, r in zip(by_id(rows, "text"), Rows)]
        A = {n: arrs(s) for n, s in Sc.items()}; out = {"rows": {n: row(A[n]) for n in ARMS if n in A}, "missing": miss, "contrasts": {}}
        for x, y in (("SAC-MD", "Base-MD"), ("SAC-MD", "SAC-MD-Text"), ("T5-DST-MD", "SAC-MD")):
            if x in A and y in A: out["contrasts"][f"{x} minus {y}"] = bdiff(A[x]["exact"], A[y]["exact"], multi)
        res["models"][m] = out
        f3 = lambda t: f"{t[0]:.3f}"
        print(f"{m} ({int(multi.sum())} multi-domain turns)" + (f"; missing: {', '.join(miss)}" if miss else ""))
        for n, v in out["rows"].items(): print(f"  {n:13s} turn exact {f3(v['turn_exact'])}  per-domain exact {f3(v['per_domain_exact'])}  domain-set F1 {f3(v['domain_set_f1'])}")
        for k, v in out["contrasts"].items(): print(f"  {k}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    if len(models) > 1 and all("SAC-MD minus SAC-MD-Text" in v["contrasts"] for v in res["models"].values()):
        res["criterion_met"] = all(v["contrasts"]["SAC-MD minus SAC-MD-Text"][0] > 0 and v["contrasts"]["SAC-MD minus SAC-MD-Text"][1] > 0 for v in res["models"].values())
        print("SAC-MD above SAC-MD-Text with an interval excluding zero on every model:", res["criterion_met"])
    out_file.parent.mkdir(parents=True, exist_ok=True); out_file.write_text(json.dumps(res, indent=1)); print("wrote", out_file)


if __name__ == "__main__":
    main()
