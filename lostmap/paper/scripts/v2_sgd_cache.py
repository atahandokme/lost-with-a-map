#!/usr/bin/env python
"""SGD activation caching at the frozen canonical PRE site, plus historical mention sites."""
import argparse, json, sys, time
import numpy as np, torch
from pathlib import Path
import importlib.util as iu
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
E7 = _L("e7c", R / "scripts" / "v2_e7c_closedloop.py"); NT = _L("nt", R / "scripts" / "v2_nat_toy.py")
EX = E7.EX
SGD = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + "/sgd"))
CTX = 64

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--split", default="fit")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    EX.MODEL = a.model
    _, M, _ = EX.setup(); dev = "cuda"
    layer = NT.ANCHOR[a.model]
    lm = M.model; lm.eval()
    for p in lm.parameters(): p.requires_grad_(False)
    import hashlib as _hl
    _rec_sha = _hl.sha256((SGD / "sgd_v1_records.json").read_bytes()).hexdigest()
    _sub_sha = _hl.sha256((SGD / "sgd_v1_subsample.json").read_bytes()).hexdigest()
    recs = json.load(open(SGD / "sgd_v1_records.json"))
    sub = json.load(open(SGD / "sgd_v1_subsample.json"))[a.split]
    idxs = sub[a.shard::a.nshard]
    print(f"  {a.model} layer {layer}, {len(idxs)} records ({a.split} shard {a.shard}/{a.nshard})", flush=True)
    PRE, MEN, meta = [], [], []
    t0 = time.time()
    for n, i in enumerate(idxs):
        r = recs[i]
        lines = r["history"].split("\n")[-CTX:]
        hist = "\n".join(lines)
        # FROZEN PRE: EX.encode on the context alone, hidden state at L_b - 1. Identical convention
        # to run_belief_b4_extract.py:117. Never the chat generation prompt.
        enc, off, c_off, L_b, _ = EX.encode(M, hist)
        if off is None or enc["input_ids"].shape[1] > 3000: continue
        with torch.no_grad():
            o = lm(input_ids=enc["input_ids"].to(dev), output_hidden_states=True)
        H = o.hidden_states[layer][0].float()
        # NUMERICAL AMENDMENT 2026-09-12: float32, not float16. One checkpoint legitimately produces a
        # massive activation exceeding the float16 finite range (65,500), which serialised to inf and
        # poisoned every cache-dependent analysis. Serialization precision only: the activation, layer,
        # site, split, seed, probe and metric are unchanged.
        PRE.append(H[L_b - 1].cpu().numpy().astype(np.float32))
        # mention site: last token of the literal span of the most recent localizable value mention
        mvec, mslot, mdist = None, None, None
        base = 0; starts = {}
        for li, ln in enumerate(lines): starts[li] = base; base += len(ln) + 1
        for k, m_ in sorted(r["vmeta"].items()):
            if not m_["localizable"] or m_["last_mention"] is None: continue
            val = r["V"][k]
            pos = hist.lower().rfind(val)
            if pos < 0: continue
            sp = EX.tok_span(off, c_off + pos, c_off + pos + len(val))
            if not sp or sp[-1] >= L_b: continue
            mvec, mslot, mdist = H[sp[-1]].cpu().numpy().astype(np.float32), k, m_["distance"]
            break
        MEN.append(mvec if mvec is not None else np.zeros(H.shape[1], np.float32))
        meta.append({"idx": i, "service": r["service"], "intent": r["intent"], "S": r["S"],
                     "V": r["V"], "R": r["R"], "rebind": r["rebind"], "vmeta": r["vmeta"],
                     "men_slot": mslot, "men_dist": mdist, "men_ok": bool(mvec is not None)})
        if (n + 1) % 500 == 0: print(f"  {n+1}/{len(idxs)}, {(time.time()-t0)/60:.1f} min", flush=True)
    _pre, _men = np.stack(PRE), np.stack(MEN)
    # invariant, immediately after extraction: a non-finite value here means the serialization cannot
    # represent an activation the model actually produced. Fail loudly rather than write it.
    for _n, _a in (("PRE", _pre), ("MEN", _men)):
        _bad = int((~np.isfinite(_a)).sum())
        assert _bad == 0, f"{_n} contains {_bad} non-finite values after extraction; refusing to write"
    _out = SGD / f"cache_{a.model}_{a.split}_shard{a.shard}.npz"
    np.savez_compressed(_out, PRE=_pre, MEN=_men, meta=np.array([json.dumps(m) for m in meta]))
    # invariant again after reload, so a serialization-time overflow cannot pass silently
    _z = np.load(_out)
    for _n in ("PRE", "MEN"):
        _bad = int((~np.isfinite(_z[_n])).sum())
        assert _bad == 0, f"{_n} contains {_bad} non-finite values after reload; serialization lost range"
    _log = {"model": a.model, "split": a.split, "shard": a.shard, "layer": layer,
            "dtype": str(_pre.dtype), "n_rows": int(_pre.shape[0]), "hidden": int(_pre.shape[1]),
            "max_abs_PRE": float(np.abs(_pre).max()), "max_abs_MEN": float(np.abs(_men).max()),
            "n_nonfinite_PRE": 0, "n_nonfinite_MEN": 0,
            "float16_max": 65500.0,
            "would_overflow_float16": bool(np.abs(_pre).max() > 65500.0 or np.abs(_men).max() > 65500.0),
            "records_sha256": _rec_sha, "subsample_sha256": _sub_sha,
            "amendment": "SGD_CACHE_FLOAT32_AMENDMENT"}
    json.dump(_log, open(str(_out).replace(".npz", ".cachelog.json"), "w"), indent=1)
    print(f"SGD_CACHE_LOG {json.dumps(_log)}", flush=True)
    print(f"SGD_CACHE_DONE {len(PRE)}")

if __name__ == "__main__": main()
