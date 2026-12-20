#!/usr/bin/env python
"""Exact-value readability at the VALUE-EMISSION position.
For every PRE_k3 instance of the frozen E3 paired-localization population (same dialogues, same (turn, slot, value)
keys, train and dev), rebuild the byte-identical decision-site prompt (run_belief_b4_extract.encode) and append the
teacher-forced emission prefix "domain: {dom}; {slot}:" as the assistant continuation. The hidden state at the final
token (the colon, i.e. the position from which the value would be emitted) is saved at every layer.
Output: $LWAM_DATA/belief_v2/{model}/emit_k3_shard{i}of{n}.npz  (keys EMIT_L{l}, meta). Nothing frozen is written."""
import argparse, json, sys, time, collections
import numpy as np
from pathlib import Path
import importlib.util as iu
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2])); sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
from latent_geometry import paths as lg  # noqa
import belief_models as BM
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
PL = _L("e3pair", R / "scripts/v2_e3_paired_localization.py")
DAT, V2, ART = PL.DAT, PL.V2, PL.ART
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); D = V2 / a.model; od = D; out = od / f"emit_k3_shard{a.shard}of{a.nshard}.npz"
    if out.exists(): raise SystemExit(f"REFUSING_OVERWRITE {out}")
    lab = np.load(ART / "labels.npz", allow_pickle=True); vocab = json.loads(str(lab["vocab"]))
    steps = [json.loads(l) for l in open(DAT / "steps.jsonl")]; ctx = {(r["dialogue"], r["k"]): r["context_text"] for r in steps}
    mm = PL.load_meta(D, "mentions_shard*.npz"); pm = PL.load_meta(D, "pre_shard*.npz")
    inst, _ = PL.build_inst(mm, pm, vocab, steps)
    items = []   # one row per (dialogue, k, slot, value): the PRE_k3 population, both splits
    for (pos, s), lst in inst.items():
        if pos != "PRE_k3": continue
        for i, c, sp, d, key in lst: items.append({"dialogue": d, "k": pm[i]["k"], "slot": s, "value": key[2], "split": sp, "cls": c, "pre_row": i})
    items.sort(key=lambda r: (r["dialogue"], r["k"], r["slot"])); n_all = len(items)
    items = items[a.shard::a.nshard]
    if a.limit: items = items[:a.limit]
    B = BM.load(a.model); LAYERS = B.layers; print(f"{a.model}: {n_all} PRE_k3 instances total, shard {a.shard}/{a.nshard} -> {len(items)}, layers {len(LAYERS)}", flush=True)
    vecs = {li: [] for li in LAYERS}; meta = []; t0 = time.time(); Lb_check = 0
    for n, it in enumerate(items):
        dom, slot = it["slot"].split("-", 1); suffix = f"domain: {dom}; {slot}:"
        ids, off, c_off, L_b, base = B.encode(ctx[(it["dialogue"], it["k"])], suffix)
        o = B.forward(ids); N = ids.shape[1]
        for li in LAYERS: vecs[li].append(B.hs(o, li)[0, N - 1].float().cpu().numpy().astype(np.float16))
        meta.append({**it, "suffix": suffix, "L_b": int(L_b), "N": int(N)})
        if (n + 1) % 200 == 0: print(f"  shard{a.shard}: {n+1}/{len(items)}, {(time.time()-t0)/60:.1f} min", flush=True)
    np.savez_compressed(out, meta=np.array([json.dumps(m) for m in meta], dtype=object), **{f"EMIT_L{li}": np.stack(vecs[li]) for li in LAYERS})
    print(f"EMIT_DONE {a.model} shard{a.shard}of{a.nshard} n={len(meta)} {(time.time()-t0)/60:.1f} min", flush=True)
if __name__ == "__main__": main()
