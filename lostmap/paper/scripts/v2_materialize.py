#!/usr/bin/env python
"""Materialize v2 pre-response features per model, in the same row order as the frozen labels.

The v2 extraction stores pre-response vectors sharded by dialogue. The label arrays in
`belief/labels.npz` are ordered by the frozen `bs1_belief_state/feat/{split}_ids.json`. This writes
`belief_v2/{model}/feat/{split}_h_L{layer}.npy` in that same order so every downstream probe can
treat models interchangeably.

  --model qwen7b --layer -1     (-1 selects the anchor, the .71 depth entry of the frozen grid)
"""
import argparse, json, sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
from latent_geometry import paths as lg  # noqa
DAT = lg.local_data_root() / "bs1_belief_state"; V2 = lg.local_data_root() / "belief_v2"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--splits", default="train,dev"); a = ap.parse_args()
    src = V2 / a.model; out = src / "feat"; out.mkdir(parents=True, exist_ok=True)
    shards = sorted(src.glob("pre_shard*.npz"))
    layers = sorted(int(k.rsplit("_L", 1)[1]) for k in np.load(shards[0]).files if k.startswith("PRE_L"))
    layer = layers[-2] if a.layer < 0 else a.layer
    pos, vecs = {}, []
    n = 0
    for p in shards:
        z = np.load(p, allow_pickle=True)
        for m in (json.loads(x) for x in z["meta"]): pos[m["step_id"]] = n; n += 1
        vecs.append(z[f"PRE_L{layer}"])
    H = np.concatenate(vecs); assert len(H) == n, (len(H), n)
    print(f"{a.model}: {n} extracted turns at layer {layer}, dim {H.shape[1]}")
    for split in a.splits.split(","):
        ids = json.load(open(DAT / f"feat/{split}_ids.json"))
        miss = [i for i in ids if i not in pos]
        assert not miss, f"{split}: {len(miss)} label rows have no extracted vector, first {miss[:3]}"
        A = H[[pos[i] for i in ids]].astype(np.float32)
        np.save(out / f"{split}_h_L{layer}.npy", A)
        print(f"  {split}: {A.shape} -> {out / f'{split}_h_L{layer}.npy'}")
    json.dump({"model": a.model, "layer": layer, "layers": layers, "n_extracted": n},
              open(out / f"manifest_L{layer}.json", "w"), indent=1)
    print("MATERIALIZE_DONE")

if __name__ == "__main__": main()
