#!/usr/bin/env python
"""Multi-domain extension, step 2 (GPU): decision-site states of the Base-MD prompt and, with --draft, the Base-MD draft.

  md_extract.py --model MODEL --split train|dev|test [--shard I --nshard N] [--draft]

The 64-line window of each turn, the search prompt asking for one query line per domain (md_common.QUERY_STEP_MD), the
state at the decision site at the probe's decision layer (CALIBRATION_<model>.json, Section 5). --draft also generates
the Base-MD draft (greedy, at most 120 new tokens); the paper drafts dev and test and runs train forward only. Rows of a
shard are manifest rows shard::nshard (the paper: 8 shards for train, 4 for dev and test).
Writes data/multidomain/<model>/<split>_shard<I>of<N>.npy (float16 states) and .json (step ids, drafts); refuses to overwrite.
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import md_common as M
import numpy as np
C = M.C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--split", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()
    Ld = json.load(open(M.R / f"results/breakpoint_v2/CALIBRATION_{a.model}.json"))["S"]["layer"]
    od = M.STATES / a.model; od.mkdir(parents=True, exist_ok=True); stem = od / f"{a.split}_shard{a.shard}of{a.nshard}"
    if Path(str(stem) + ".json").exists(): raise SystemExit(f"{stem}.json exists; refusing to overwrite")
    D = M.manifest(a.split)[a.shard::a.nshard]
    m = C.Model(a.model); t = m.t; H, rows, t0 = [], [], time.time()
    for n, x in enumerate(D):
        base = "\n".join(M.window(x["context_text"])); ptxt = C.PRE + base + M.QUERY_STEP_MD; qc = len(C.PRE + base); r = {"step_id": x["step_id"]}
        if a.draft:
            hs, r["draft"] = m.pre_and_action(ptxt, qc, max_new=M.MD_TOKENS); H.append(np.asarray(hs[Ld], np.float16))
        else:
            ids_, _o, _c, _H = m.MK.prepare(ptxt, qc)
            with t.no_grad(): o = m.lm(input_ids=ids_.to(m.dev), output_hidden_states=True, use_cache=False)
            H.append(o.hidden_states[Ld][0, -1].to(t.float16).cpu().numpy())
        rows.append(r)
        if (n + 1) % 500 == 0: print(f"  {n + 1}/{len(D)} {(time.time() - t0) / 60:.1f}m", flush=True)
    np.save(str(stem) + ".npy", np.stack(H) if H else np.zeros((0, 0), np.float16))
    json.dump({"model": a.model, "split": a.split, "shard": a.shard, "nshard": a.nshard, "layer": Ld, "draft": a.draft, "query_step": M.QUERY_STEP_MD,
               "rows": rows, "wall_minutes": (time.time() - t0) / 60}, open(str(stem) + ".json", "w"))
    print(f"MD_EXTRACT_DONE {stem} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
