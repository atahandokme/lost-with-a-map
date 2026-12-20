#!/usr/bin/env python
"""Text selectors, step 2c (GPU): decision-layer states of logged turns, for the fixed-prefix replay of text_replay.py.

  --pop test  every search turn of the TEST1000 Base LM runs (windows of texts_test_<model>.jsonl); the regenerated draft
              must equal the logged draft of the run
  --pop e11   the human-authored turns (realtext_replay.py does not keep their states)
Same prompt and engine as the closed loop (bp_common.Model.prompt + pre_and_action, search prompt v2). Keeps the
calibrated decision layer (float16) and the regenerated draft. Writes
results/section6/text_selectors/states_<pop>_<model>_shard<i>of<k>.{npy,json}.
usage: decision_states.py --model MODEL --pop test|e11 [--shard i --nshard k] [--limit N]
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
sys.path.insert(0, str(Path(__file__).parents[1] / "breakpoint"))
import bp_common as C
R = C.R; OUT = R / "results/section6/text_selectors"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--pop", required=True, choices=["test", "e11"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); stem = OUT / f"states_{a.pop}_{a.model}_shard{a.shard}of{a.nshard}"
    if Path(str(stem) + ".json").exists(): raise SystemExit(f"REFUSING_OVERWRITE {stem}")
    L = json.load(open(R / f"results/breakpoint_v2/CALIBRATION_{a.model}.json"))["S"]["layer"]
    if a.pop == "test":
        items = [(x["key"], x["text"].split("\n")) for x in map(json.loads, open(OUT / f"texts_test_{a.model}.jsonl"))]
    else:
        items = [(p["step_id"], p["context_text"].split("\n")) for p in json.load(open(R / "results/section6/realtext/REALTEXT_POPULATION.json"))]
    items = (items[:a.limit] if a.limit else items)[a.shard::a.nshard]
    M = C.Model(a.model); H, rows, t0 = [], [], time.time()
    for n, (key, lines) in enumerate(items):
        ptxt, qc = M.prompt(lines); hs, q = M.pre_and_action(ptxt, qc)
        H.append(hs[L]); rows.append({"key": key, "draft_regen": q})
        if (n + 1) % 100 == 0: print(f"  {n + 1}/{len(items)} {(time.time() - t0) / 60:.1f} min", flush=True)
    np.save(str(stem) + ".npy", np.stack(H))
    json.dump({"meta": {"model": a.model, "pop": a.pop, "layer": L, "shard": a.shard, "nshard": a.nshard, "limit": a.limit, "n": len(rows)}, "rows": rows}, open(str(stem) + ".json", "w"))
    print(f"DECISION_STATES_DONE {a.model} {a.pop} {a.shard}/{a.nshard} n={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
