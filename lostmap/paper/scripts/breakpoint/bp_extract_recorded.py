#!/usr/bin/env python
"""Section 5.2: recorded MultiWOZ probe-training population in the exact v2 SEARCH format.

Population: bs1_belief_state/steps.jsonl, split train (probe fit) or dev (probe hyperparameters), filtered exactly as
v2_latent_train.load_steps (single active domain in hotel/restaurant/attraction, >= 1 constrainable slot).
The recorded test split is never touched. Per step: SEARCH-PRE hidden state at every layer (fp16) + the model's
own native v2 query (greedy, the v2 BASE engine) -> labels:
  domain, gold-active constrained slots (+ values), requested attributes    (STRUCTURE targets)
  emitted slots of the native query                                          (DEPLOYMENT target)
usage: LIG_QUERY_PROMPT=v2 bp_extract_recorded.py --model qwen7b --split train --shard i --nshard k
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import bp_common as C

STEPS = C.DATA.parent / "bs1_belief_state" / "steps.jsonl"      # one record per MultiWOZ 2.2 user turn (run_bs1_belief_state.py)


def canon(v): return v[0].strip().lower() if isinstance(v, list) else str(v).strip().lower()


def load(split):
    out = []
    for l in open(STEPS):
        r = json.loads(l)
        if r["split"] != split: continue
        sv = {k: canon(v) for k, v in (r["slot_values"] or {}).items()}
        doms = {k.split("-", 1)[0] for k in sv}
        if len(doms) != 1: continue
        dom = doms.pop()
        if dom not in C.E7.DOMAINS: continue
        cons = {k.split("-", 1)[1]: v for k, v in sv.items() if k.split("-", 1)[1] in C.PP.CONSTRAIN.get(dom, ())}
        if not cons: continue
        out.append({"id": r["step_id"], "dialogue": r["dialogue"], "lines": r["context_text"].split("\n"),
                    "dom": dom, "cons": cons, "req": sorted({C.norm_req(x) for x in (r.get("requested") or [])
                                                             if x.split("-", 1)[0] == dom})})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--split", required=True, choices=["train", "dev"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    od = C.DATA / ("smoke" if a.limit else "recorded") / a.model; od.mkdir(parents=True, exist_ok=True)
    stem = od / f"rec_{a.split}_shard{a.shard}of{a.nshard}"
    if Path(str(stem) + ".json").exists(): raise SystemExit(f"REFUSING_OVERWRITE {stem}")
    steps = load(a.split)
    uni = hashlib.sha256(json.dumps([s["id"] for s in steps]).encode()).hexdigest()
    if a.limit: steps = steps[:a.limit]
    steps = steps[a.shard::a.nshard]
    M = C.Model(a.model)
    H, rows, t0 = [], [], time.time()
    for n, s in enumerate(steps):
        ptxt, qc = M.prompt(s["lines"])
        hs, q = M.pre_and_action(ptxt, qc)
        qdom, qraw = C.CN.parse_query_v2(q)
        H.append(hs)
        rows.append({"id": s["id"], "dialogue": s["dialogue"], "dom": s["dom"], "cons": s["cons"], "req": s["req"],
                     "query_text": q, "qdom": qdom, "emitted": sorted(k for k in (qraw or {}) if k in C.SLOTS),
                     "qraw": {k: v for k, v in (qraw or {}).items() if k in C.SLOTS}})
        if (n + 1) % 50 == 0: print(f"  {n+1}/{len(steps)} steps, {(time.time()-t0)/60:.1f} min", flush=True)
    np.save(str(stem) + ".npy", np.stack(H))
    json.dump({"meta": {"model": a.model, "split": a.split, "shard": a.shard, "nshard": a.nshard, "limit": a.limit,
                        "universe_sha256": uni, "n": len(rows), "layers": int(H[0].shape[0]),
                        "query_prompt_version": C.E7.QUERY_PROMPT_VERSION,
                        "query_step_sha256": hashlib.sha256(C.E7.QUERY_STEP.encode()).hexdigest(),
                        "site": "SEARCH-PRE (last prompt token), all hidden_states incl. embeddings"},
               "rows": rows}, open(str(stem) + ".json", "w"))
    print(f"BP_REC_DONE {a.model} {a.split} shard{a.shard}of{a.nshard} n={len(rows)}")


if __name__ == "__main__":
    main()
