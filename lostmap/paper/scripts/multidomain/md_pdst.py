#!/usr/bin/env python
"""Multi-domain extension (GPU): PDST-MD, the zero-shot Prompted DST adapted to several domains, on the test turns.

  md_pdst.py --model MODEL --k 0|10 [--shard I --nshard N] [--limit N]

The Prompted DST arm of Table 1 with one call per turn: the same 64-line window, greedy, '{' prefill; the [STATE]
instruction names all domains and asks for one nested JSON object; budget 240 new tokens (cap hits are counted); values
outside the database's legal values are dropped, a draft value is never borrowed, and an unparsable output executes an
empty state. With --k 10, ten exemplars retrieved over training-pool turns with at least one executable domain (Section 6
steps retrieval_pool and retrieval_embeddings). The paper ran 3 shards per arm on an H200 (Table 43 marks these rows).
Writes results/multidomain/pdst/<model>_k<k>/test_shard<I>of<N>.json; refuses to overwrite.
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import md_controller as K
import numpy as np
import s6_resolve as RES, s6_run as X
MD, C = K.MD, K.C
ES = {d: MD.ES(d) for d in MD.DOMS}
STATE = ("\n\n[STATE] Write the user's current state as one JSON object with one key for each domain the user is currently constraining. Domains: " + ", ".join(MD.DOMS)
         + ". Inside each domain write one JSON object. Allowed keys: " + "; ".join(f"{d}: {', '.join(ES[d])}" for d in MD.DOMS) + ". Include key/slots and values. Output only the JSON object.")


def first_obj(t):
    n = 0
    for i, c in enumerate(t):
        n += c == "{"; n -= c == "}"
        if n == 0 and c == "}": return t[:i + 1]
    return None


def parse(text):
    """-> {dom: {slot: raw}} or None; the inner objects go through the single-domain Prompted DST parser (s6_resolve.parse_state)."""
    t = first_obj(text)
    if t is None: return None
    try: o = json.loads(t)
    except Exception: return None
    if not isinstance(o, dict): return None
    r = {}
    for d, v in o.items():
        d = str(d).strip().lower()
        if d in MD.DOMS and isinstance(v, dict): r[d] = RES.parse_state(json.dumps({k: x for k, x in v.items() if not isinstance(x, (dict, list))}), d, ES[d]) or {}
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    od = MD.OUT / "pdst" / f"{a.model}_k{a.k}"; od.mkdir(parents=True, exist_ok=True); fn = od / (f"test_shard{a.shard}of{a.nshard}" + (f"_limit{a.limit}" if a.limit else "") + ".json")
    if fn.exists(): raise SystemExit(f"{fn} exists; refusing to overwrite")
    M = C.Model(a.model); MK, B = M.MK, M.B; import torch; gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    db = K.PP.load_db(); VOC = C.value_vocab(); D = MD.manifest("test")[a.shard::a.nshard]; D = D[:a.limit] if a.limit else D
    FS = EK = keep = None
    if a.k:
        from pdst_fewshot import FewShotRetriever
        FS = FewShotRetriever(); keep = [i for i, it in enumerate(FS.items) if {k.split("-")[0] for k in it["slot_values"]} & set(MD.DOMS)]; EK = FS.E[keep]

    def nested(it):
        o = {}
        for d in MD.DOMS:
            f = {k.partition("-")[2]: v for k, v in it["slot_values"].items() if k.partition("-")[0] == d and k.partition("-")[2] in ES[d]}
            if f: o[d] = {s: f[s] for s in ES[d] if s in f}
        return json.dumps(o, ensure_ascii=False)

    def block(win):
        u = [l for l in win if l.startswith("User: ")]; s = [l for l in win if l.startswith("System: ")]; qv = FS.query_vec(s[-1][8:] if s else "", u[-1][6:] if u else ""); out = []
        for n, j in enumerate(np.argsort(-(EK @ qv))[:a.k]):
            it = FS.items[keep[int(j)]]; L = [f"Example {n + 1}"] + ([f"System: {it['sys_utt']}"] if it["sys_utt"] else []) + [f"User: {it['usr_utt']}", nested(it)]; out.append("\n".join(L))
        return "\n\n".join(out) + "\n\n"
    R, t0, cap = [], time.time(), 0
    for n, x in enumerate(D):
        win = MD.window(x["context_text"]); txt = C.PRE + "\n".join(win) + STATE
        if FS is not None: txt = block(win) + txt
        pre = "{"; ids = B.encode(txt, pre)[0]; cont, _c, _l, _x = MK.generate(ids, ids.shape[1], [], max_new=240); g = len(B.tok.encode(cont, add_special_tokens=False)); cap += g >= 240
        p = parse(pre + cont); drop = 0; out = {}
        if p is not None:
            for d, f in p.items():
                out[d] = {}
                for s in ES[d]:
                    if s in f:
                        if f[s] is not None and X.legal(d, s, f[s], VOC, db): out[d][s] = f[s]
                        else: drop += 1
        R.append({"step_id": x["step_id"], "lm_output": (pre + cont)[:600], "text": MD.lines_text(out), "state_error": p is None, "illegal_drop": drop, "gen_tokens": g})
        if (n + 1) % 200 == 0: print(f"  {n + 1}/{len(D)} {(time.time() - t0) / 60:.1f}m", flush=True)
    json.dump({"model": a.model, "k": a.k, "gpu": gpu, "split": "test", "shard": a.shard, "nshard": a.nshard, "state_prompt": STATE, "max_new": 240,
               "cap_hits": cap, "rows": R}, open(fn, "w"))
    print(f"MD_PDST_DONE {fn} rows={len(R)} cap={cap} parse failures={sum(r['state_error'] for r in R)}", flush=True)


if __name__ == "__main__":
    main()
