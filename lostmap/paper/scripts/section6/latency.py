#!/usr/bin/env python
"""Per-decision latency and added memory of the controller (Section 6.3, Table 39). Optional; GPU.

Protocol: one GPU, batch size 1, the first N logged search decisions (default 300) of the TEST1000 Base LM runs in the order of
the goal list; wall time between device synchronizations. The Base LM draft is the shared reference (it also yields the
decision-site state). Timed per decision:
  base_draft             the draft itself (prefill + greedy decoding)
  sac_p                  SAC-P on the cached state: probe and Platt map, user evidence, edit, compile (lostmap.controller)
  sac_p_table39_routine  the routine timed for Table 39 (probe, evidence, resolution, compile)
  readout|selector, readout|full_step and, when their files exist, the tf-idf and encoder selectors (text_fit.py) and T5
  presence (the trained T5-DST), each alone and inside the controller.
Added memory is the peak allocated memory beyond the resident models. Numbers depend on the hardware and its load; they are
not expected to equal the paper's.
usage: latency.py --model MODEL [--n 300] [--runs results/section6/runs] [--t5 data/t5dst_TURNMATCHED]
"""
import argparse, glob, json, os, statistics as st, sys, time
from pathlib import Path
import numpy as np
os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "breakpoint"))
import bp_common as C, s6_run as X, s6_resolve as RES, s6_resolve2 as RS2, bp_analyze as A
from selector_attribution_replay import lsx_execute
from lostmap.controller import Controller
from lostmap.query import Database
PP, CN, E7 = C.PP, C.CN, C.E7; R = C.R; TS = R / "results/section6/text_selectors"


def main():
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--runs", default="results/section6/runs"); ap.add_argument("--t5", default=str(Path(os.environ.get("LWAM_DATA", str(R / "data"))) / "t5dst_TURNMATCHED"))
    a = ap.parse_args(); sync = torch.cuda.synchronize
    MAN = json.load(open(R / "results/section6/MANIFEST_S6.json")); order = {s: i for i, s in enumerate(MAN["s6test"])}
    G = {g["seed"]: g for f in glob.glob(str(R / a.runs / a.model / "BASE" / "test1000_shard*.json")) for g in json.load(open(f))["goals"]}
    dec = []
    for seed in sorted(G, key=lambda s: order[s]):
        ctx = []
        for t in G[seed]["turns"]:
            ctx.append("User: " + t["user"])
            if t.get("eval"): dec.append({"seed": seed, "t": t["t"], "win": list(ctx[-E7.CTX:])})
            ctx.append("System: " + t["system"])
        if len(dec) >= a.n: break
    dec = dec[:a.n]
    M = C.Model(a.model); gate = X.Gate(a.model); VOC = C.value_vocab(); db = PP.load_db(); ctrl = Controller.named("SAC-P", db=Database(PP.DBD))
    sel = {}
    if (TS / "sel_bow.joblib").exists():
        import joblib
        BOW = joblib.load(TS / "sel_bow.joblib"); PLB = json.load(open(TS / "sel_bow.json"))["platt"][a.model]["ab"]; sel["bow"] = (BOW, PLB)
    if (TS / "sel_enc.joblib").exists():
        import joblib
        from sentence_transformers import SentenceTransformer
        ENC = joblib.load(TS / "sel_enc.joblib"); PLE = json.load(open(TS / "sel_enc.json"))["platt"][a.model]["ab"]
        enc = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda"); sel["enc"] = (ENC, PLE); etok = enc.tokenizer; MAXL = enc.max_seq_length

        def fitwin(text):                     # drop whole lines from the front until the window fits (as text_encode.py)
            lines = text.split("\n"); n = [len(etok(l, add_special_tokens=False)["input_ids"]) for l in lines]; k = 0
            while k < len(lines) - 1 and sum(n[k:]) > MAXL - 2: k += 1
            return "\n".join(lines[k:])
    t5dir = Path(a.t5); T5 = None
    if (t5dir / "SELECTION.json").exists(): t5dir = t5dir / f"epoch{json.load(open(t5dir / 'SELECTION.json'))['selected_epoch']}"
    if t5dir.exists():
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        T5TOK = AutoTokenizer.from_pretrained(t5dir); T5TOK.truncation_side = "left"; T5 = AutoModelForSeq2SeqLM.from_pretrained(t5dir).to("cuda").eval()
    sync(); resident = torch.cuda.memory_allocated(); res, peak = {}, {}

    def timed(arm, fn):
        torch.cuda.reset_peak_memory_stats(); sync(); t0 = time.perf_counter(); out = fn(); sync(); res.setdefault(arm, []).append(time.perf_counter() - t0)
        peak[arm] = max(peak.get(arm, 0), torch.cuda.max_memory_allocated() - resident); return out
    heads = lambda z, W, B, ab, E: (lambda raw: {s: float(A.post(raw[C.SLOTS.index(s)], ab)) for s in E})(1 / (1 + np.exp(-(np.asarray(z @ W).ravel() + B))))
    for i, d in enumerate(dec):
        win = d["win"]; text = "\n".join(win); ptxt, qc = M.prompt(win)
        hs, q = timed("base_draft", lambda: M.pre_and_action(ptxt, qc)); qdom, qraw = CN.parse_query_v2(q); qraw = qraw or {}
        if qdom not in C.DOMS: continue
        E = [s for s in PP.CONSTRAIN.get(qdom, ()) if s in C.SLOTS]
        timed("sac_p", lambda: ctrl.edit(q, win, gate(hs, qdom, qraw)["S_post"]))
        fns = {"readout": lambda: gate(hs, qdom, qraw)["S_post"]}
        if "bow" in sel: fns["bow"] = lambda: heads(sel["bow"][0]["vectorizer"].transform([text]), sel["bow"][0]["W"], sel["bow"][0]["B"], sel["bow"][1], E)
        if "enc" in sel: fns["enc"] = lambda: heads((enc.encode([fitwin(text)], convert_to_numpy=True, normalize_embeddings=True) - sel["enc"][0]["mu"]) / sel["enc"][0]["sd"], sel["enc"][0]["W"], sel["enc"][0]["B"], sel["enc"][1], E)
        if T5 is not None:
            def t5p():
                seq = "\n".join(l.replace("User: ", "user: ", 1).replace("System: ", "system: ", 1) for l in win)
                e = T5TOK(seq, max_length=512, truncation=True, return_tensors="pt").to("cuda")
                with torch.no_grad(): o = T5.generate(**e, max_length=64, num_beams=1)
                raw = T5TOK.decode(o[0], skip_special_tokens=True).strip(); st_ = {}
                if raw != "none":
                    for seg in raw.split(" | "):
                        pd, pk = CN.parse_query_v2(seg)
                        if pd: st_[pd] = pk or {}
                t5s = st_.get(qdom) or {}; return {s: (1.0 if s in t5s else 0.0) for s in E}
            fns["t5_presence"] = t5p
        for nm, fn in fns.items():
            timed(f"{nm}|selector", fn)
            timed(f"{nm}|full_step", lambda fn=fn: lsx_execute(qdom, qraw, {s: RS2.evidence(qdom, s, win) for s in E}, fn(), VOC, db))
        def table39_routine():
            gt = gate(hs, qdom, qraw); fields = dict(qraw)
            for s_ in E:
                ev = RS2.evidence(qdom, s_, win); v = RES.resolve(qdom, s_, win); p = gt["S_post"][s_]
                if s_ not in fields and p > .70 and v is not None and v != "dontcare" and X.legal(qdom, s_, v, VOC, db): fields[s_] = v
                elif s_ in fields and p < .50 and not ev: fields.pop(s_)
            return CN.parse_query_v2("domain: " + qdom + "".join(f"; {k}: {fields[k]}" for k in E if k in fields))
        timed("sac_p_table39_routine", table39_routine)
        if (i + 1) % 50 == 0: print(f"  {i + 1}/{len(dec)}", flush=True)
    summ = lambda x: {"n": len(x), "median_ms": 1000 * st.median(x), "p95_ms": 1000 * float(np.percentile(x, 95)), "mean_ms": 1000 * st.mean(x)}
    out = {"model": a.model, "gpu": torch.cuda.get_device_name(0), "n_decisions": len(dec), "arms": {k: {**summ(v), "peak_added_mib": peak[k] / 2 ** 20} for k, v in res.items()}}
    (R / f"results/section6/LATENCY_{a.model}.json").write_text(json.dumps(out, indent=1))
    for k, v in out["arms"].items(): print(f"{k:28s} median {v['median_ms']:9.2f} ms  p95 {v['p95_ms']:9.2f} ms  added peak {v['peak_added_mib']:8.1f} MiB")


if __name__ == "__main__":
    main()
