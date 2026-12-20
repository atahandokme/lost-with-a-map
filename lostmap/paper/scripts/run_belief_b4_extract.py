#!/usr/bin/env python
"""B4 extraction: hidden states at value-mention positions and at pre-response positions.

Prompt construction is byte-identical to the cached PRE activations (run_bs1_belief_state.py):
system prompt plus the rendered history as one user message, generation prompt appended.
Attention is causal and the history is append-only, so the hidden state at a mention position is
identical in every later context; one pass over a dialogue's final context therefore recovers every
mention position in that dialogue exactly.

  --mentions --shard i --nshard n    per dialogue: MENTION mean/last and USRLAST vectors, all layers
  --pre      --shard i --nshard n    per turn: the pre-response position, all layers
"""
import argparse, json, sys, collections, time
import numpy as np
from pathlib import Path
import importlib.util as iu
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
from latent_geometry import paths as lg  # noqa
import belief_models as BM
DAT = lg.local_data_root() / "bs1_belief_state"; OUT = lg.local_data_root() / "belief_bindings"; OUT.mkdir(exist_ok=True)
MODEL = "omni"; BACKEND = None
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
P8 = _L("run_phase8b_dynamics", R / "scripts" / "run_phase8b_dynamics.py")
N_TRAIN_DIALOGUES = 3000          # pilot default; the v2 protocol uses every train dialogue
SEED_SUBSET = 954700

def canon(v): return v[0].strip().lower() if isinstance(v, list) else str(v).strip().lower()

def rows_by_dialogue():
    rows = [json.loads(l) for l in open(DAT / "steps.jsonl")]
    by = collections.defaultdict(list)
    for r in rows: by[r["dialogue"]].append(r)
    for d in by: by[d].sort(key=lambda r: r["k"])
    return by

def chosen_dialogues(by):
    dev = sorted({d for d, rs in by.items() if rs[0]["split"] == "dev"})
    tr = sorted({d for d, rs in by.items() if rs[0]["split"] == "train"})
    if N_TRAIN_DIALOGUES <= 0: return dev + tr          # v2: every train dialogue
    rng = np.random.default_rng(SEED_SUBSET); rng.shuffle(tr)
    return dev + sorted(tr[:N_TRAIN_DIALOGUES])

def user_lines(context_text):
    """(char_start, char_end, utterance) of every 'User:' line, in order."""
    out, pos = [], 0
    for line in context_text.split("\n"):
        if line.startswith("User:"):
            s = pos + len("User:"); out.append((s, pos + len(line), line[len("User:"):].strip()))
        pos += len(line) + 1
    return out

def setup():
    global BACKEND
    if BACKEND is None: BACKEND = BM.load(MODEL)
    return BACKEND.model, BACKEND, BACKEND.torch

def encode(backend, context_text, suffix=""):
    """(input_ids [1,N], offset mapping, char offset of the context, L_b, full string)."""
    ids, off, c_off, L_b, base = backend.encode(context_text, suffix)
    return {"input_ids": ids}, off, c_off, L_b, base

def tok_span(off, c0, c1):
    """Token indices whose characters intersect [c0, c1)."""
    return [i for i, (a, b) in enumerate(off) if b > c0 and a < c1 and b > a]

def run_mentions(shard, nshard):
    mdl, proc, torch = setup(); LAYERS = proc.layers; od = OUT / MODEL; od.mkdir(parents=True, exist_ok=True)
    by = rows_by_dialogue(); dl = chosen_dialogues(by)[shard::nshard]
    meta, vecs = [], {p: {li: [] for li in LAYERS} for p in ("MENTION_MEAN", "MENTION_LAST", "USRLAST")}
    t0 = time.time(); nofit = 0
    for n, d in enumerate(dl):
        rs = by[d]; last = rs[-1]
        enc, off, c_off, L_b, base = encode(proc, last["context_text"])
        if off is None: nofit += 1; continue
        ul = user_lines(last["context_text"])
        o = proc.forward(enc["input_ids"])
        H = {li: proc.hs(o, li)[0].float().cpu().numpy() for li in LAYERS}
        seen = {}
        for r in rs:
            for s, v in r["slot_values"].items():
                key = (s, canon(v))
                if key in seen: continue
                alias = [str(x).strip().lower() for x in (v if isinstance(v, list) else [v])]
                hit = None
                for q, (a, b, utt) in enumerate(ul):
                    if q > r["k"]: break
                    lu = utt.lower()
                    for al in alias:
                        if al and al in lu:
                            cs = c_off + a + 1 + lu.index(al); hit = (q, cs, cs + len(al), c_off + b); break
                    if hit: break
                if not hit: continue
                q, cs, ce, ue = hit
                ts = tok_span(off, cs, ce); tu = tok_span(off, ue - 1, ue)
                if not ts or not tu: continue
                seen[key] = True
                meta.append({"dialogue": d, "split": rs[0]["split"], "slot": s, "value": canon(v), "mention_turn": q, "n_tokens": len(ts)})
                for li in LAYERS:
                    vecs["MENTION_MEAN"][li].append(H[li][ts].mean(0)); vecs["MENTION_LAST"][li].append(H[li][ts[-1]]); vecs["USRLAST"][li].append(H[li][tu[-1]])
        if (n + 1) % 25 == 0: print(f"  shard{shard}: {n+1}/{len(dl)} dialogues, {len(meta)} instances, {(n+1)/(time.time()-t0):.2f} dlg/s", flush=True)
    np.savez_compressed(od / f"mentions_shard{shard}.npz", meta=np.array([json.dumps(m) for m in meta], dtype=object),
                        **{f"{p}_L{li}": np.stack(vecs[p][li]).astype(np.float16) if meta else np.zeros((0, 3584), np.float16) for p in vecs for li in LAYERS})
    print(f"shard{shard} MENTIONS_DONE {len(meta)} instances from {len(dl)} dialogues, {nofit} tokenizer mismatches, {(time.time()-t0)/60:.1f} min", flush=True)

def run_pre(shard, nshard):
    mdl, proc, torch = setup(); LAYERS = proc.layers; od = OUT / MODEL; od.mkdir(parents=True, exist_ok=True)
    by = rows_by_dialogue(); dl = chosen_dialogues(by)[shard::nshard]
    meta, vecs = [], {li: [] for li in LAYERS}
    t0 = time.time()
    for n, d in enumerate(dl):
        for r in by[d]:
            enc, off, c_off, L_b, base = encode(proc, r["context_text"])
            o = proc.forward(enc["input_ids"])
            for li in LAYERS:
                vecs[li].append(proc.hs(o, li)[0, L_b - 1].float().cpu().numpy().astype(np.float16))
            meta.append({"dialogue": d, "split": r["split"], "k": r["k"], "step_id": r["step_id"]})
        if (n + 1) % 25 == 0: print(f"  shard{shard}: {n+1}/{len(dl)} dialogues, {len(meta)} turns, {(time.time()-t0)/60:.1f} min", flush=True)
    np.savez_compressed(od / f"pre_shard{shard}.npz", meta=np.array([json.dumps(m) for m in meta], dtype=object),
                        **{f"PRE_L{li}": np.stack(vecs[li]) for li in LAYERS})
    print(f"shard{shard} PRE_DONE {len(meta)} turns, {(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mentions", action="store_true"); ap.add_argument("--pre", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--model", default="omni"); ap.add_argument("--v2", action="store_true"); a = ap.parse_args()
    MODEL = a.model
    if a.v2:
        N_TRAIN_DIALOGUES = 0
        OUT = lg.local_data_root() / "belief_v2"; OUT.mkdir(exist_ok=True)
    if a.mentions: run_mentions(a.shard, a.nshard)
    if a.pre: run_pre(a.shard, a.nshard)
