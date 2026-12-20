#!/usr/bin/env python
"""SGD-4A append + SGD-4B select on the frozen SGD4_REBIND_V1 event set."""
import argparse, json, collections, time
import numpy as np, torch
from pathlib import Path
import importlib.util as iu
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import sys
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
E7 = _L("e7c", R / "scripts" / "v2_e7c_closedloop.py"); NT = _L("nt", R / "scripts" / "v2_nat_toy.py")
EX = E7.EX
SGD = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + "/sgd"))
OUT = R / "results" / "belief_v2" / "sgd"
CTX = 64

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1); a = ap.parse_args()
    EX.MODEL = a.model
    _, M, _ = EX.setup(); dev = "cuda"
    layer = NT.ANCHOR[a.model]
    lm = M.model; lm.eval()
    for p in lm.parameters(): p.requires_grad_(False)
    ev = json.load(open(SGD / "sgd4_shared_v1.json"))[a.shard::a.nshard]
    print(f"  {a.model} layer {layer}: {len(ev)} events", flush=True)
    rows = []; t0 = time.time(); drop = collections.Counter()
    for n, e in enumerate(ev):
        # History is one line per utt_idx, so line index == utt_idx before truncation.
        # Localize each site to ITS OWN stored anchor turn rather than rfind over the whole
        # history, which would otherwise pick up a later re-mention of the old value.
        all_lines = e["history"].split("\n")
        base = max(0, len(all_lines) - CTX)
        lines = all_lines[base:]
        hist = "\n".join(lines)
        io, jn = e["old_anchor_turn"] - base, e["new_anchor_turn"] - base
        if io < 0 or jn < 0 or io >= len(lines) or jn >= len(lines):
            drop["anchor_out_of_window"] += 1; continue
        enc, off, c_off, L_b, _ = EX.encode(M, hist)
        if off is None or enc["input_ids"].shape[1] > 3000:
            drop["encode"] += 1; continue
        low = hist.lower()
        starts = []; acc = 0
        for ln in lines:
            starts.append(acc); acc += len(ln) + 1
        # last occurrence of the value inside its own anchor line
        ro = lines[io].lower().rfind(e["v_old"]); rn = lines[jn].lower().rfind(e["v_new"])
        if ro < 0 or rn < 0:
            drop["value_not_in_anchor_line"] += 1; continue
        po, pn = starts[io] + ro, starts[jn] + rn
        assert low[po:po + len(e["v_old"])] == e["v_old"]
        assert low[pn:pn + len(e["v_new"])] == e["v_new"]
        so = EX.tok_span(off, c_off + po, c_off + po + len(e["v_old"]))
        sn = EX.tok_span(off, c_off + pn, c_off + pn + len(e["v_new"]))
        if not so or not sn or so[-1] >= L_b or sn[-1] >= L_b:
            drop["span"] += 1; continue
        if so[-1] == sn[-1]:
            drop["sites_collide"] += 1; continue
        with torch.no_grad():
            o = lm(input_ids=enc["input_ids"].to(dev), output_hidden_states=True)
        H = o.hidden_states[layer][0].float()
        rows.append({"event_id": e["event_id"], "service": e["service"], "slot": e["slot"],
                     "v_old": e["v_old"], "v_new": e["v_new"], "k_old": e["k_old"],
                     "multi": e["multi_candidate"], "calls": e["calls"],
                     "old_anchor_turn": e["old_anchor_turn"], "new_anchor_turn": e["new_anchor_turn"],
                     "k_new": e["k_new"], "n_calls": e["n_calls"], "turn": e["turn"],
                     "pos_old": int(so[-1]), "pos_new": int(sn[-1]), "pos_pre": int(L_b - 1),
                     "h_old": H[so[-1]].cpu().numpy().astype(np.float16),
                     "h_new": H[sn[-1]].cpu().numpy().astype(np.float16),
                     "h_pre": H[L_b - 1].cpu().numpy().astype(np.float16)})
        if (n + 1) % 200 == 0: print(f"  {n+1}/{len(ev)}, {(time.time()-t0)/60:.1f} min", flush=True)
    print("  drops:", dict(drop), flush=True)
    np.savez_compressed(SGD / f"sgd4s_vec_{a.model}_shard{a.shard}.npz",
                        h_old=np.stack([r["h_old"] for r in rows]),
                        h_new=np.stack([r["h_new"] for r in rows]),
                        h_pre=np.stack([r["h_pre"] for r in rows]),
                        meta=np.array([json.dumps({k: v for k, v in r.items() if not k.startswith("h_")}) for r in rows]))
    print(f"SGD4_VEC_DONE {len(rows)} drops={sum(drop.values())}")

if __name__ == "__main__": main()
