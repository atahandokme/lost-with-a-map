#!/usr/bin/env python
"""E5: counterfactual slot-value substitution.

For a binding (s, v_a) stated at least three turns ago and never restated, build a counterfactual
dialogue identical except that the stated value is v_b, run it, and patch only the hidden states at
that historical value span into the original run. Then ask the model for the value.

Alternative selection is frozen and independent of model outputs: among the slot's values that
tokenize to the same number of tokens as v_a, one is drawn with a seeded generator. If none exists
the instance is skipped, so the eligible set differs slightly across models by tokenization alone.

Conditions
  untouched          no patch
  patch              the v_b representation at the true value span
  patch_random       a norm-matched Gaussian at the true value span
  patch_wrongspan    the v_b representation written at an equal-length neighbouring non-value span
  patch_unrelated    another active slot's mention representation at the true value span

Primary endpoints: change in log p(v_b), in log p(v_a), and in their margin. Discrete adoption and
retention are reported alongside. Selectivity covers domain, slot presence, requests and the values
of every other active slot.
"""
import argparse, json, sys, collections, time
import numpy as np
from pathlib import Path
import importlib.util as iu
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
from latent_geometry import paths as lg  # noqa
DAT = lg.local_data_root() / "bs1_belief_state"; V2 = lg.local_data_root() / "belief_v2"
ART = lg.local_data_root() / "belief"; OUT = R / "results" / "belief_v2"; OUT.mkdir(exist_ok=True)
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
EX = _L("b4x", R / "scripts" / "run_belief_b4_extract.py")
E4 = _L("e4", R / "scripts" / "v2_e4_lookback.py")
MIN_K = 3; SEED = 955200
CONDS = ("untouched", "patch", "patch_random", "patch_wrongspan", "patch_unrelated")
PHRASE = E4.PHRASE; ANCHOR = E4.ANCHOR

def canon(v): return v[0].strip().lower() if isinstance(v, list) else str(v).strip().lower()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--patch-layer", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N instances of the shard (0 = all)"); a = ap.parse_args()
    EX.MODEL = a.model
    import torch
    lab = np.load(ART / "labels.npz", allow_pickle=True); vocab = json.loads(str(lab["vocab"]))
    slots = list(lab["slots"]); nreq = lab["train_req"].shape[1]
    Ks = [len(vocab[s]) + 2 for s in slots]; off = np.cumsum([0] + Ks)
    _, M, _ = EX.setup(); dev = "cuda"; layer = ANCHOR[a.model]
    player = a.patch_layer if a.patch_layer >= 0 else M.layers[1]     # patch early, frozen as the second grid entry
    probes = E4.fit_pre_probes(a.model, layer, vocab, torch, dev)
    dec = E4.load_full_decoder(a.model, layer)
    Wd = torch.tensor(dec["w"], device=dev); bd = torch.tensor(dec["b"], device=dev)
    md = torch.tensor(dec["m"], device=dev); sdd = torch.tensor(dec["sd"], device=dev)
    blocks = M.model.model.layers if hasattr(M.model, "model") else M.model.layers
    def readout(h):
        lo = ((h - md) / sdd) @ Wd + bd
        pres = (torch.stack([lo[off[j]:off[j + 1]].argmax() for j in range(len(slots))]) > 0).float()
        req = (torch.sigmoid(lo[off[-1]:off[-1] + nreq]) > .5).float()
        dom = (torch.sigmoid(lo[off[-1] + nreq:]) > .5).float()
        return pres, req, dom
    def tlen(v): return len(M.tok(" " + v, add_special_tokens=False)["input_ids"])
    by = EX.rows_by_dialogue(); rng = np.random.default_rng(SEED)
    inst = []
    for d, rs in by.items():
        if rs[0]["split"] != "dev": continue
        ul = EX.user_lines(rs[-1]["context_text"])
        sysl = [l[len("System:"):].strip().lower() for l in rs[-1]["context_text"].split("\n") if l.startswith("System:")]
        for r in rs:
            for s, v in r["slot_values"].items():
                cv = canon(v)
                if s not in probes or cv not in vocab.get(s, []) or len(vocab[s]) < 3: continue
                alias = [str(x).strip().lower() for x in (v if isinstance(v, list) else [v])]
                t0 = next((q for q, (_, _, u) in enumerate(ul) if q <= r["k"] and any(al and al in u.lower() for al in alias)), None)
                if t0 is None or r["k"] - t0 < MIN_K: continue
                if any(al and al in " ".join(sysl[:r["k"]]) for al in alias): continue
                inst.append({"dialogue": d, "k": r["k"], "slot": s, "value": cv, "t0": t0, "cls": vocab[s].index(cv)})
    rng.shuffle(inst); inst = inst[:a.n][a.shard::a.nshard]
    if a.limit: inst = inst[:a.limit]
    print(f"  {len(inst)} candidate instances; patch layer {player}, readout layer {layer}", flush=True)
    res = []; t0_ = time.time()
    for n, it in enumerate(inst):
        gen = np.random.default_rng(SEED + n)                 # frozen, independent of model outputs
        alts = [w for w in vocab[it["slot"]] if w != it["value"] and tlen(w) == tlen(it["value"])]
        if not alts: continue
        target = alts[int(gen.integers(0, len(alts)))]
        r = next(x for x in by[it["dialogue"]] if x["k"] == it["k"])
        raw = r["slot_values"][it["slot"]]; alias = [str(x).strip().lower() for x in (raw if isinstance(raw, list) else [raw])]
        ul0 = EX.user_lines(r["context_text"]); a0, b0, utt = ul0[it["t0"]]; lu = utt.lower()
        hit = next((al for al in alias if al and al in lu), None)
        if hit is None: continue
        dom_, sl_ = it["slot"].split("-", 1)
        suffix = f"\nSystem: To confirm, the {dom_} {PHRASE.get(sl_, sl_)} you asked for is"
        cand = {}
        for ci, cv in enumerate(vocab[it["slot"]]):
            t = M.tok(" " + cv, add_special_tokens=False)["input_ids"]
            if t: cand[ci] = t[0]
        tgt = vocab[it["slot"]].index(target)
        if it["cls"] not in cand or tgt not in cand: continue
        lines = r["context_text"].split("\n"); li = [i for i, l in enumerate(lines) if l.startswith("User:")][it["t0"]]
        j = lines[li].lower().index(hit)
        cf_text = "\n".join(lines[:li] + [lines[li][:j] + target + lines[li][j + len(hit):]] + lines[li + 1:])
        encQ, offQ, cQ, LbQ, _ = EX.encode(M, r["context_text"], suffix)
        encP, offP, cP, LbP, _ = EX.encode(M, r["context_text"])
        cfQ, coffQ, ccQ, cLbQ, _ = EX.encode(M, cf_text, suffix)
        cfP, coffP, ccP, cLbP, _ = EX.encode(M, cf_text)
        if None in (offQ, offP, coffQ, coffP): continue
        if encQ["input_ids"].shape[1] != cfQ["input_ids"].shape[1] or encP["input_ids"].shape[1] != cfP["input_ids"].shape[1]: continue
        def spanof(offx, cx):
            st = cx + a0 + 1 + lu.index(hit); return EX.tok_span(offx, st, st + len(hit))
        spQ, spP = spanof(offQ, cQ), spanof(offP, cP)
        cspQ = EX.tok_span(coffQ, ccQ + a0 + 1 + lu.index(hit), ccQ + a0 + 1 + lu.index(hit) + len(target))
        cspP = EX.tok_span(coffP, ccP + a0 + 1 + lu.index(hit), ccP + a0 + 1 + lu.index(hit) + len(target))
        if not spQ or spQ != cspQ or not spP or spP != cspP: continue
        LSP = len(spQ)
        utQ = EX.tok_span(offQ, cQ + a0, cQ + b0); nearQ = [t for t in utQ if t not in spQ][:LSP]
        utP = EX.tok_span(offP, cP + a0, cP + b0); nearP = [t for t in utP if t not in spP][:LSP]
        if len(nearQ) < LSP or len(nearP) < LSP: nearQ = nearP = None
        # another active slot's mention span, for the unrelated-value content control
        unrelQ = unrelP = None
        for s2, v2 in r["slot_values"].items():
            if s2 == it["slot"]: continue
            al2 = [str(x).strip().lower() for x in (v2 if isinstance(v2, list) else [v2])]
            for q, (aq, bq, uq) in enumerate(ul0):
                if q > r["k"]: break
                lq = uq.lower(); h2 = next((x for x in al2 if x and x in lq), None)
                if h2 is None: continue
                tQ = EX.tok_span(offQ, cQ + aq + 1 + lq.index(h2), cQ + aq + 1 + lq.index(h2) + len(h2))
                tP = EX.tok_span(offP, cP + aq + 1 + lq.index(h2), cP + aq + 1 + lq.index(h2) + len(h2))
                if len(tQ) >= LSP and len(tP) >= LSP: unrelQ, unrelP = tQ[:LSP], tP[:LSP]
                break
            if unrelQ: break
        idsQ, idsP = encQ["input_ids"].to(dev), encP["input_ids"].to(dev)
        cidsQ, cidsP = cfQ["input_ids"].to(dev), cfP["input_ids"].to(dev)
        store = {}
        def cap(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out; store["h"] = h.detach().clone()
        hd = blocks[player].register_forward_hook(cap); M.forward(cidsQ); hd.remove(); srcQ = store["h"][0, spQ]
        hd = blocks[player].register_forward_hook(cap); M.forward(cidsP); hd.remove(); srcP = store["h"][0, spP]
        hd = blocks[player].register_forward_hook(cap); M.forward(idsQ); hd.remove(); refQ = store["h"][0, spQ]; unrQ = store["h"][0, unrelQ] if unrelQ else None
        hd = blocks[player].register_forward_hook(cap); M.forward(idsP); hd.remove(); refP = store["h"][0, spP]; unrP = store["h"][0, unrelP] if unrelP else None
        g = torch.Generator(device=dev).manual_seed(SEED + n)
        def norm_match(ref):
            z = torch.randn(ref.shape, generator=g, device=dev, dtype=ref.dtype)
            return z / z.norm(dim=-1, keepdim=True) * ref.norm(dim=-1, keepdim=True)
        rndQ, rndP = norm_match(refQ), norm_match(refP)
        cands = sorted(cand)
        rec = {"dialogue": it["dialogue"], "k": it["k"], "slot": it["slot"], "value": it["value"], "target": target,
               "since": it["k"] - it["t0"], "span_len": LSP, "n_cand": len(cands), "patch_layer": player}
        base_pres = base_req = base_dom = None; base_other = None
        others = [s2 for s2 in r["slot_values"] if s2 != it["slot"] and s2 in probes and canon(r["slot_values"][s2]) in vocab.get(s2, [])]
        specs = {"untouched": (None, None),
                 "patch": ((spQ, srcQ), (spP, srcP)),
                 "patch_random": ((spQ, rndQ), (spP, rndP)),
                 "patch_wrongspan": ((nearQ, srcQ), (nearP, srcP)) if nearQ else None,
                 "patch_unrelated": ((spQ, unrQ), (spP, unrP)) if unrelQ else None}
        for c in CONDS:
            sp = specs.get(c)
            if sp is None and c != "untouched": continue
            def run(ids, spec):
                hd2 = None
                if spec is not None:
                    pos, vals = spec
                    def wr(mod, inp, out):
                        tup = isinstance(out, tuple); h = out[0] if tup else out
                        h = h.clone(); h[0, pos] = vals.to(h.dtype)
                        return (h,) + out[1:] if tup else h
                    hd2 = blocks[player].register_forward_hook(wr)
                o = M.forward(ids)
                if hd2 is not None: hd2.remove()
                return o
            oQ = run(idsQ, None if sp is None else sp[0])
            lp = torch.log_softmax(oQ.logits[0, -1].float(), -1)
            sc = torch.stack([lp[cand[x]] for x in cands]); pick = cands[int(sc.argmax())]
            ent = {"logp_target": float(lp[cand[tgt]]), "logp_orig": float(lp[cand[it["cls"]]]),
                   "margin": float(lp[cand[tgt]] - lp[cand[it["cls"]]]),
                   "says_target": int(pick == tgt), "says_orig": int(pick == it["cls"])}
            oP = run(idsP, None if sp is None else sp[1])
            h = M.hs(oP, layer)[0, LbP - 1].float()
            pres, req, dom = readout(h)
            oth = {}
            for s2 in others:
                P2 = probes[s2]; l2 = ((h - P2["m"]) / P2["sd"]) @ P2["W"] + P2["b"]; oth[s2] = int(l2.argmax())
            if c == "untouched": base_pres, base_req, base_dom, base_other = pres, req, dom, oth
            ent["presence_same"] = float((pres == base_pres).float().mean())
            ent["request_same"] = float((req == base_req).float().mean())
            ent["domain_same"] = float((dom == base_dom).float().mean())
            ent["other_values_same"] = float(np.mean([oth[s2] == base_other[s2] for s2 in others])) if others else float("nan")
            ent["n_other"] = len(others)
            rec[c] = ent
        res.append(rec)
        if (n + 1) % 50 == 0: print(f"  {n+1}/{len(inst)}, {len(res)} usable, {(time.time()-t0_)/60:.1f} min", flush=True)
    tag = f"e5_substitution_{a.model}_L{player}_shard{a.shard}"
    json.dump(res, open(OUT / f"{tag}.json", "w"), indent=1)
    print(f"E5_DONE {len(res)} instances -> {tag}")

if __name__ == "__main__": main()
