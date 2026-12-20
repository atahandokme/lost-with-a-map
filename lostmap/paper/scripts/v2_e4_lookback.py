#!/usr/bin/env python
"""E4: causal lookback necessity.

Universe: non-default value, at least three turns since the user stated it, never restated by the
system. The model is asked a frozen confirmation question and scored over that slot's value set.

Two intervention scopes, run on the same instances so they are paired:
  answer_edge  block attention only from the token that produces the answer to the target span
  broad        block attention to the target span from every position after it

Four span conditions per scope: mention (the value's own span), same_turn, other_turn, random,
all matched to the mention span's token length. Untouched uses the same explicit 4D-mask path.

Primary endpoints: correct-value answer rate, log p(gold value), gold-value rank.
Secondary: pre-response value probe, and preservation of domain, slot presence and requests read
from the frozen E1 full-hidden decoder, plus candidate-set entropy.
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
MIN_K = 3; SEED = 954800
SPANS = ("mention", "same_turn", "other_turn", "random")
SCOPES = ("answer_edge", "broad")
# Analysis layer of each checkpoint (Table 2): the .71 entry of the frozen depth grid. The paper's runs for the
# five checkpoints after the first three supplied the same values through a separate runner.
from lostmap.registry import analysis_layers  # noqa: E402
ANCHOR = analysis_layers()                             # analysis layer of each checkpoint (Table 2, configs/models.yaml)
PHRASE = {"pricerange": "price range", "bookday": "day of the booking", "bookpeople": "number of people",
          "bookstay": "number of nights", "booktime": "time of the booking", "leaveat": "departure time",
          "arriveby": "arrival time", "name": "name", "area": "area", "food": "type of food", "type": "type",
          "stars": "star rating", "internet": "internet requirement", "parking": "parking requirement",
          "day": "day", "departure": "departure", "destination": "destination", "department": "department"}

def canon(v): return v[0].strip().lower() if isinstance(v, list) else str(v).strip().lower()

def load_full_decoder(model, layer):
    z = np.load(V2 / model / "bases" / f"dec_{model}_FULL_r0_L{layer}.npz")
    return {k: z[k] for k in ("w", "b", "m", "sd")}

def fit_pre_probes(model, layer, vocab, torch, dev):
    """Per-slot value probes on unablated train pre-response vectors, k >= MIN_K instances only."""
    D = V2 / model
    meta_m, meta_p, PV = [], [], []
    for p in sorted(D.glob("mentions_shard*.npz")):
        z = np.load(p, allow_pickle=True); meta_m += [json.loads(x) for x in z["meta"]]
    for p in sorted(D.glob("pre_shard*.npz")):
        z = np.load(p, allow_pickle=True); meta_p += [json.loads(x) for x in z["meta"]]; PV.append(z[f"PRE_L{layer}"])
    PV = np.concatenate(PV).astype(np.float32)
    mt = {(m["dialogue"], m["slot"], m["value"]): m["mention_turn"] for m in meta_m}
    pre_idx = {(m["dialogue"], m["k"]): i for i, m in enumerate(meta_p)}
    split = {m["dialogue"]: m["split"] for m in meta_p}
    tr = collections.defaultdict(list)
    for r in (json.loads(l) for l in open(DAT / "steps.jsonl")):
        d, k = r["dialogue"], r["k"]
        if split.get(d) != "train" or (d, k) not in pre_idx: continue
        for s, v in r["slot_values"].items():
            cv = canon(v)
            if cv not in vocab.get(s, []): continue
            t0 = mt.get((d, s, cv))
            if t0 is None or k - t0 < MIN_K: continue
            tr[s].append((pre_idx[(d, k)], vocab[s].index(cv)))
    probes = {}
    for s, items in tr.items():
        if len(items) < 150 or len(vocab[s]) < 2: continue
        X = torch.tensor(PV[[i for i, _ in items]], device=dev); y = torch.tensor([c for _, c in items], device=dev)
        m_, sd_ = X.mean(0), X.std(0) + 1e-6; X = (X - m_) / sd_
        torch.manual_seed(0)
        W = torch.zeros(X.shape[1], len(vocab[s]), device=dev, requires_grad=True); b = torch.zeros(len(vocab[s]), device=dev, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=5e-3, weight_decay=1e-4)
        for _ in range(60):
            loss = torch.nn.functional.cross_entropy(X @ W + b, y); opt.zero_grad(); loss.backward(); opt.step()
        probes[s] = {"W": W.detach(), "b": b.detach(), "m": m_, "sd": sd_,
                     "maj": int(np.bincount([c for _, c in items], minlength=len(vocab[s])).argmax())}
    print(f"  pre-response value probes at L{layer}: {len(probes)} slots", flush=True)
    return probes

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N instances of the shard (0 = all)"); a = ap.parse_args()
    EX.MODEL = a.model
    import torch
    lab = np.load(ART / "labels.npz", allow_pickle=True); vocab = json.loads(str(lab["vocab"]))
    slots = list(lab["slots"]); ndom = lab["train_dom"].shape[1]; nreq = lab["train_req"].shape[1]
    Ks = [len(vocab[s]) + 2 for s in slots]; off = np.cumsum([0] + Ks)
    _, M, _ = EX.setup(); dev = "cuda"; layer = ANCHOR[a.model]
    probes = fit_pre_probes(a.model, layer, vocab, torch, dev)
    dec = load_full_decoder(a.model, layer)
    Wd = torch.tensor(dec["w"], device=dev); bd = torch.tensor(dec["b"], device=dev)
    md = torch.tensor(dec["m"], device=dev); sdd = torch.tensor(dec["sd"], device=dev)
    def belief_readout(h):
        lo = ((h - md) / sdd) @ Wd + bd
        pres = (torch.stack([lo[off[j]:off[j + 1]].argmax() for j in range(len(slots))]) > 0).float()
        req = (torch.sigmoid(lo[off[-1]:off[-1] + nreq]) > .5).float()
        dom = (torch.sigmoid(lo[off[-1] + nreq:]) > .5).float()
        return pres, req, dom
    by = EX.rows_by_dialogue(); rng = np.random.default_rng(SEED)
    inst = []
    for d, rs in by.items():
        if rs[0]["split"] != "dev": continue
        ul = EX.user_lines(rs[-1]["context_text"])
        sysl = [l[len("System:"):].strip().lower() for l in rs[-1]["context_text"].split("\n") if l.startswith("System:")]
        for r in rs:
            for s, v in r["slot_values"].items():
                cv = canon(v)
                if s not in probes or cv not in vocab.get(s, []) or vocab[s].index(cv) == probes[s]["maj"]: continue
                alias = [str(x).strip().lower() for x in (v if isinstance(v, list) else [v])]
                t0 = next((q for q, (_, _, u) in enumerate(ul) if q <= r["k"] and any(al and al in u.lower() for al in alias)), None)
                if t0 is None or r["k"] - t0 < MIN_K: continue
                if any(al and al in " ".join(sysl[:r["k"]]) for al in alias): continue
                inst.append({"dialogue": d, "k": r["k"], "slot": s, "value": cv, "t0": t0, "cls": vocab[s].index(cv)})
    rng.shuffle(inst); inst = inst[:a.n][a.shard::a.nshard]
    if a.limit: inst = inst[:a.limit]
    print(f"  {len(inst)} instances (dev, non-default, k>={MIN_K}, system never restated)", flush=True)
    _attempted, _skipped_q, _skipped_p_only = {}, {}, {}   # COMPAT coverage
    res = []; t0_ = time.time()
    for n, it in enumerate(inst):
        r = next(x for x in by[it["dialogue"]] if x["k"] == it["k"])
        raw = r["slot_values"][it["slot"]]; alias = [str(x).strip().lower() for x in (raw if isinstance(raw, list) else [raw])]
        dom_, sl_ = it["slot"].split("-", 1)
        suffix = f"\nSystem: To confirm, the {dom_} {PHRASE.get(sl_, sl_)} you asked for is"
        cand = {}
        for ci, cv in enumerate(vocab[it["slot"]]):
            t = M.tok(" " + cv, add_special_tokens=False)["input_ids"]
            if t: cand[ci] = t[0]
        if it["cls"] not in cand: continue
        encQ, offQ, cQ, LbQ, _ = EX.encode(M, r["context_text"], suffix)
        encP, offP, cP, LbP, _ = EX.encode(M, r["context_text"])
        if offQ is None or offP is None: continue
        ul0 = EX.user_lines(r["context_text"]); a0, b0, utt = ul0[it["t0"]]; lu = utt.lower()
        hit = next((al for al in alias if al and al in lu), None)
        if hit is None: continue
        cs = cQ + a0 + 1 + lu.index(hit)
        span = EX.tok_span(offQ, cs, cs + len(hit))
        spanP = EX.tok_span(offP, cP + a0 + 1 + lu.index(hit), cP + a0 + 1 + lu.index(hit) + len(hit))
        if not span or not spanP: continue
        LSP = len(span)
        def spanset(offx, cx, Lb):
            ut = EX.tok_span(offx, cx + a0, cx + b0)
            base = EX.tok_span(offx, cx + a0 + 1 + lu.index(hit), cx + a0 + 1 + lu.index(hit) + len(hit))
            same = [t for t in ut if t not in base]
            out = {"mention": base, "same_turn": same[:LSP] if len(same) >= LSP else None, "other_turn": None, "random": None}
            others = [q for q in range(len(ul0)) if q != it["t0"] and q <= it["k"]]
            if others:
                q = others[rng.integers(0, len(others))]; aq, bq, _ = ul0[q]; tq = EX.tok_span(offx, cx + aq, cx + bq)
                if len(tq) >= LSP: out["other_turn"] = tq[:LSP]
            if Lb > LSP + 4:
                st = int(rng.integers(1, Lb - LSP - 2)); out["random"] = list(range(st, st + LSP))
            return out
        spQ = spanset(offQ, cQ, LbQ); spP = spanset(offP, cP, LbP)
        idsQ = encQ["input_ids"].to(dev); idsP = encP["input_ids"].to(dev)
        cmQ, mn = M.causal_mask(idsQ.shape[1], dev); cmP, _ = M.causal_mask(idsP.shape[1], dev)
        rec = {"dialogue": it["dialogue"], "k": it["k"], "slot": it["slot"], "value": it["value"],
               "since": it["k"] - it["t0"], "span_len": LSP, "n_cand": len(cand)}
        cands = sorted(cand)
        def answer(o):
            lp = torch.log_softmax(o.logits[0, -1].float(), -1)
            sc = torch.stack([lp[cand[x]] for x in cands])
            p = torch.softmax(sc, -1)
            return {"correct": int(cands[int(sc.argmax())] == it["cls"]), "logp_gold": float(lp[cand[it["cls"]]]),
                    "rank_gold": int((sc > lp[cand[it["cls"]]]).sum().item()),
                    "entropy": float(-(p * torch.log(p + 1e-12)).sum() / np.log(len(cands)))}
        base_pres = base_req = base_dom = None
        for scope in (None,) + SCOPES:
            for sp in ([None] if scope is None else SPANS):
                key = "untouched" if scope is None else f"{scope}|{sp}"
                # COMPAT 2026-09-12: the paired intervention needs the span on BOTH renderings. The
                # original guard tested spQ only, then dereferenced spQ[sp] AND spP[sp], so a span
                # present in the query prompt but absent from the pre-response prompt crashed the run.
                # spanset() returns None when a span is shorter than LSP or the prompt shorter than
                # LSP+4, and the two prompts differ in length and tokenization, so the None-patterns
                # can differ. Skipping matches the existing semantics for an uncomputable cell.
                # Nothing else is changed: no synthesized
                # span, no shortening, no scope remap, no LSP change, no seed change, no scoring change.
                if scope is not None and (spQ.get(sp) is None or spP.get(sp) is None):
                    # separate the PRE-EXISTING skip (spQ missing, which the original guard already
                    # skipped) from the NEW one (spQ present but spP missing, which the original code
                    # crashed on). Only the second is a behaviour change, so only the second may be
                    # non-zero on canonical models.
                    _k = f"{scope}|{sp}"
                    if spQ.get(sp) is None:
                        _skipped_q[_k] = _skipped_q.get(_k, 0) + 1
                    else:
                        _skipped_p_only[_k] = _skipped_p_only.get(_k, 0) + 1
                    continue
                _attempted[f"{scope}|{sp}"] = _attempted.get(f"{scope}|{sp}", 0) + 1
                mQ = cmQ.clone(); mP = cmP.clone()
                if scope is not None:
                    iq = torch.tensor(spQ[sp], device=dev); ip = torch.tensor(spP[sp], device=dev)
                    if scope == "answer_edge": mQ[0, 0, -1, iq] = mn; mP[0, 0, -1, ip] = mn
                    else:
                        mQ[0, 0, int(iq.max().item()) + 1:, iq] = mn
                        mP[0, 0, int(ip.max().item()) + 1:, ip] = mn
                oQ = M.forward(idsQ, mQ, dev); ent = answer(oQ)
                oP = M.forward(idsP, mP, dev); h = M.hs(oP, layer)[0, LbP - 1].float()
                P = probes[it["slot"]]; lo = ((h - P["m"]) / P["sd"]) @ P["W"] + P["b"]
                ent["pre_probe_correct"] = int(int(lo.argmax()) == it["cls"])
                pres, req, dom = belief_readout(h)
                if key == "untouched": base_pres, base_req, base_dom = pres, req, dom
                ent["presence_same"] = float((pres == base_pres).float().mean())
                ent["request_same"] = float((req == base_req).float().mean())
                ent["domain_same"] = float((dom == base_dom).float().mean())
                rec[key] = ent
        res.append(rec)
        if (n + 1) % 50 == 0: print(f"  {n+1}/{len(inst)}, {(time.time()-t0_)/60:.1f} min", flush=True)
    tag = f"e4_lookback_{a.model}_L{layer}_shard{a.shard}"
    json.dump(res, open(OUT / f"{tag}.json", "w"), indent=1)
    _tot = lambda k: _skipped_q.get(k, 0) + _skipped_p_only.get(k, 0) + _attempted.get(k, 0)
    _keys = set(_attempted) | set(_skipped_q) | set(_skipped_p_only)
    cov = {"attempted": _attempted, "skipped_q_none_preexisting": _skipped_q,
           "skipped_p_only_new_behaviour": _skipped_p_only,
           "skipped_total": {k: _skipped_q.get(k, 0) + _skipped_p_only.get(k, 0) for k in _keys},
           "skip_fraction": {k: (_skipped_q.get(k, 0) + _skipped_p_only.get(k, 0)) / _tot(k)
                             for k in _keys if _tot(k)},
           "new_behaviour_fraction": {k: _skipped_p_only.get(k, 0) / _tot(k) for k in _keys if _tot(k)}}
    json.dump(cov, open(OUT / f"{tag}_coverage.json", "w"), indent=1)
    print(f"E4_COVERAGE {json.dumps(cov)}")
    print(f"E4_DONE {len(res)} instances -> {tag}")

if __name__ == "__main__": main()
