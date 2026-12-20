#!/usr/bin/env python
"""Natural MultiWOZ failure anatomy, phase 1 and 2, toy run.

Natural interaction under the frozen E7-v3 closed-loop harness with no intervention and no schedule
manipulation. Every turn is recorded: the gold belief state from the simulator's own acts, which the
model never sees, against the state the model actually uses, which is its own database query.

Two readouts of every active value, both using the frozen confirmation cloze of E4 and E5:
  V_PRE   at the current decision point, with the whole dialogue in context
  V_hist  with the context truncated immediately after the turn that introduced the value
Because of the causal prefix property the hidden states of that turn are the same tensors in both
cases, so the pair separates "the value was encoded when said" from "the value is recruited now".
Structure is read from the model's hidden state with the frozen E1 full decoder.
"""
import argparse, json, sys, random, collections, time
import numpy as np
from pathlib import Path
import importlib.util as iu
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
E7 = _L("e7c", R / "scripts" / "v2_e7c_closedloop.py")
PF, EX, PP = E7.PF, E7.EX, E7.PP
from latent_geometry import paths as lg
V2 = lg.local_data_root() / "belief_v2"; ART = lg.local_data_root() / "belief"; OUT = R / "results" / "belief_v2"
from lostmap.registry import analysis_layers  # noqa: E402
ANCHOR = analysis_layers()                             # analysis layer of each checkpoint (Table 2, configs/models.yaml)
PHRASE = {"pricerange": "price range", "area": "area", "food": "type of food", "type": "type",
          "stars": "star rating", "internet": "internet requirement", "parking": "parking requirement",
          "name": "name", "day": "day", "departure": "departure", "destination": "destination"}
MAX_TURNS, SEED_BASE = 30, 991000

def canon(v): return v[0].strip().lower() if isinstance(v, list) else str(v).strip().lower()

VALMATCH = {"yes": ("yes", "free", "available", "included"), "no": ("no", "none", "without"),
            "centre": ("centre", "center", "central"), "guesthouse": ("guesthouse", "guest house"),
            "moderate": ("moderate", "moderately"), "cheap": ("cheap", "budget", "inexpensive"),
            "expensive": ("expensive", "upscale", "pricey")}

def says(text, v):
    """Frozen wording variants, matched on word boundaries, as in E8A."""
    import re
    t = str(text).lower()
    return any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in VALMATCH.get(str(v).lower(), (str(v).lower(),)))

def load_decoder(model, layer):
    z = np.load(V2 / model / "bases" / f"dec_{model}_FULL_r0_L{layer}.npz")
    return {k: z[k] for k in ("w", "b", "m", "sd")}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b"); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--budget", type=int, default=224); ap.add_argument("--tag", default="toy")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); a = ap.parse_args()
    EX.MODEL = a.model
    import torch
    from convlab.policy.rule.multiwoz.policy_agenda_multiwoz import UserPolicyAgendaMultiWoz
    from convlab.nlg.template.multiwoz import TemplateNLG
    from convlab.evaluator.multiwoz_eval import MultiWozEvaluator
    from convlab.dst.rule.multiwoz import RuleDST
    PF.install_nlu_shim()
    from convlab.nlu.jointBERT.unified_datasets import BERTNLU
    db = PP.load_db()
    nlu = BERTNLU(mode="sys", config_file="multiwoz21_sys_context3.json", model_file=PF.NLU_URL)
    usr = UserPolicyAgendaMultiWoz(); nlg = TemplateNLG(is_user=True)
    lab = np.load(ART / "labels.npz", allow_pickle=True); vocab = json.loads(str(lab["vocab"]))
    slots = list(lab["slots"]); nreq = lab["train_req"].shape[1]; ndom = lab["train_dom"].shape[1]
    Ks = [len(vocab[s]) + 2 for s in slots]; off = np.cumsum([0] + Ks)
    reqnames = [str(x) for x in lab["reqs"]]; domnames = [str(x) for x in lab["doms"]]
    slot_ix = {s: i for i, s in enumerate(slots)}
    req_ix = {s: i for i, s in enumerate(reqnames)}; dom_ix = {s: i for i, s in enumerate(domnames)}
    _, M, _ = EX.setup(); dev = "cuda"
    M.sys_prompt = M.sys_prompt + E7.FORMAT + E7.ANSWER
    layer = ANCHOR[a.model]
    blocks_ = M.model.model.layers if hasattr(M.model, "model") else M.model.layers
    layer_p = M.layers[1]                      # unused with C0_base, kept for signature parity
    dec = load_decoder(a.model, layer)
    Wd = torch.tensor(dec["w"], device=dev); bd = torch.tensor(dec["b"], device=dev)
    md = torch.tensor(dec["m"], device=dev); sdd = torch.tensor(dec["sd"], device=dev)

    def structure_readout(context_text):
        """D, S and R as the model's own hidden state carries them at the pre-response position."""
        enc, _, _, _, _ = EX.encode(M, context_text)
        out = M.forward(enc["input_ids"].to(dev))
        h = M.hs(out, layer)[0, -1].float()
        _hd = h.device                 # decoder tensors follow h when the model is sharded
        lo = ((h - md.to(_hd)) / sdd.to(_hd)) @ Wd.to(_hd) + bd.to(_hd)
        pres = (torch.stack([lo[off[j]:off[j + 1]].argmax() for j in range(len(slots))]) > 0).float().cpu().numpy()
        req = (torch.sigmoid(lo[off[-1]:off[-1] + nreq]) > .5).float().cpu().numpy()
        dom = (torch.sigmoid(lo[off[-1] + nreq:]) > .5).float().cpu().numpy()
        return pres, req, dom, lo

    def cloze(context_text, slot, gold):
        """Frozen confirmation readout over the slot's value set. Returns the argmax and gold rank."""
        dom_, sl_ = slot.split("-", 1)
        if slot not in vocab or gold not in vocab[slot]: return None
        suffix = f"\nSystem: To confirm, the {dom_} {PHRASE.get(sl_, sl_)} you asked for is"
        cand = {}
        for ci, cv in enumerate(vocab[slot]):
            t = M.tok(" " + cv, add_special_tokens=False)["input_ids"]
            if t: cand[ci] = t[0]
        if not cand: return None
        enc, _, _, _, _ = EX.encode(M, context_text, suffix=suffix)
        out = M.forward(enc["input_ids"].to(dev))
        lg_ = out.logits[0, -1].float().log_softmax(-1)
        sc = {ci: float(lg_[t]) for ci, t in cand.items()}
        gi = vocab[slot].index(gold)
        if gi not in sc: return None
        order = sorted(sc, key=lambda c: -sc[c])
        return {"top": vocab[slot][order[0]], "correct": int(order[0] == gi),
                "rank": int(order.index(gi)), "n_cand": len(sc),
                "margin": float(sc[gi] - max(v for c, v in sc.items() if c != gi)) if len(sc) > 1 else 0.0}

    # Name readout: the gold name against seven matched alternatives from the same domain's
    # database, chosen with a frozen seed, scored by mean token log-probability of the full name.
    dbnames = {d: sorted({(h.get("name") or "").strip().lower() for h in db[d] if (h.get("name") or "").strip()})
               for d in E7.DOMAINS if d in db}
    def name_readout(context_text, dom_, gold_name, seed):
        pool = [x for x in dbnames.get(dom_, []) if x != gold_name]
        if len(pool) < 7 or gold_name not in dbnames.get(dom_, []): return None
        alts = np.random.default_rng(seed).choice(len(pool), 7, replace=False)
        cl = [gold_name] + [pool[int(i)] for i in alts]
        suffix = f"\nSystem: To confirm, the {dom_} name you asked for is"
        sc = []
        for cv in cl:
            enc, _, _, _, _ = EX.encode(M, context_text, suffix=suffix + " " + cv)
            ids = enc["input_ids"].to(dev)
            ntok = max(1, len(M.tok(" " + cv, add_special_tokens=False)["input_ids"]))
            out = M.forward(ids)
            lp = out.logits[0, :-1].float().log_softmax(-1); tgt = ids[0, 1:]
            sc.append(float(lp[-ntok:].gather(-1, tgt[-ntok:].to(lp.device).unsqueeze(-1)).mean()))
        best = int(np.argmax(sc))
        return {"top": cl[best], "correct": int(best == 0), "rank": int(np.argsort(-np.array(sc)).tolist().index(0)),
                "n_cand": len(cl), "margin": float(sc[0] - max(sc[1:]))}

    cands = []
    for sd in range(SEED_BASE, SEED_BASE + 4000):
        random.seed(sd); np.random.seed(sd); usr.init_session(); goal = usr.get_goal()
        if any((goal.get(d) or {}).get("book") for d in goal if isinstance(goal.get(d), dict)): continue
        act = [d for d in goal if isinstance(goal.get(d), dict) and ((goal[d].get("info") or {}) or (goal[d].get("reqt") or []))]
        if len(act) != 1 or act[0] not in E7.DOMAINS: continue
        dom = act[0]
        info = {k.replace(" ", ""): canon(v) for k, v in ((goal[dom].get("info") or {}).items())}
        info = {k: v for k, v in info.items() if k in PP.CONSTRAIN[dom]}
        if not info or not (goal[dom].get("reqt") or []): continue
        cands.append({"seed": sd, "domain": dom, "info": info, "reqt": sorted(goal[dom]["reqt"])})
        if len(cands) >= a.n * 3: break
    np.random.default_rng(955400).shuffle(cands); cands = cands[:a.n][a.shard::a.nshard]
    print(f"  {len(cands)} natural goals, model {a.model}, decoder layer {layer}", flush=True)
    res = []; t0 = time.time()
    for n, c in enumerate(cands):
        random.seed(c["seed"]); np.random.seed(c["seed"])
        usr.init_session(); goal = usr.get_goal(); ev = MultiWozEvaluator(); ev.add_goal(goal)
        dst = RuleDST(); dst.init_session()
        dom, info, reqt = c["domain"], c["info"], c["reqt"]
        gold_names = {(h.get("name") or "").lower() for h in
                      PP.query(db, dom, {k: v for k, v in info.items() if k in PP.CONSTRAIN[dom]})}
        ctx, sys_act, turns = [], [], []
        mention_ctx = {}                     # slot -> context truncated just after the value was said
        said = {}                            # slot -> turn index of first mention
        for t in range(MAX_TURNS):
            ua = usr.predict(sys_act); utext = nlg.generate(ua) if ua else ""
            ev.add_usr_da(ua); dst.update(ua); ctx.append(f"User: {utext}")
            gold = dst.state["belief_state"]
            gold_v = {}
            for gd, sv in gold.items():
                for gs, gv in (sv or {}).items():
                    if gv not in ("", "not mentioned", None): gold_v[f"{gd}-{gs}"] = canon(gv)
            base_ctx = "\n".join(ctx[-E7.CTX:])
            for s, v in info.items():
                key = f"{dom}-{s}"
                if key not in mention_ctx and any(str(v).lower() in l.lower() for l in ctx if l.startswith("User:")):
                    mention_ctx[key] = base_ctx; said[key] = t
            qprompt = "[DIALOGUE]\n" + base_ctx + E7.QUERY_STEP
            qtxt, _, _ = E7.run_step(M, torch, blocks_, layer_p, qprompt, "C0_base", "", "", dev, E7.QUERY_TOKENS)
            qdom, cons = E7.parse_query(qtxt)
            dbtxt, names, used = E7.db_block(db, qdom, cons)
            rprompt = "[DIALOGUE]\n" + base_ctx + E7.RESP_STEP.format(db=dbtxt)
            stext, _, _ = E7.run_step(M, torch, blocks_, layer_p, rprompt, "C0_base", "", "", dev, a.budget)
            try: parsed = nlu.predict(stext, context=[x.split(": ", 1)[-1] for x in ctx[-3:]])
            except Exception: parsed = []
            pres, req, dm, _lo = structure_readout(base_ctx)
            hs_pres = {f"{dom}-{s}": int(pres[slot_ix[f"{dom}-{s}"]]) for s in info if f"{dom}-{s}" in slot_ix}
            hs_req = {rq: int(req[req_ix[f"{dom}-{rq}"]]) for rq in reqt if f"{dom}-{rq}" in req_ix}
            hs_dom = int(dm[dom_ix[dom]]) if dom in dom_ix else None
            vals = {}
            for s, v in info.items():
                key = f"{dom}-{s}"
                if key not in mention_ctx: continue
                if s == "name":
                    pre_r = name_readout(base_ctx, dom, v, c["seed"])
                    hist_r = name_readout(mention_ctx[key], dom, v, c["seed"])
                else:
                    pre_r = cloze(base_ctx, key, v); hist_r = cloze(mention_ctx[key], key, v)
                vals[key] = {"gold": v, "in_query": int(bool(cons.get(s)) and says(cons.get(s), v)),
                             "query_value": cons.get(s, ""), "mention_turn": said[key],
                             "is_name": int(s == "name"), "pre": pre_r, "hist": hist_r}
            got = set(names); low = stext.lower()
            turns.append({"t": t, "user": utext[:160], "query": qtxt[:240], "sys": stext[:200],
                          "gold_domain": dom, "model_domain": qdom,
                          "gold_slots": sorted(info.keys()), "model_slots": sorted(cons.keys()),
                          "gold_values": info, "model_values": cons, "gold_dst": gold_v,
                          "requests": reqt, "n_acts": len(parsed), "db_set": sorted(got),
                          "db_gold": sorted(gold_names), "db_equiv": int(bool(gold_names) and got == gold_names),
                          "db_overlap": (len(got & gold_names) / len(got | gold_names)) if (got | gold_names) else None,
                          "entity": int(any(g in low for g in gold_names if g)),
                          "hidden_pres_n": int(pres.sum()), "hidden_req_n": int(req.sum()), "hidden_dom_n": int(dm.sum()),
                          "hs_pres": hs_pres, "hs_req": hs_req, "hs_dom": hs_dom,
                          "ctx_tokens": len(M.tok(base_ctx)["input_ids"]), "values": vals})
            ev.add_sys_da(parsed); ctx.append(f"System: {stext}"); sys_act = parsed
            if usr.is_terminated(): break
        try: succ = int(ev.task_success(ref2goal=True))
        except Exception: succ = 0
        try: inf = ev.inform_F1(ref2goal=True, aggregate=True)
        except Exception: inf = (None, None, None)
        try: comp = int(bool(ev.complete))
        except Exception: comp = 0
        res.append({"seed": c["seed"], "domain": dom, "info": info, "reqt": reqt, "success": succ,
                    "inform_p": inf[0], "inform_r": inf[1], "inform_f1": inf[2], "complete": comp,
                    "n_turns": len(turns), "turns": turns})
        if (n + 1) % 5 == 0: print(f"  {n+1}/{len(cands)} goals, {(time.time()-t0)/60:.1f} min", flush=True)
    tag = f"nat_{a.tag}_{a.model}_shard{a.shard}"
    json.dump(res, open(OUT / f"{tag}.json", "w"), indent=1)
    print(f"NAT_DONE {len(res)} goals -> {tag}")

if __name__ == "__main__":
    import torch as _t
    main()
