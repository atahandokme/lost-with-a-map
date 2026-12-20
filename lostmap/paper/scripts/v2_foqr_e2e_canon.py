#!/usr/bin/env python
"""FOQR reference recomputation under the v2 canonicalizer. Identical to v2_foqr_e2e except the parse call.

The BASE model generates its own query at every search turn. The parsed constraint map is repaired
set-theoretically against the gold searchable state, then executed against the normal database and
the dialogue continues normally. Visible history before SEARCH is identical across arms.
"""
import argparse, json, sys, random, time, collections
import numpy as np, torch
from pathlib import Path
import importlib.util as iu
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
E7 = _L("e7c", R / "scripts" / "v2_e7c_closedloop.py"); NT = _L("nt", R / "scripts" / "v2_nat_toy.py")
OR = _L("orc", R / "scripts" / "v2_oracle.py"); FQ = _L("foqr", R / "scripts" / "v2_foqr_module.py")
CN = _L("canon", R / "scripts" / "v2_canon.py")
PF, EX, PP = E7.PF, E7.EX, E7.PP
OUT = R / "results" / "belief_v2"; PRE = "[DIALOGUE]\n"
CONDS = tuple(FQ.ARMS) + ("GOLD_QUERY",)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b"); ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--budget", type=int, default=224); ap.add_argument("--tag", default="gate")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    EX.MODEL = a.model
    from convlab.policy.rule.multiwoz.policy_agenda_multiwoz import UserPolicyAgendaMultiWoz
    from convlab.nlg.template.multiwoz import TemplateNLG
    from convlab.evaluator.multiwoz_eval import MultiWozEvaluator
    from convlab.dst.rule.multiwoz import RuleDST
    PF.install_nlu_shim()
    from convlab.nlu.jointBERT.unified_datasets import BERTNLU
    db = PP.load_db()
    nlu = BERTNLU(mode="sys", config_file="multiwoz21_sys_context3.json", model_file=PF.NLU_URL)
    usr = UserPolicyAgendaMultiWoz(); nlg = TemplateNLG(is_user=True)
    _, M, _ = EX.setup(); dev = "cuda"
    M.sys_prompt = M.sys_prompt + E7.FORMAT + E7.ANSWER
    lm = M.model; lm.eval()
    for p in lm.parameters(): p.requires_grad_(False)
    blocks = lm.model.layers if hasattr(lm, "model") else lm.layers
    layer = M.layers[1]

    # identical goal universe to the OLBR evaluation
    cands = []
    for sd in range(NT.SEED_BASE, NT.SEED_BASE + 12000):
        random.seed(sd); np.random.seed(sd); usr.init_session(); goal = usr.get_goal()
        if any((goal.get(d) or {}).get("book") for d in goal if isinstance(goal.get(d), dict)): continue
        act = [d for d in goal if isinstance(goal.get(d), dict) and ((goal[d].get("info") or {}) or (goal[d].get("reqt") or []))]
        if len(act) != 1 or act[0] not in E7.DOMAINS: continue
        dom = act[0]
        info = {k.replace(" ", ""): NT.canon(v) for k, v in ((goal[dom].get("info") or {}).items())}
        info = {k: v for k, v in info.items() if k in PP.CONSTRAIN[dom]}
        if not info or not (goal[dom].get("reqt") or []): continue
        cands.append({"seed": sd, "domain": dom, "info": info, "reqt": sorted(goal[dom]["reqt"])})
        if len(cands) >= a.n: break
    np.random.default_rng(955400).shuffle(cands); cands = cands[a.shard::a.nshard]
    conds = a.conds.split(",")
    print(f"  {len(cands)} paired goals, {len(conds)} arms", flush=True)

    def rollout(c, cond):
        random.seed(c["seed"]); np.random.seed(c["seed"])
        usr.init_session(); goal = usr.get_goal(); ev = MultiWozEvaluator(); ev.add_goal(goal)
        dst = RuleDST(); dst.init_session()
        dom = c["domain"]
        gold_full = {(h.get("name") or "").lower() for h in PP.query(db, dom, c["info"])}
        ctx, sys_act, tr = [], [], []
        for t in range(NT.MAX_TURNS):
            ua = usr.predict(sys_act); utext = nlg.generate(ua) if ua else ""
            ev.add_usr_da(ua); dst.update(ua); ctx.append(f"User: {utext}")
            base_ctx = "\n".join(ctx[-E7.CTX:])
            G = {}
            for gd, sv in (dst.state["belief_state"] or {}).items():
                if gd != dom: continue
                for gs, gv in (sv or {}).items():
                    if gv not in ("", "not mentioned", None) and gs in PP.CONSTRAIN.get(dom, ()): G[gs] = NT.canon(gv)
            greq = sorted({s for d2, ss in (dst.state.get("request_state") or {}).items() if d2 == dom for s in ss})
            block = OR.serialize(dom, G, greq) if cond == "GOLD_QUERY" else ""
            qtxt, _, _ = E7.run_step(M, torch, blocks, layer, PRE + base_ctx + block + E7.QUERY_STEP,
                                     "C0_base", "", "", dev, E7.QUERY_TOKENS)
            qdom, qraw = CN.parse_query_v2(qtxt)   # v2 canonicalizer, the only change
            opp = FQ.opportunities(qraw, G)
            cons = qraw if cond == "GOLD_QUERY" else FQ.arm(qraw, G, cond)
            dbtxt, names, _ = E7.db_block(db, qdom, cons)
            stext, trunc, _ = E7.run_step(M, torch, blocks, layer,
                                          PRE + base_ctx + E7.RESP_STEP.format(db=dbtxt),
                                          "C0_base", "", "", dev, a.budget)
            try: parsed = nlu.predict(stext, context=[x.split(": ", 1)[-1] for x in ctx[-3:]])
            except Exception: parsed = []
            got = set(names); low = stext.lower()
            gs_set = {(h.get("name") or "").lower() for h in PP.query(db, dom, G)} if G else set()
            rec_ = np.mean([1.0 if (cons.get(k) and NT.says(cons[k], v)) else 0.0 for k, v in G.items()]) if G else np.nan
            extra = [k for k in cons if k in PP.CONSTRAIN.get(dom, ()) and k not in G]
            prec = (len([k for k in cons if k in G]) / len(cons)) if cons else np.nan
            tr.append({"t": t, "binding_recall": (float(rec_) if rec_ == rec_ else None),
                       "unsupported": len(extra), "query_precision": (float(prec) if prec == prec else None),
                       "db_equiv": int(bool(gs_set) and got == gs_set),
                       "exact_full": int(bool(gold_full) and got == gold_full),
                       "empty": int(not got), "unparsable": int(not qraw),
                       "contains_gold": int(bool(got & gold_full)),
                       "iou": (len(got & gold_full) / len(got | gold_full)) if (got | gold_full) else 0.0,
                       "entity": int(any(g in low for g in gold_full if g)), "trunc": int(trunc),
                       "opp_V": int(opp["V"]), "opp_A": int(opp["A"]), "opp_D": int(opp["D"]),
                       "domain_ok": int(qdom == dom), "n_gold": len(G), "n_qraw": len(qraw)})
            ev.add_sys_da(parsed); ctx.append(f"System: {stext}"); sys_act = parsed
            if usr.is_terminated(): break
        try: succ = int(ev.task_success(ref2goal=True))
        except Exception: succ = 0
        try: inf = ev.inform_F1(ref2goal=True, aggregate=True)
        except Exception: inf = (None, None, None)
        try: comp = int(bool(ev.complete))
        except Exception: comp = 0
        f = lambda k: float(np.nanmean([x[k] for x in tr if x[k] is not None])) if tr else float("nan")
        return {"success": succ, "inform_f1": inf[2], "complete": comp, "turns": len(tr),
                "db_equiv": f("db_equiv"), "exact_full": f("exact_full"), "empty": f("empty"),
                "unparsable": f("unparsable"), "contains_gold": f("contains_gold"), "iou": f("iou"),
                "entity": f("entity"), "binding_recall": f("binding_recall"),
                "unsupported": f("unsupported"), "query_precision": f("query_precision"),
                "opp_V": f("opp_V"), "opp_A": f("opp_A"), "opp_D": f("opp_D"), "domain_ok": f("domain_ok"),
                "any_opp_V": int(any(x["opp_V"] for x in tr)), "any_opp_A": int(any(x["opp_A"] for x in tr)),
                "any_opp_D": int(any(x["opp_D"] for x in tr)),
                "any_domain_err": int(any(not x["domain_ok"] for x in tr))}

    res = []; t0 = time.time()
    for n, c in enumerate(cands):
        row = dict(c)
        for cond in conds: row[cond] = rollout(c, cond)
        res.append(row)
        if (n + 1) % 5 == 0: print(f"  {n+1}/{len(cands)} goals, {(time.time()-t0)/60:.1f} min", flush=True)
    # I/O ONLY. The condition is part of the artifact name, so separate condition jobs
    # sharing a tag can no longer overwrite one another. Nothing about inference, goals,
    # condition semantics, canonicalizer, simulator, scoring, seed, prompt or the repair
    # operator is touched here.
    import hashlib, subprocess, datetime, os
    cond_tag = "-".join(conds)
    stem = f"foqr_{a.tag}_{a.model}_{cond_tag}_shard{a.shard}"
    out_f = OUT / f"{stem}.json"
    if out_f.exists() and not a.overwrite:
        raise SystemExit(f"REFUSING_OVERWRITE {out_f} exists; pass --overwrite to replace")
    def _h(p):
        try: return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]
        except Exception: return None
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(R), capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        head = None
    man = {"model": a.model, "conditions": conds, "cond_tag": cond_tag, "shard": a.shard,
           "nshard": a.nshard, "n_goals": len(res), "n_requested": a.n, "budget": a.budget,
           "tag": a.tag, "git_head": head,
           "goal_hash": hashlib.sha256(json.dumps(
               [c.get("seed") for c in res], sort_keys=True).encode()).hexdigest(),
           "canonicalizer_sha256_16": _h(R / "scripts" / "v2_canon.py"),
           "script_sha256_16": _h(__file__),
           "timestamp": datetime.datetime.now().astimezone().isoformat()}
    # atomic write: temp file in the same directory, then rename
    tmp = OUT / f".{stem}.tmp{os.getpid()}"
    json.dump(res, open(tmp, "w"), indent=1); os.replace(tmp, out_f)
    tmpm = OUT / f".{stem}.manifest.tmp{os.getpid()}"
    json.dump(man, open(tmpm, "w"), indent=1); os.replace(tmpm, OUT / f"{stem}.manifest.json")
    print(f"FOQR_WROTE {out_f.name} goal_hash={man['goal_hash'][:16]} canon={man['canonicalizer_sha256_16']}")
    print(f"FOQR_DONE {len(res)} goals")

if __name__ == "__main__": main()
