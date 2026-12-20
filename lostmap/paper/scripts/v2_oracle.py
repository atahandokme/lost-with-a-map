#!/usr/bin/env python
"""Gold belief-state oracle gate. Natural MultiWOZ under the frozen E7-v3 closed loop.

The only change between conditions is whether the current gold dialogue state is written into the
prompt, in a frozen serialization. No gold entity, no database answer, no system action, no
recommended response, nothing beyond the state the tracker holds from the user's own acts.
  BASE        no state block
  GOLD_QUERY  state block in the search step only
  GOLD_BOTH   state block in the search step and the response step
"""
import argparse, json, sys, random, time
import numpy as np
from pathlib import Path
import importlib.util as iu
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
E7 = _L("e7c", R / "scripts" / "v2_e7c_closedloop.py")
NT = _L("nt", R / "scripts" / "v2_nat_toy.py")
PF, EX, PP = E7.PF, E7.EX, E7.PP
OUT = R / "results" / "belief_v2"
CONDS = ("BASE", "GOLD_QUERY", "GOLD_BOTH")

def serialize(dom, cons, reqs):
    """Frozen serialization. State only."""
    out = ["\n\n[BELIEF STATE]", f"domain: {dom}"]
    out.append("constraints:")
    for k in sorted(cons): out.append(f"  {k}: {cons[k]}")
    if not cons: out.append("  none")
    out.append("requests:")
    for k in sorted(reqs): out.append(f"  {k}")
    if not reqs: out.append("  none")
    return "\n".join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b"); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--budget", type=int, default=224); ap.add_argument("--tag", default="gate")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--conds", default=",".join(CONDS)); a = ap.parse_args()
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
    _, M, _ = EX.setup(); dev = "cuda"
    M.sys_prompt = M.sys_prompt + E7.FORMAT + E7.ANSWER
    layer = M.layers[1]; blocks = M.model.model.layers if hasattr(M.model, "model") else M.model.layers
    cands = []
    for sd in range(NT.SEED_BASE, NT.SEED_BASE + 4000):
        random.seed(sd); np.random.seed(sd); usr.init_session(); goal = usr.get_goal()
        if any((goal.get(d) or {}).get("book") for d in goal if isinstance(goal.get(d), dict)): continue
        act = [d for d in goal if isinstance(goal.get(d), dict) and ((goal[d].get("info") or {}) or (goal[d].get("reqt") or []))]
        if len(act) != 1 or act[0] not in E7.DOMAINS: continue
        dom = act[0]
        info = {k.replace(" ", ""): NT.canon(v) for k, v in ((goal[dom].get("info") or {}).items())}
        info = {k: v for k, v in info.items() if k in PP.CONSTRAIN[dom]}
        if not info or not (goal[dom].get("reqt") or []): continue
        cands.append({"seed": sd, "domain": dom, "info": info, "reqt": sorted(goal[dom]["reqt"])})
        if len(cands) >= 300: break
    np.random.default_rng(955400).shuffle(cands); cands = cands[:a.n][a.shard::a.nshard]
    conds = a.conds.split(",")
    print(f"  {len(cands)} natural goals, conditions {conds}", flush=True)

    def rollout(c, cond):
        random.seed(c["seed"]); np.random.seed(c["seed"])
        usr.init_session(); goal = usr.get_goal(); ev = MultiWozEvaluator(); ev.add_goal(goal)
        dst = RuleDST(); dst.init_session()
        dom, info, reqt = c["domain"], c["info"], c["reqt"]
        gold_names = {(h.get("name") or "").lower() for h in
                      PP.query(db, dom, {k: v for k, v in info.items() if k in PP.CONSTRAIN[dom]})}
        ctx, sys_act, tr = [], [], []
        for t in range(NT.MAX_TURNS):
            ua = usr.predict(sys_act); utext = nlg.generate(ua) if ua else ""
            ev.add_usr_da(ua); dst.update(ua); ctx.append(f"User: {utext}")
            gcons = {}
            for gd, sv in (dst.state["belief_state"] or {}).items():
                if gd != dom: continue
                for gs, gv in (sv or {}).items():
                    if gv not in ("", "not mentioned", None) and gs in PP.CONSTRAIN.get(dom, ()): gcons[gs] = NT.canon(gv)
            greq = sorted({s for d2, ss in (dst.state.get("request_state") or {}).items() if d2 == dom for s in ss})
            block = serialize(dom, gcons, greq) if cond != "BASE" else ""
            base_ctx = "\n".join(ctx[-E7.CTX:])
            qprompt = "[DIALOGUE]\n" + base_ctx + block + E7.QUERY_STEP
            qtxt, _, _ = E7.run_step(M, torch, blocks, layer, qprompt, "C0_base", "", "", dev, E7.QUERY_TOKENS)
            qdom, cons = E7.parse_query(qtxt)
            dbtxt, names, _ = E7.db_block(db, qdom, cons)
            rblock = block if cond == "GOLD_BOTH" else ""
            rprompt = "[DIALOGUE]\n" + base_ctx + rblock + E7.RESP_STEP.format(db=dbtxt)
            stext, trunc, _ = E7.run_step(M, torch, blocks, layer, rprompt, "C0_base", "", "", dev, a.budget)
            try: parsed = nlu.predict(stext, context=[x.split(": ", 1)[-1] for x in ctx[-3:]])
            except Exception: parsed = []
            got = set(names); low = stext.lower()
            gs_set = {(h.get("name") or "").lower() for h in PP.query(db, dom, gcons)} if gcons else set()
            fid = np.mean([1.0 if (cons.get(k) and NT.says(cons[k], v)) else 0.0 for k, v in gcons.items()]) if gcons else np.nan
            tr.append({"t": t, "query": qtxt[:200], "belief_fidelity": (float(fid) if fid == fid else None),
                       "db_equiv": int(bool(gs_set) and got == gs_set), "entity": int(any(g in low for g in gold_names if g)),
                       "malformed": int(len(cons) == 0), "trunc": int(trunc), "n_acts": len(parsed)})
            ev.add_sys_da(parsed); ctx.append(f"System: {stext}"); sys_act = parsed
            if usr.is_terminated(): break
        try: succ = int(ev.task_success(ref2goal=True))
        except Exception: succ = 0
        try: inf = ev.inform_F1(ref2goal=True, aggregate=True)
        except Exception: inf = (None, None, None)
        try: comp = int(bool(ev.complete))
        except Exception: comp = 0
        f = lambda k: float(np.nanmean([x[k] for x in tr if x[k] is not None])) if tr else float("nan")
        return {"success": succ, "inform_p": inf[0], "inform_r": inf[1], "inform_f1": inf[2], "complete": comp,
                "turns": len(tr), "turn_cap": int(len(tr) >= NT.MAX_TURNS), "belief_fidelity": f("belief_fidelity"),
                "db_equiv": f("db_equiv"), "entity": f("entity"), "malformed": f("malformed"), "trunc": f("trunc"),
                "trace": tr}

    res = []; t0 = time.time()
    for n, c in enumerate(cands):
        row = dict(c)
        for cond in conds: row[cond] = rollout(c, cond)
        res.append(row)
        if (n + 1) % 5 == 0: print(f"  {n+1}/{len(cands)} goals, {(time.time()-t0)/60:.1f} min", flush=True)
    tag = f"oracle_{a.tag}_{a.model}_shard{a.shard}"
    json.dump(res, open(OUT / f"{tag}.json", "w"), indent=1)
    print(f"ORACLE_DONE {len(res)} goals -> {tag}")

if __name__ == "__main__": main()
