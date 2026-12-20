#!/usr/bin/env python
"""Source-binding causal intervention, closed loop, protocol v2 ONLY.

Arms (one frozen (alpha, beta) pair; the single arms use its components):
  BASE        no source intervention
  ALPHA_ONLY  +alpha on CURRENT source spans of binding-eligible slots
  BETA_ONLY   -beta  on CONFLICTING (superseded) source spans of binding-eligible slots
  ALPHA_BETA  both

Intervention (scripts/phase8/p8_bias.BiasKernel, unchanged): for every layer and head, attention logits of
query rows i >= H (H = first token of the [SEARCH] step, so the row that predicts the FIRST query token is
included, as are all generated query tokens) are shifted on source key columns k:
      l~[i,k] = l[i,k] + alpha*1[k in CURRENT] - beta*1[k in CONFLICTING]
History rows (< H) are untouched. The bias is cleared before the response call, and the response call runs
with no bias and no mask (asserted every turn). Parsing, DB lookup (protocol v2: canonical `name`), simulator,
evaluator, decoding, manifests and seeds are those of v2 BASE.

Spans: scripts/source_binding_v2/sb_labels.py (oracle, current-turn only, full-line coordinates asserted).

usage: LIG_QUERY_PROMPT=v2 sb_e2e.py --model qwen7b --arm BASE --split test500 --alpha A --beta B
                                     --shard i --nshard k [--limit n]
"""
import argparse, hashlib, json, os, random, sys, time
from pathlib import Path
import importlib.util as iu
import numpy as np

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]
assert os.environ.get("LIG_QUERY_PROMPT") == "v2", "source_binding_v2 runs only under protocol v2"


def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m
    s.loader.exec_module(m); return m


VA = _L("vass", R / "scripts" / "phase6" / "vass.py")
UNI = _L("p5uni", R / "scripts" / "phase5" / "p5_universe.py")
E7, NT, PP, CN = VA.E7, VA.NT, VA.PP, VA.CN
PF = E7.PF
PRE = VA.PRE
sys.path.insert(0, str(R / "scripts" / "source_binding_v2"))
import sb_labels as SL
assert E7.QUERY_PROMPT_VERSION == "v2"
OUTROOT = R / "results" / "source_binding_v2"
ARMS = ["BASE", "ALPHA_ONLY", "BETA_ONLY", "ALPHA_BETA"]
UNSCOREABLE = {"postcode", "internet", "parking"}
INTERVENTION_VERSION = "sb_v1: p8_bias.BiasKernel additive attention-logit bias, all layers/heads, rows>=H"


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def classify_slot(qdom, qraw, cur, olds):
    if not qraw or qdom is None: return "PARSE_FAILURE"
    # olds: every superseded value of this slot
    got = qraw.get(cur[0])
    if got is None: return "OMISSION"
    c = NT.says(str(got), cur[1]); o = any(NT.says(str(got), ov) for ov in olds)
    if c and o: return "OLD_NEW_CONJUNCTION"
    if c: return "CURRENT"
    if o: return "STRICT_STALE"
    return "OTHER_VALUE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--split", required=True, choices=["dev", "test3000", "test500"])
    ap.add_argument("--alpha", type=float, default=0.0); ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--budget", type=int, default=224); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.arm == "BASE": assert a.alpha == 0 and a.beta == 0, "BASE takes no alpha/beta"
    if a.arm == "ALPHA_ONLY": assert a.alpha > 0 and a.beta == 0
    if a.arm == "BETA_ONLY": assert a.beta > 0 and a.alpha == 0
    if a.arm == "ALPHA_BETA": assert a.alpha > 0 and a.beta > 0
    sub = "smoke" if a.limit else "e2e"
    od = OUTROOT / sub / a.model / a.split; od.mkdir(parents=True, exist_ok=True)
    out_f = od / f"{a.arm}_a{a.alpha:g}_b{a.beta:g}_shard{a.shard}of{a.nshard}" \
                 f"{'_limit' + str(a.limit) if a.limit else ''}.json"
    if out_f.exists():
        raise SystemExit(f"REFUSING_OVERWRITE {out_f}")
    MAN = json.load(open(OUTROOT / "MANIFESTS.json"))
    seeds = sorted(MAN[a.split])
    if a.limit: seeds = seeds[:a.limit]
    seeds = seeds[a.shard::a.nshard]

    E7.EX.MODEL = a.model
    from convlab.policy.rule.multiwoz.policy_agenda_multiwoz import UserPolicyAgendaMultiWoz
    from convlab.nlg.template.multiwoz import TemplateNLG
    from convlab.evaluator.multiwoz_eval import MultiWozEvaluator
    from convlab.dst.rule.multiwoz import RuleDST
    PF.install_nlu_shim()
    from convlab.nlu.jointBERT.unified_datasets import BERTNLU
    db = PP.load_db()
    nlu = BERTNLU(mode="sys", config_file="multiwoz21_sys_context3.json", model_file=PF.NLU_URL)
    usr = UserPolicyAgendaMultiWoz(); nlg = TemplateNLG(is_user=True)
    import belief_models as BM
    B = BM.load(a.model); B.sys_prompt = B.sys_prompt + E7.FORMAT + E7.ANSWER
    sys.path.insert(0, str(R / "scripts" / "phase8"))
    from p8_bias import BiasKernel
    MK = BiasKernel(B); MK.set_bias(0.0, [], 0.0, [])
    full, fullhash = UNI.load(6000)
    want = set(seeds)
    cands = [c for c in full if c["seed"] in want]
    assert len(cands) == len(want), "manifest seed missing from universe_6000"
    print(f"  {a.model} {a.arm} a={a.alpha} b={a.beta} split={a.split}: {len(cands)} goals, "
          f"prompt {E7.QUERY_PROMPT_VERSION}", flush=True)

    def rollout(c):
        random.seed(c["seed"]); np.random.seed(c["seed"])
        usr.init_session(); goal = usr.get_goal(); EV = MultiWozEvaluator(); EV.add_goal(goal)
        dst = RuleDST(); dst.init_session()
        dom = c["domain"]
        ctx, sys_act, turns = [], [], []
        from collections import defaultdict as _dd
        prior_vals = _dd(set)
        for t in range(E7.MAX_TURNS):
            ua = usr.predict(sys_act); utext = nlg.generate(ua) if ua else ""
            EV.add_usr_da(ua); dst.update(ua); ctx.append(f"User: {utext}")
            G = {}
            for gd, sv in (dst.state["belief_state"] or {}).items():
                if gd != dom: continue
                for gs, gv in (sv or {}).items():
                    gs_n = gs.replace(" ", "")
                    if gv not in ("", "not mentioned", None) and gs_n in PP.CONSTRAIN.get(dom, ()):
                        G[gs_n] = NT.canon(gv)
            win_start = max(0, len(ctx) - E7.CTX)
            base_ctx = "\n".join(ctx[win_start:])
            ids, off, c_off, H = MK.prepare(PRE + base_ctx + E7.QUERY_STEP, len(PRE + base_ctx))
            ls = VA.line_starts(ctx, win_start, len(ctx) - win_start)
            gold_names = {(h.get("name") or "").lower() for h in PP.query(db, dom, G)}
            lab, lst = SL.label(G, prior_vals, dom, ctx, win_start, t)
            cur_cols = SL.cols(SL.spans(lab, "current"), ls, MK, off, c_off, H, len(PRE))
            old_cols = SL.cols(SL.spans(lab, "old"), ls, MK, off, c_off, H, len(PRE))
            old_cols = sorted(set(old_cols) - set(cur_cols))
            pos = cur_cols if a.arm in ("ALPHA_ONLY", "ALPHA_BETA") else []
            neg = old_cols if a.arm in ("BETA_ONLY", "ALPHA_BETA") else []
            MK.set_bias(a.alpha if pos else 0.0, pos, a.beta if neg else 0.0, neg)
            qtxt, _c, _l, _x = MK.generate(ids, H, [], max_new=E7.QUERY_TOKENS)
            MK.set_bias(0.0, [], 0.0, [])                     # the response call is never biased
            assert MK.alpha == 0.0 and MK.beta == 0.0 and not MK.pos and not MK.neg_cols
            qdom, qraw = CN.parse_query_v2(qtxt)
            dbtxt, names, used = E7.db_block(db, qdom, qraw)
            name_match = E7.LAST_NAME_MATCH
            rtext = PRE + base_ctx + E7.RESP_STEP.format(db=dbtxt)
            rids, _ro, _rc, rH = MK.prepare(rtext, len(PRE + base_ctx))
            stext, _tr, _l2, _n2 = MK.generate(rids, rH, [], max_new=a.budget)
            try:
                parsed = nlu.predict(stext, context=[x.split(": ", 1)[-1] for x in ctx[-3:]])
            except Exception:
                parsed = []
            con = PP.CONSTRAIN.get(dom, ())
            ex_q = {k: NT.canon(str(v)) for k, v in (qraw or {}).items() if k in con}
            slots = {k: {"current": x["current"], "olds": [ov for ov, _s in x["old"]],
                         "cur_span": x["cur_span"], "old_spans": [s for _v, s in x["old"]],
                         "cls": classify_slot(qdom, qraw, (k, x["current"]), [ov for ov, _s in x["old"]])}
                     for k, x in lab.items()}
            turns.append({"t": t, "user": utext, "system": stext, "gold": dict(G),
                          "prior_vals": {k: sorted(v) for k, v in prior_vals.items()},
                          "win_start": win_start, "H": int(H),
                          "query_text": qtxt, "qdom": qdom, "qraw": dict(qraw or {}),
                          "db_names": sorted(names), "name_match": name_match,
                          "binding": slots, "label_stats": lst,
                          "n_pos_cols": len(pos), "n_neg_cols": len(neg),
                          "pos_cols": pos, "neg_cols": neg,
                          "pos_text": B.tok.decode(ids[0, pos].tolist()) if pos else "",
                          "neg_text": B.tok.decode(ids[0, neg].tolist()) if neg else "",
                          "intervened": int(bool(pos) or bool(neg)),
                          "query_exact": int(qdom == dom and ex_q == G),
                          "db_equiv": int(bool(names) and set(names) == gold_names),
                          "parse_ok": int(bool(qraw) and qdom is not None), "domain_ok": int(qdom == dom)})
            EV.add_sys_da(parsed); ctx.append(f"System: {stext}"); sys_act = parsed
            for _k, _v in G.items():
                prior_vals[_k].add(NT.canon(str(_v)))
            if usr.is_terminated():
                break
        try:
            succ = int(EV.task_success(ref2goal=True))
        except Exception:
            succ = 0
        return {"seed": c["seed"], "domain": dom, "info": c["info"], "reqt": c["reqt"],
                "scoreable": int(not (set(c["reqt"] or []) & UNSCOREABLE)),
                "success": succ, "turns_n": len(turns),
                "termination": "user_terminated" if usr.is_terminated() else "turn_cap",
                "n_intervened_turns": sum(x["intervened"] for x in turns),
                "lines": ctx, "turns": turns}

    res, t0 = [], time.time()
    for n, c in enumerate(cands):
        res.append(rollout(c))
        if (n + 1) % 5 == 0:
            el = (time.time() - t0) / 60
            print(f"  {n+1}/{len(cands)} goals, {el:.1f} min", flush=True)
    meta = {"experiment": "source_binding_v2", "model": a.model, "arm": a.arm, "split": a.split,
            "manifest": str(OUTROOT / "MANIFESTS.json"), "manifest_hash": MAN["hash"][a.split],
            "shard": a.shard, "nshard": a.nshard, "limit": a.limit, "seeds": seeds,
            "query_prompt_version": E7.QUERY_PROMPT_VERSION,
            "query_prompt_hash": hashlib.sha256(E7.QUERY_STEP.encode()).hexdigest(),
            "name_lookup": "canonical",
            "intervention_version": INTERVENTION_VERSION,
            "intervention_hash": {"sb_e2e": sha(__file__), "sb_labels": sha(SL.__file__),
                                  "p8_bias": sha(R / "scripts/phase8/p8_bias.py"),
                                  "p4_mask": sha(R / "scripts/phase4/p4_mask.py"),
                                  "e7c": sha(R / "scripts/v2_e7c_closedloop.py")},
            "alpha": a.alpha, "beta": a.beta,
            "layers_heads": "all layers, all heads (mask broadcast (1,1,q,kv)); query rows >= H only",
            "source_span_definition": "sb_labels.py: latest in-window USER mention (full-line coords, "
                                      "asserted); CURRENT = binding-eligible slots only; CONFLICTING = all "
                                      "superseded values of those slots, same -beta; overlap -> current",
            "response_call": "unbiased, unmasked (asserted per turn)",
            "universe_6000_hash": fullhash, "wall_minutes": (time.time() - t0) / 60}
    tmp = out_f.with_suffix(".tmp"); json.dump({"meta": meta, "goals": res}, open(tmp, "w"), indent=1)
    tmp.rename(out_f)
    print(f"SB_E2E_WROTE {out_f}")
    print(f"SB_E2E_DONE {a.model} {a.arm} {a.split} shard{a.shard} goals={len(res)} "
          f"succ={sum(g['success'] for g in res)} intervened_turns={sum(g['n_intervened_turns'] for g in res)}")


if __name__ == "__main__":
    main()
