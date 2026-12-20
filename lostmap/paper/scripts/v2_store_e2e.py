#!/usr/bin/env python
"""External overwrite belief store under the frozen canon-v2 FOQR closed loop. Implements PREREG_I v1.0
Derived from scripts/v2_foqr_e2e_canon.py; the loop is
identical except for the additions PREREG_I specifies:

  update step   after every user turn, before the search step, the model sees the current store block
                and the new user turn only (no history) and emits SET slot=value / CLEAR slot / NONE
                lines, greedy, 64 new tokens
  op parser     SET remainder through CN.parse_query_v2; provenance gate NT.says against every user
                turn so far; CLEAR through the frozen SLOTKEYS; overwrite semantics
  store block   the frozen GOLD serialization (v2_oracle.serialize) restricted to what the store holds,
                at GOLD_QUERY's position in the search step only; never in the response step
  arms          V1 executes dict(store) under the model's own parsed domain;
                V2 executes the raw parsed query filtered to pairs the store holds with an equal value

--smoke runs the 10 eligible candidates after the pool's 500 (same generator, pre-shuffle order) and
never calls the task evaluator's outcome methods; it records format and runtime metrics only.
The sha256 of UPDATE_STEP, of the store-block template and of the op-parser source is written into
every output file.
"""
import argparse, json, sys, random, time, collections, re, inspect, hashlib, traceback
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
OUT_RAW = R / "results" / "store" / "raw"; OUT_SMOKE = R / "results" / "store" / "smoke"; PRE = "[DIALOGUE]\n"
ARMS = ("V1", "V2")
POOL_N, SMOKE_N = 500, 10                  # PREREG_I: the FOQR 500-goal pool; smoke = next 10 candidates
CANON_SHA16 = "bdcabdc4dfa239c5"           # PREREG_I: CN.parse_query_v2 as frozen

# ---- PREREG_I frozen text -------------------------------------------------------------------------------
UPDATE_STEP = ("\n\n[STATE UPDATE]\nUpdate the search constraints using only the new user turn. Write one "
               "operation per line: SET slot=value to record or replace a value the user stated, CLEAR slot "
               "to remove a constraint the user no longer wants. Use only these slot names: area, "
               "pricerange, food, type, stars, parking, internet. Use the user's own words for the values. "
               "If nothing changes, write NONE.\n")
UPDATE_TOKENS = 64
NEW_TURN = "\n\n[NEW USER TURN]\nUser: "
# store-block template: header, one row per slot in sorted order, or the empty marker
STORE_HEAD = "\n\n[BELIEF STATE]\nconstraints:"
STORE_ROW = "\n  {k}: {v}"
STORE_NONE = "\n  none"

def store_block(store):
    """The frozen GOLD serialization restricted to the store: header and constraint lines only."""
    if not store: return STORE_HEAD + STORE_NONE
    return STORE_HEAD + "".join(STORE_ROW.format(k=k, v=store[k]) for k in sorted(store))

def apply_update(txt, store, user_turns, t):
    """PREREG_I op parser. Returns (new store, op log, line counts). Overwrite semantics, no history."""
    new = dict(store); ops = []; n = collections.Counter()
    for line in txt.split("\n"):
        m = re.match(r"^\s*SET\s+(.+)$", line)
        if m:
            n["set_lines"] += 1
            _, pc = CN.parse_query_v2(m.group(1))
            if not pc:
                ops.append({"turn": t, "op": "SET", "line": line, "slot": None, "value": None,
                            "verdict": "rejected", "reason": "unparsable_op"})
                continue
            for s, v in pc.items():
                if any(NT.says(u, v) for u in user_turns):
                    new[s] = v
                    ops.append({"turn": t, "op": "SET", "line": line, "slot": s, "value": v,
                                "verdict": "accepted", "reason": None})
                else:
                    ops.append({"turn": t, "op": "SET", "line": line, "slot": s, "value": v,
                                "verdict": "rejected", "reason": "not_in_user_turns"})
            continue
        m = re.match(r"^\s*CLEAR\s+(.+)$", line)
        if m:
            n["clear_lines"] += 1
            s = CN.SLOTKEYS.get(m.group(1).strip().lower().strip(" -*.\t"))
            if s is None:
                ops.append({"turn": t, "op": "CLEAR", "line": line, "slot": None, "value": None,
                            "verdict": "rejected", "reason": "unknown_slot"})
            else:
                ops.append({"turn": t, "op": "CLEAR", "line": line, "slot": s, "value": new.get(s),
                            "verdict": "accepted", "reason": None})
                new.pop(s, None)
            continue
        if line.strip() == "NONE": n["none_lines"] += 1
        elif line.strip(): n["other_lines"] += 1
        else: n["blank_lines"] += 1
    return new, ops, dict(n)

def execute(arm, qraw, store):
    """V1: the store replaces the parsed constraints. V2: parsed pairs kept only if the store agrees."""
    if arm == "V1": return dict(store), []
    cons, drops = {}, []
    for k, v in qraw.items():
        if store.get(k) == v: cons[k] = v
        else: drops.append({"slot": k, "value": v,
                            "reason": "slot_not_in_store" if k not in store else "value_mismatch"})
    return cons, drops

def _sha(s): return hashlib.sha256(s.encode()).hexdigest()
def frozen_hashes():
    return {"update_step_sha256": _sha(UPDATE_STEP),
            "store_template_sha256": _sha(json.dumps([STORE_HEAD, STORE_ROW, STORE_NONE])),
            "store_template_def": "sha256(json.dumps([STORE_HEAD, STORE_ROW, STORE_NONE]))",
            "store_template": [STORE_HEAD, STORE_ROW, STORE_NONE],
            "store_block_source_sha256": _sha(inspect.getsource(store_block)),
            "op_parser_sha256": _sha(inspect.getsource(apply_update)),
            "op_parser_def": "sha256(inspect.getsource(apply_update))",
            "new_turn_marker_sha256": _sha(NEW_TURN)}

def _selfcheck():
    """The store block must equal the frozen GOLD serialization minus the domain and request lines."""
    for d in ({}, {"area": "north"}, {"stars": "4", "area": "centre", "food": "thai"}):
        full = OR.serialize("hotel", d, [])
        exp = full.replace("\ndomain: hotel", "", 1).rsplit("\nrequests:", 1)[0]
        assert store_block(d) == exp, (store_block(d), exp)
    got = hashlib.sha256((R / "scripts" / "v2_canon.py").read_bytes()).hexdigest()[:16]
    assert got == CANON_SHA16, f"canonicalizer drifted: {got} != {CANON_SHA16}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen7b"); ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--budget", type=int, default=224)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    _selfcheck()
    if a.smoke and (a.shard, a.nshard) != (0, 1): raise SystemExit("--smoke is unsharded")
    import os
    if a.smoke: out_f = OUT_SMOKE / f"smoke_{a.model}_{a.arm}.json"
    else: out_f = OUT_RAW / f"store_{a.model}_{a.arm}_shard{a.shard}of{a.nshard}.json"
    if out_f.exists() and not a.overwrite:
        raise SystemExit(f"REFUSING_OVERWRITE {out_f} exists; pass --overwrite to replace")
    out_f.parent.mkdir(parents=True, exist_ok=True)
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

    # identical goal universe to FOQR; the smoke continues the same loop past the pool's 500
    ngen = POOL_N + SMOKE_N if a.smoke else POOL_N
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
        if len(cands) >= ngen: break
    assert len(cands) == ngen, f"only {len(cands)} eligible candidates"
    pool = cands[:POOL_N]
    pool_seed_hash = hashlib.sha256(json.dumps(sorted(c["seed"] for c in pool)).encode()).hexdigest()
    if a.smoke:
        cands = cands[POOL_N:POOL_N + SMOKE_N]
        assert not ({c["seed"] for c in cands} & {c["seed"] for c in pool})
    else:
        np.random.default_rng(955400).shuffle(pool); cands = pool[a.shard::a.nshard]
    print(f"  {len(cands)} {'smoke' if a.smoke else 'paired'} goals, arm {a.arm}", flush=True)

    def rollout(c, arm, smoke):
        random.seed(c["seed"]); np.random.seed(c["seed"])
        usr.init_session(); goal = usr.get_goal(); ev = MultiWozEvaluator(); ev.add_goal(goal)
        dst = RuleDST(); dst.init_session()
        dom = c["domain"]
        gold_full = {(h.get("name") or "").lower() for h in PP.query(db, dom, c["info"])}
        ctx, sys_act, tr = [], [], []
        store, uturns = {}, []                      # PREREG_I: the store starts empty, gold never touches it
        for t in range(NT.MAX_TURNS):
            t_turn = time.time()
            ua = usr.predict(sys_act); utext = nlg.generate(ua) if ua else ""
            ev.add_usr_da(ua); dst.update(ua); ctx.append(f"User: {utext}")
            base_ctx = "\n".join(ctx[-E7.CTX:])
            G = {}
            for gd, sv in (dst.state["belief_state"] or {}).items():
                if gd != dom: continue
                for gs, gv in (sv or {}).items():
                    if gv not in ("", "not mentioned", None) and gs in PP.CONSTRAIN.get(dom, ()): G[gs] = NT.canon(gv)
            # PREREG_I update step: store block and the new user turn only, no history
            uturns.append(utext)
            utxt, ucap, _ = E7.run_step(M, torch, blocks, layer, PRE + store_block(store) + NEW_TURN + utext + UPDATE_STEP,
                                        "C0_base", "", "", dev, UPDATE_TOKENS)
            store, ops, lines = apply_update(utxt, store, uturns, t)
            block = store_block(store)                  # at GOLD_QUERY's position
            qtxt, _, _ = E7.run_step(M, torch, blocks, layer, PRE + base_ctx + block + E7.QUERY_STEP,
                                     "C0_base", "", "", dev, E7.QUERY_TOKENS)
            qdom, qraw = CN.parse_query_v2(qtxt)   # v2 canonicalizer
            opp = FQ.opportunities(qraw, G)
            cons, drops = execute(arm, qraw, store)   # PREREG_I: executed query
            dbtxt, names, _ = E7.db_block(db, qdom, cons)
            stext, trunc, _ = E7.run_step(M, torch, blocks, layer,
                                          PRE + base_ctx + E7.RESP_STEP.format(db=dbtxt),
                                          "C0_base", "", "", dev, a.budget)
            try: parsed = nlu.predict(stext, context=[x.split(": ", 1)[-1] for x in ctx[-3:]])
            except Exception: parsed = []
            rej = collections.Counter(o["reason"] for o in ops if o["verdict"] == "rejected")
            rec = {"t": t, "user": utext, "update_text": utxt, "update_trunc": int(ucap), "ops": ops, "lines": lines,
                   "update_parsed": int(any(lines.get(k, 0) for k in ("set_lines", "clear_lines", "none_lines"))),
                   "n_set_proposed": sum(o["op"] == "SET" for o in ops),
                   "n_set_accepted": sum(o["op"] == "SET" and o["verdict"] == "accepted" for o in ops),
                   "n_clear": sum(o["op"] == "CLEAR" and o["verdict"] == "accepted" for o in ops),
                   "rej_not_in_user_turns": rej["not_in_user_turns"], "rej_unparsable_op": rej["unparsable_op"],
                   "rej_unknown_slot": rej["unknown_slot"],
                   "store": dict(store), "n_store": len(store),
                   "query_text": qtxt, "qdom": qdom, "qraw": dict(qraw), "executed": dict(cons), "drops": drops,
                   "drop_slot_not_in_store": sum(d["reason"] == "slot_not_in_store" for d in drops),
                   "drop_value_mismatch": sum(d["reason"] == "value_mismatch" for d in drops),
                   "unparsable": int(not qraw), "domain_parsed": int(qdom is not None), "trunc": int(trunc),
                   "turn_seconds": None}
            if not smoke:
                got = set(names); low = stext.lower()
                gs_set = {(h.get("name") or "").lower() for h in PP.query(db, dom, G)} if G else set()
                rec_ = np.mean([1.0 if (cons.get(k) and NT.says(cons[k], v)) else 0.0 for k, v in G.items()]) if G else np.nan
                extra = [k for k in cons if k in PP.CONSTRAIN.get(dom, ()) and k not in G]
                prec = (len([k for k in cons if k in G]) / len(cons)) if cons else np.nan
                rec.update({"binding_recall": (float(rec_) if rec_ == rec_ else None),
                           "unsupported": len(extra), "query_precision": (float(prec) if prec == prec else None),
                           "db_equiv": int(bool(gs_set) and got == gs_set),
                           "exact_full": int(bool(gold_full) and got == gold_full),
                           "empty": int(not got),
                           "contains_gold": int(bool(got & gold_full)),
                           "iou": (len(got & gold_full) / len(got | gold_full)) if (got | gold_full) else 0.0,
                           "entity": int(any(g in low for g in gold_full if g)),
                           "opp_V": int(opp["V"]), "opp_A": int(opp["A"]), "opp_D": int(opp["D"]),
                           "domain_ok": int(qdom == dom), "n_gold": len(G), "n_qraw": len(qraw)})
                # PREREG_I store fidelity, raw-query metrics and store-relative retrieval failure
                sp, gp = set(store.items()), set(G.items()); hit = len(sp & gp)
                rraw = np.mean([1.0 if (qraw.get(k) and NT.says(qraw[k], v)) else 0.0 for k, v in G.items()]) if G else np.nan
                srf_den = [s for s in G if store.get(s) == G[s]]
                rec.update({"gold": dict(G),
                            "store_precision": (hit / len(sp)) if sp else None,
                            "store_recall": (hit / len(gp)) if gp else None,
                            "store_f1": (2 * hit / (len(sp) + len(gp))) if (sp or gp) else None,
                            "raw_unsupported": len([k for k in qraw if k in PP.CONSTRAIN.get(dom, ()) and k not in G]),
                            "raw_binding_recall": (float(rraw) if rraw == rraw else None),
                            "store_rf": sum(1 for s in srf_den if not (qraw.get(s) and NT.says(qraw[s], G[s]))),
                            "store_rf_den": len(srf_den)})
            rec["turn_seconds"] = time.time() - t_turn
            tr.append(rec)
            ev.add_sys_da(parsed); ctx.append(f"System: {stext}"); sys_act = parsed
            if usr.is_terminated(): break
        f = lambda k: float(np.nanmean([x[k] for x in tr if x[k] is not None])) if tr else float("nan")
        fmt = {"turns": len(tr), "update_parsed": f("update_parsed"), "update_trunc": f("update_trunc"),
               "n_set_proposed": f("n_set_proposed"), "n_set_accepted": f("n_set_accepted"), "n_clear": f("n_clear"),
               "rej_not_in_user_turns": f("rej_not_in_user_turns"), "rej_unparsable_op": f("rej_unparsable_op"),
               "rej_unknown_slot": f("rej_unknown_slot"), "n_store": f("n_store"),
               "drop_slot_not_in_store": f("drop_slot_not_in_store"), "drop_value_mismatch": f("drop_value_mismatch"),
               "unparsable": f("unparsable"), "domain_parsed": f("domain_parsed"), "trunc": f("trunc")}
        if smoke: return fmt, tr
        try: succ = int(ev.task_success(ref2goal=True))
        except Exception: succ = 0
        try: inf = ev.inform_F1(ref2goal=True, aggregate=True)
        except Exception: inf = (None, None, None)
        try: comp = int(bool(ev.complete))
        except Exception: comp = 0
        out = {"success": succ, "inform_f1": inf[2], "complete": comp, "turns": len(tr),
               "db_equiv": f("db_equiv"), "exact_full": f("exact_full"), "empty": f("empty"),
               "unparsable": f("unparsable"), "contains_gold": f("contains_gold"), "iou": f("iou"),
               "entity": f("entity"), "binding_recall": f("binding_recall"),
               "unsupported": f("unsupported"), "query_precision": f("query_precision"),
               "opp_V": f("opp_V"), "opp_A": f("opp_A"), "opp_D": f("opp_D"), "domain_ok": f("domain_ok"),
               "any_opp_V": int(any(x["opp_V"] for x in tr)), "any_opp_A": int(any(x["opp_A"] for x in tr)),
               "any_opp_D": int(any(x["opp_D"] for x in tr)),
               "any_domain_err": int(any(not x["domain_ok"] for x in tr)),
               "any_empty": int(any(x["empty"] for x in tr)),
               "store_precision": f("store_precision"), "store_recall": f("store_recall"), "store_f1": f("store_f1"),
               "raw_unsupported": f("raw_unsupported"), "raw_binding_recall": f("raw_binding_recall"),
               "store_rf": f("store_rf"), "store_rf_sum": int(sum(x["store_rf"] for x in tr)),
               "store_rf_den_sum": int(sum(x["store_rf_den"] for x in tr))}
        out.update({k: v for k, v in fmt.items() if k not in out})
        return out, tr

    res = []; t0 = time.time(); crashes = []
    for n, c in enumerate(cands):
        row = dict(c); tg = time.time()
        if a.smoke:
            try: row[a.arm], row["trace"] = rollout(c, a.arm, True)
            except Exception:
                crashes.append({"seed": c["seed"], "traceback": traceback.format_exc()})
                row[a.arm], row["trace"] = None, None
                print(f"  CRASH seed {c['seed']}\n{crashes[-1]['traceback']}", flush=True)
        else:
            row[a.arm], row["trace"] = rollout(c, a.arm, False)
        row["goal_seconds"] = time.time() - tg
        res.append(row)
        if (n + 1) % 5 == 0 or a.smoke: print(f"  {n+1}/{len(cands)} goals, {(time.time()-t0)/60:.1f} min", flush=True)

    import subprocess, datetime
    def _h(p):
        try: return hashlib.sha256(Path(p).read_bytes()).hexdigest()
        except Exception: return None
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(R), capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        head = None
    meta = {"prereg": "PREREG_I v1.0", "mode": "smoke" if a.smoke else "pool", "model": a.model, "arm": a.arm,
            "shard": a.shard, "nshard": a.nshard, "n_goals": len(res), "budget": a.budget,
            "query_tokens": E7.QUERY_TOKENS, "update_tokens": UPDATE_TOKENS, "git_head": head,
            "goal_hash": hashlib.sha256(json.dumps([c.get("seed") for c in res], sort_keys=True).encode()).hexdigest(),
            "pool_seed_hash": pool_seed_hash, "canonicalizer_sha256": _h(R / "scripts" / "v2_canon.py"),
            "foqr_parent_sha256": _h(R / "scripts" / "v2_foqr_e2e_canon.py"),
            "script_sha256": _h(__file__), **frozen_hashes(),
            "wall_minutes": (time.time() - t0) / 60,
            "timestamp": datetime.datetime.now().astimezone().isoformat()}
    if a.smoke:
        trs = [x for r in res if r["trace"] for x in r["trace"]]
        opsl = [o for x in trs for o in x["ops"]]
        nset = sum(x["lines"].get("set_lines", 0) for x in trs)
        other = [ln for x in trs for ln in x["update_text"].split("\n")
                 if ln.strip() and not re.match(r"^\s*(SET|CLEAR)\s+", ln) and ln.strip() != "NONE"]
        summ = {"goals": len(res), "crashes": len(crashes), "turns": len(trs),
                "update_parse_rate": float(np.mean([x["update_parsed"] for x in trs])) if trs else None,
                "update_trunc_rate": float(np.mean([x["update_trunc"] for x in trs])) if trs else None,
                "set_lines": nset, "clear_lines": sum(x["lines"].get("clear_lines", 0) for x in trs),
                "none_lines": sum(x["lines"].get("none_lines", 0) for x in trs),
                "other_lines": sum(x["lines"].get("other_lines", 0) for x in trs),
                "unparsable_op_rate_per_set_line": (sum(o["reason"] == "unparsable_op" for o in opsl) / nset) if nset else None,
                "set_ops_proposed": sum(o["op"] == "SET" and o["slot"] is not None for o in opsl),
                "set_ops_accepted": sum(o["op"] == "SET" and o["verdict"] == "accepted" for o in opsl),
                "rejected_by_reason": dict(collections.Counter(o["reason"] for o in opsl if o["verdict"] == "rejected")),
                "clear_accepted": sum(o["op"] == "CLEAR" and o["verdict"] == "accepted" for o in opsl),
                "clear_removed_value": sum(o["op"] == "CLEAR" and o["verdict"] == "accepted" and o["value"] is not None
                                           for o in opsl),
                "update_starts_with_bracket_rate": float(np.mean([x["update_text"].startswith("[") for x in trs])) if trs else None,
                "search_parse_rate": float(np.mean([1 - x["unparsable"] for x in trs])) if trs else None,
                "domain_parse_rate": float(np.mean([x["domain_parsed"] for x in trs])) if trs else None,
                "mean_n_store": float(np.mean([x["n_store"] for x in trs])) if trs else None,
                "v2_drops_by_reason": dict(collections.Counter(d["reason"] for x in trs for d in x["drops"])),
                "resp_trunc_rate": float(np.mean([x["trunc"] for x in trs])) if trs else None,
                "sec_per_goal": float(np.mean([r["goal_seconds"] for r in res])) if res else None,
                "sec_per_turn": float(np.mean([x["turn_seconds"] for x in trs])) if trs else None,
                "other_line_examples": other[:12]}
        meta["smoke_summary"] = summ; meta["crashes"] = crashes
    tmp = out_f.parent / f".{out_f.stem}.tmp{os.getpid()}"
    json.dump({"meta": meta, "goals": res}, open(tmp, "w"), indent=1); os.replace(tmp, out_f)
    print(f"STORE_WROTE {out_f} goal_hash={meta['goal_hash'][:16]} update_step={meta['update_step_sha256'][:16]} "
          f"store_template={meta['store_template_sha256'][:16]} op_parser={meta['op_parser_sha256'][:16]}")
    if a.smoke: print("SMOKE_SUMMARY " + json.dumps(meta["smoke_summary"]), flush=True)
    print(f"STORE_DONE {len(res)} goals")

if __name__ == "__main__": main()
