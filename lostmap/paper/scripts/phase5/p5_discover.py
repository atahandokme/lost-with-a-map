#!/usr/bin/env python
"""Stage 5A: natural BASE discovery with complete trajectory capture.

WHAT THIS IS. The frozen no-state BASE closed loop (v2_oracle.py cond="BASE": dialogue -> SEARCH -> DB ->
response, no belief state ever shown), run through the validated Phase-4 explicit-4D-mask kernel path with an
EMPTY mask set. Phase 5 therefore has its own internally consistent BASE that is byte-comparable to its own
intervention arms, rather than borrowing Track D's BASE, which sits on a different SDPA kernel (measured
91-94% query-text agreement, see results/integrity/P4_KERNEL_AUDIT.json).

WHY IT EXISTS. No frozen artifact stores system-turn text, so the exact tokenized SEARCH prefix of a natural
dialogue cannot be reconstructed offline. This runner saves the complete trajectory -- every user turn, every
system response, the exact SEARCH context string, the intervention boundary, and localized source spans --
so Stage 5B can replay the identical natural prefix through all five mask arms without regenerating anything.

ELIGIBILITY, structural and frozen BEFORE any intervention outcome is seen. At a SEARCH decision at turn t:
  1. the gold state's value for `slot` changed from v_old to v_new (both non-empty, distinct)
  2. `slot` is present in the gold state at t, so it is currently actionable
  3. some user turn j mentions v_old, some later user turn k <= t mentions v_new, k > j
  4. BOTH mentions still lie inside the visible context window, so both are maskable
  5. BOTH mentions localize to non-empty token spans in the tokenized prefix
Nothing about the model's output enters this rule. Events are recorded whether BASE is right or wrong.

usage: p5_discover.py --model qwen7b --ngoals 3000 --shard 0 --nshard 10
"""
import argparse, collections, hashlib, json, random, re, sys, time
from pathlib import Path
import importlib.util as iu
import numpy as np

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]


def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m
    s.loader.exec_module(m); return m


SI = _L("storeI", R / "scripts" / "v2_store_e2e.py")
MM = _L("p4mask", R / "scripts" / "phase4" / "p4_mask.py")
E7, NT, PP, CN, PF, EX = SI.E7, SI.NT, SI.PP, SI.CN, SI.PF, SI.EX
PRE = SI.PRE
OUT = R / "results" / "phase5" / "discovery"
SLOTNAMES = set(CN.SLOTKEYS) | {"domain", "restaurant", "hotel", "attraction"}


def find_mention(line, value):
    """Last word-bounded occurrence of any FROZEN VALMATCH surface variant of `value`. Returns
    (start, end, surface) in `line` coordinates, or None. Uses NT.VALMATCH so the surface actually
    present in the dialogue is masked, not the canonical label (e.g. 'free wifi' for internet=yes)."""
    low = line.lower()
    best = None
    for w in NT.VALMATCH.get(str(value).lower(), (str(value).lower(),)):
        for m in re.finditer(r"\b" + re.escape(w) + r"\b", low):
            if best is None or m.start() > best[0]:
                best = (m.start(), m.end(), w)
    return best


UNI = _L("p5uni", R / "scripts" / "phase5" / "p5_universe.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ngoals", type=int, default=3000)
    ap.add_argument("--start", type=int, default=0,
                    help="process universe[start:ngoals] only, so an extension rung never "
                         "recomputes goals an earlier rung already covered")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--budget", type=int, default=224)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"n{a.ngoals}" if not a.start else f"n{a.ngoals}_s{a.start}"
    out_f = OUT / f"p5disc_{a.model}_{tag}_shard{a.shard}of{a.nshard}.json"
    if out_f.exists() and not a.overwrite:
        raise SystemExit(f"REFUSING_OVERWRITE {out_f}")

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

    universe, uhash = UNI.load(a.ngoals)   # cached + hash-asserted; identical across all shards
    universe = universe[a.start:]          # rung slice; sharding is over the NEW goals only
    cands = universe[a.shard::a.nshard]
    print(f"  universe {len(universe)} goals hash {uhash[:16]}, shard {a.shard}/{a.nshard} -> {len(cands)}",
          flush=True)

    import belief_models as BM
    B = BM.load(a.model)
    B.sys_prompt = B.sys_prompt + E7.FORMAT + E7.ANSWER
    MK = MM.MaskedLM(B)
    print(f"  model {a.model} loaded, P4 kernel path, empty mask", flush=True)

    def rollout(c):
        random.seed(c["seed"]); np.random.seed(c["seed"])
        usr.init_session(); goal = usr.get_goal(); ev = MultiWozEvaluator(); ev.add_goal(goal)
        dst = RuleDST(); dst.init_session()
        dom = c["domain"]
        gold_full = {(h.get("name") or "").lower() for h in PP.query(db, dom, c["info"])}
        ctx, sys_act, turns, events = [], [], [], []
        prev_gold = {}
        for t in range(NT.MAX_TURNS):
            ua = usr.predict(sys_act); utext = nlg.generate(ua) if ua else ""
            ev.add_usr_da(ua); dst.update(ua); ctx.append(f"User: {utext}")
            G = {}
            for gd, sv in (dst.state["belief_state"] or {}).items():
                if gd != dom: continue
                for gs, gv in (sv or {}).items():
                    gs_n = gs.replace(" ", "")
                    if gv not in ("", "not mentioned", None) and gs_n in PP.CONSTRAIN.get(dom, ()):
                        G[gs_n] = NT.canon(gv)
            win_start = max(0, len(ctx) - E7.CTX)
            window = ctx[win_start:]
            base_ctx = "\n".join(window)
            ctx_text = PRE + base_ctx + E7.QUERY_STEP
            qstep_char = len(PRE + base_ctx)

            ids, off, c_off, H = MK.prepare(ctx_text, qstep_char)
            qtxt, cap, _lg, lens = MK.generate(ids, H, [], max_new=E7.QUERY_TOKENS)
            qdom, qraw = CN.parse_query_v2(qtxt)
            use = {k: v for k, v in qraw.items() if k in PP.CONSTRAIN.get(dom, ())}
            dbtxt, names, _ = E7.db_block(db, qdom, qraw)
            rtext = PRE + base_ctx + E7.RESP_STEP.format(db=dbtxt)
            rids, roff, rc, rH = MK.prepare(rtext, len(PRE + base_ctx))
            stext, strunc, _l, _n = MK.generate(rids, rH, [], max_new=a.budget)
            try:
                parsed = nlu.predict(stext, context=[x.split(": ", 1)[-1] for x in ctx[-3:]])
            except Exception:
                parsed = []

            # ---- line/char geometry for maskable spans inside the visible window
            line_start = {}
            ch = 0
            for wi, ln in enumerate(window):
                line_start[win_start + wi] = ch
                ch += len(ln) + 1

            def locate(turn_j, value):
                """Char span of `value` in user turn j, in ctx_text coordinates, or None."""
                li = 2 * turn_j
                if li not in line_start:
                    return None
                m = find_mention(ctx[li], value)
                if not m:
                    return None
                s = len(PRE) + line_start[li] + m[0]
                return (s, s + (m[1] - m[0]), m[2], li)

            # ---- structural eligibility
            for slot, vnew in G.items():
                vold = prev_gold.get(slot)
                if not vold or vold == vnew or slot not in G:
                    continue
                uturns = [j for j in range(t + 1)]
                k_list = [j for j in uturns if find_mention(ctx[2 * j], vnew)]
                if not k_list:
                    continue
                k = max(k_list)
                j_list = [j for j in uturns if j < k and find_mention(ctx[2 * j], vold)]
                if not j_list:
                    continue
                j = max(j_list)
                st, cu = locate(j, vold), locate(k, vnew)
                if not st or not cu:
                    continue
                st_tok = MK.span_of(off, c_off, (st[0], st[1]))
                cu_tok = MK.span_of(off, c_off, (cu[0], cu[1]))
                if not st_tok or not cu_tok or set(st_tok) & set(cu_tok):
                    continue

                # matched controls, resolved on the SAME natural prefix
                unrel = None
                for s2, v2 in sorted(G.items()):
                    if s2 == slot:
                        continue
                    for jj in range(t, -1, -1):
                        cand = locate(jj, v2)
                        if cand:
                            ct = MK.span_of(off, c_off, (cand[0], cand[1]))
                            if ct and not (set(ct) & (set(st_tok) | set(cu_tok))):
                                unrel = {"span": [cand[0], cand[1]], "surface": cand[2],
                                         "slot": s2, "value": v2, "tok": ct}
                                break
                    if unrel:
                        break
                vals_surf = {x[2] for x in (st, cu) if x} | {str(v).lower() for v in G.values()}
                rand = None
                want_n, want_d = len(st_tok), H - max(st_tok)
                for jj in range(t + 1):
                    li = 2 * jj
                    if li not in line_start:
                        continue
                    for m in re.finditer(r"\b[a-z]{4,}\b", ctx[li].lower()):
                        w = m.group(0)
                        if w in vals_surf or w in SLOTNAMES:
                            continue
                        s0 = len(PRE) + line_start[li] + m.start()
                        ct = MK.span_of(off, c_off, (s0, s0 + len(w)))
                        if not ct or (set(ct) & (set(st_tok) | set(cu_tok))):
                            continue
                        sc = (abs(len(ct) - want_n), abs((H - max(ct)) - want_d))
                        if rand is None or sc < rand["score"]:
                            rand = {"span": [s0, s0 + len(w)], "surface": w, "tok": ct, "score": sc}
                if rand:
                    rand.pop("score")

                got = qraw.get(slot)
                events.append({
                    "event_id": f"{c['seed']}.t{t}.{slot}",
                    "seed": c["seed"], "t": t, "domain": dom, "slot": slot,
                    "v_old": vold, "v_new": vnew, "old_turn": j, "new_turn": k,
                    "gold": dict(G), "reqt": c["reqt"],
                    "ctx_text": ctx_text, "query_step_char": qstep_char, "H": H,
                    "n_prompt_tokens": int(ids.shape[1]),
                    "stale_span": [st[0], st[1]], "stale_surface": st[2], "stale_tok": st_tok,
                    "current_span": [cu[0], cu[1]], "current_surface": cu[2], "current_tok": cu_tok,
                    "unrelated": unrel, "random": rand,
                    "base_query_text": qtxt, "base_qdom": qdom, "base_qraw": dict(qraw),
                    "base_emitted": got,
                    "base_target_correct": int(bool(got) and NT.says(got, vnew)),
                    "base_stale_emitted": int(bool(got) and NT.says(got, vold)),
                    "base_slot_omitted": int(slot not in qraw),
                    "base_parse_ok": int(bool(qraw) and qdom is not None),
                    "base_domain_ok": int(qdom == dom),
                })
            prev_gold = dict(G)

            turns.append({"t": t, "user": utext, "system": stext, "gold": dict(G),
                          "query_text": qtxt, "qdom": qdom, "qraw": dict(qraw),
                          "db_names": sorted(names), "trunc": int(strunc), "qcap": int(cap),
                          "win_start": win_start})
            ev.add_sys_da(parsed); ctx.append(f"System: {stext}"); sys_act = parsed
            if usr.is_terminated():
                break
        try:
            succ = int(ev.task_success(ref2goal=True))
        except Exception:
            succ = 0
        return {"seed": c["seed"], "domain": dom, "info": c["info"], "reqt": c["reqt"],
                "success": succ, "turns_n": len(turns), "lines": ctx,
                "turns": turns, "events": events}

    res, t0 = [], time.time()
    nev = nstale = 0
    for n, c in enumerate(cands):
        g = rollout(c)
        nev += len(g["events"])
        nstale += sum(e["base_stale_emitted"] for e in g["events"])
        res.append(g)
        if (n + 1) % 10 == 0:
            print(f"  {n+1}/{len(cands)} goals, {nev} events, {nstale} stale-errors, "
                  f"{(time.time()-t0)/60:.1f} min", flush=True)

    meta = {"experiment": "P5 Stage 5A natural BASE discovery",
            "model": a.model, "ngoals": a.ngoals, "shard": a.shard, "nshard": a.nshard,
            "n_goals_run": len(res), "universe_hash": uhash, "start": a.start,
            "n_events": nev, "n_stale_errors": nstale,
            "loop": "v2_oracle BASE (no state block), CN.parse_query_v2, P4 explicit-4D kernel, empty mask",
            "query_step_sha256": hashlib.sha256(E7.QUERY_STEP.encode()).hexdigest(),
            "mask_sha256": hashlib.sha256((R / "scripts" / "phase4" / "p4_mask.py").read_bytes()).hexdigest(),
            "discover_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "canonicalizer_sha256": hashlib.sha256((R / "scripts" / "v2_canon.py").read_bytes()).hexdigest(),
            "wall_minutes": (time.time() - t0) / 60}
    tmp = out_f.with_suffix(".tmp")
    json.dump({"meta": meta, "goals": res}, open(tmp, "w"), indent=1)
    tmp.rename(out_f)
    print(f"P5DISC_WROTE {out_f}")
    print(f"P5DISC_DONE {a.model} shard{a.shard}of{a.nshard} goals={len(res)} events={nev} stale_errors={nstale}")


if __name__ == "__main__":
    main()
