#!/usr/bin/env python
"""Closed-loop MultiWOZ evaluation: every arm of Table 1 in one runner (Section 6.2, Appendix A.3).

Each arm starts from the same single-domain goals and shares the user simulator (ConvLab-3 agenda
policy with template NLG), the system-side NLU, the reference tracker, the database, the response
prompt and the evaluator. At every system decision the Base LM writes a draft query from the last
64 dialogue lines (search prompt v2, greedy, 40 new tokens). The arm decides which query is
executed; at most three matching entities are shown to the model, which writes the response
(224 new tokens). A dialogue has at most 30 turns.

  --arm base     the draft is executed unchanged
  --arm sac      State-Action Controller (lostmap.controller.Controller) with --tau-add/--tau-del;
                 SAC-C .90/.30, SAC-P .70/.50 (primary), SAC-B .50/.50; --no-protect switches the
                 evidence veto off (the ablation of Appendix E.1). Needs the model's slot-presence
                 probe and its calibration; reuses the hidden state of the draft, no extra call.
  --arm pdst     Prompted DST: one more greedy call (96 new tokens) asks the same LM for the state
                 as JSON; --fewshot 0, 5 or 10 prepends retrieved exemplars. The compiled state is
                 the executed query, also when it equals the draft or is empty.
  --arm t5dst    supervision-matched T5-DST (t5dst/train_t5dst_matched.py), one tracker call per
                 decision; the tracker's state is cut to the draft's domain and compiled.
  --arm oracle   Oracle Query: the reference state of the draft's domain is compiled. A privileged
                 reference, not a method: it keeps the model's domain and downstream policy.

Every arm keeps the domain parsed from the draft and executes the draft unchanged when that
domain is not hotel, restaurant or attraction.

--paraphrase cache|api rewrites each simulated user utterance before the agent sees it
(naturalized-language control, Section 6.4). `cache` uses only rewrites already stored in
results/section6/paraphrase/PARAPHRASE_CACHE.jsonl and stops at the first utterance without one.
`api` calls the external rewriting model and needs OPENAI_API_KEY; nothing calls it by default.

Goals: --split test1000 (held-out TEST1000) or dev500 (DEV500), both from
results/section6/MANIFEST_S6*.json; --shard i --nshard k takes every k-th goal; --smoke N keeps
the first N goals of the shard and writes under results/section6/smoke/ instead of runs/.

Output: results/section6/{runs|smoke}[_paraphrase]/{model}/{arm id}/{split}_shard{i}of{k}.json
with, per goal, the dialogue lines, task success and per search turn the draft, the executed query,
the reference constraints and the scores of both (scorer.py). An existing file is never overwritten.
meta.arm is the arm identifier of the paper's logs (BASE, the LSX__... names of SAC-C/P/B,
PROMPTED_DST_slots / _fewshot5 / _fewshot, SUPERVISED_DST_T5, ORACLE_QUERY); settings that are not
in Table 1 (another threshold, no protection, a paraphrased run) get their own identifier, so
`lostmap figures --from runs` never mixes them into the table. --save-states also stores the
decision-layer state of every search turn for the Base LM (selector attribution needs them; the
probe file must exist, it does not change what is executed).

usage: LIG_QUERY_PROMPT=v2 closed_loop.py --arm sac --model qwen7b --split test1000 [--smoke 2]
"""
import argparse, hashlib, json, os, random, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "breakpoint"))
import bp_common as C
import s53_run as S
import s6_run as X
import s6_resolve as RES

R = C.R; E7, PP, NT, CN = C.E7, C.PP, C.NT, C.CN
STATE_PROMPT = ("\n\n[STATE] Write the user's current state for the domain as one JSON object. "
                "Allowed keys: {slots}. Include key/slots and values. Output only the JSON object.")
STATE_TOKENS = 96
T5_DIR = Path(os.environ.get("LWAM_DATA", str(Path(__file__).resolve().parents[2] / "data"))) / "t5dst_TURNMATCHED"


def reference_state(dst, domain):
    """Reference constraints of one domain from the rule-based tracker. Evaluation and the oracle arm only."""
    out = {}
    for gd, sv in (dst.state["belief_state"] or {}).items():
        if gd != domain: continue
        for gs, gv in (sv or {}).items():
            k = gs.replace(" ", "")
            if gv not in ("", "not mentioned", None) and k in PP.CONSTRAIN.get(domain, ()): out[k] = NT.canon(gv)
    return out


def compile_fields(domain, fields, slots):
    return "domain: " + domain + "".join(f"; {k}: {fields[k]}" for k in slots if k in fields)


PAPER_SAC = {(90, 30): "LSX__R-CUE__D-30__V-HIST__P-EV", (70, 50): "LSX__R-CUE__A-70__D-50__V-HIST__P-EV",
             (50, 50): "LSX__R-CUE__A-50__D-50__V-HIST__P-EV"}                 # SAC-C, SAC-P, SAC-B
PAPER_PDST = {0: "PROMPTED_DST_slots", 5: "PROMPTED_DST_fewshot5", 10: "PROMPTED_DST_fewshot"}


def arm_id(a):
    """Identifier of the arm in the logs: the paper's name for the Table 1 settings, a descriptive one otherwise."""
    if a.arm == "sac":
        key = (round(a.tau_add * 100), round(a.tau_del * 100))
        name = PAPER_SAC.get(key) if a.protect else None
        name = name or f"SAC_add{key[0]:02d}_del{key[1]:02d}" + ("" if a.protect else "_noprotect")
    elif a.arm == "pdst":
        name = PAPER_PDST.get(a.fewshot, f"PROMPTED_DST_k{a.fewshot}")
    else:
        name = {"base": "BASE", "t5dst": "SUPERVISED_DST_T5", "oracle": "ORACLE_QUERY"}[a.arm]
    return name + ("__PARAPHRASE" if a.paraphrase != "off" else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["base", "sac", "pdst", "t5dst", "oracle"])
    ap.add_argument("--model", required=True, help="registry key of the checkpoint")
    ap.add_argument("--split", default="test1000", choices=["dev500", "test1000"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--tau-add", type=float, default=0.70); ap.add_argument("--tau-del", type=float, default=0.50)
    ap.add_argument("--no-protect", dest="protect", action="store_false", help="sac: switch the evidence veto on deletions off")
    ap.add_argument("--fewshot", type=int, default=0, help="pdst: number of retrieved exemplars")
    ap.add_argument("--paraphrase", default="off", choices=["off", "cache", "api"])
    ap.add_argument("--save-states", action="store_true", help="base: also store decision-layer states (needs the probe file)")
    ap.add_argument("--t5", default=str(T5_DIR), help="t5dst: training output directory (its SELECTION.json names the epoch) or one epoch directory")
    a = ap.parse_args()
    assert os.environ.get("LIG_QUERY_PROMPT") == "v2", "the closed loop uses search prompt v2: set LIG_QUERY_PROMPT=v2"
    if a.paraphrase != "off": assert a.arm in ("base", "sac"), "the naturalized-language control covers the Base LM and SAC only"
    label = arm_id(a); para_dir = "" if a.paraphrase == "off" else "_paraphrase"
    od = R / "results/section6" / (("smoke" if a.smoke else "runs") + para_dir) / a.model / label; od.mkdir(parents=True, exist_ok=True)
    stem = f"{a.split}_shard{a.shard}of{a.nshard}"
    if (od / f"{stem}.json").exists(): raise SystemExit(f"REFUSING_OVERWRITE {od / stem}.json")

    MAN = json.load(open(R / "results/section6/MANIFEST_S6.json"))
    if a.split == "test1000":                                # held-out test goals: never used for any selection
        seeds = MAN["s6test"]; assert hashlib.sha256(json.dumps(seeds).encode()).hexdigest() == MAN["hash"]["s6test"]; man_hash = MAN["hash"]["s6test"]
    else:
        DEV = json.load(open(R / "results/section6/MANIFEST_S6_DEV500.json")); seeds = DEV["dev500"]
        assert hashlib.sha256(json.dumps(seeds).encode()).hexdigest() == DEV["hash"]; man_hash = DEV["hash"]
    U = {c["seed"]: c for c in json.load(open(R / MAN["meta"]["universe_file"]))["goals"]}
    seeds = seeds[a.shard::a.nshard]
    if a.smoke: seeds = seeds[:a.smoke]

    from convlab.policy.rule.multiwoz.policy_agenda_multiwoz import UserPolicyAgendaMultiWoz
    from convlab.nlg.template.multiwoz import TemplateNLG
    from convlab.evaluator.multiwoz_eval import MultiWozEvaluator
    from convlab.dst.rule.multiwoz import RuleDST
    E7.PF.install_nlu_shim()
    from convlab.nlu.jointBERT.unified_datasets import BERTNLU
    nlu = BERTNLU(mode="sys", config_file="multiwoz21_sys_context3.json", model_file=E7.PF.NLU_URL)
    usr = UserPolicyAgendaMultiWoz(); nlg = TemplateNLG(is_user=True)
    M = C.Model(a.model); MK, B = M.MK, M.B; db = PP.load_db(); VOC = C.value_vocab()

    gate = controller = retriever = exemplar_block = t5 = t5tok = para = None
    if a.arm == "base" and a.save_states:
        gate = X.Gate(a.model)                               # only to read the decision layer; the draft is executed unchanged
    if a.arm == "sac":
        from lostmap.controller import Controller            # the one definition of the controller
        from lostmap.query import Database
        gate = X.Gate(a.model)                               # slot-presence probe + Platt map at the decision layer
        controller = Controller(a.tau_add, a.tau_del, db=Database(PP.DBD), protect=a.protect)
    if a.arm == "pdst" and a.fewshot > 0:
        from pdst_fewshot import FewShotRetriever, exemplar_block
        retriever = FewShotRetriever()
    if a.arm == "t5dst":
        if (Path(a.t5) / "SELECTION.json").exists():                       # the epoch chosen on validation joint-goal accuracy
            a.t5 = str(Path(a.t5) / f"epoch{json.load(open(Path(a.t5) / 'SELECTION.json'))['selected_epoch']}")
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        t5tok = AutoTokenizer.from_pretrained(a.t5); t5tok.truncation_side = "left"
        t5 = AutoModelForSeq2SeqLM.from_pretrained(a.t5).to("cuda").eval()
    if a.paraphrase != "off":
        from paraphrase_nlg import Paraphraser
        para = Paraphraser(enabled=True, allow_api=(a.paraphrase == "api"))

    t0 = time.time(); goals_out, states = [], []; inv = {"history_lines_ok": 0, "history_lines_bad": 0}
    for gi, sd in enumerate(seeds):
        dom = U[sd]["domain"]
        random.seed(sd); np.random.seed(sd)
        usr.init_session(); goal = usr.get_goal(); EV = MultiWozEvaluator(); EV.add_goal(goal)
        dst = RuleDST(); dst.init_session()
        ctx, sys_act, turns = [], [], []
        cost = {"calls": 0, "prefill_tokens": 0, "gen_tokens": 0, "seconds": 0.0}
        prior_vals = defaultdict(set)
        for t in range(E7.MAX_TURNS):
            ua = usr.predict(sys_act); utext = nlg.generate(ua) if ua else ""
            if para is not None and utext: utext = para(utext, ua)           # surface form only; the act is untouched
            EV.add_usr_da(ua); dst.update(ua); ctx.append(f"User: {utext}")
            ptxt, qc = M.prompt(ctx)
            hs, q = M.pre_and_action(ptxt, qc)                               # decision-site states, greedy draft
            qdom, qraw = CN.parse_query_v2(q); qraw = qraw or {}
            tc = time.time(); exe = q; log = {"arm": label, "abstain": None}
            valid = qdom in C.DOMS
            gt = gate(hs, qdom, qraw) if (valid and gate is not None) else None
            E = [s for s in PP.CONSTRAIN.get(qdom, ()) if s in C.SLOTS] if valid else []
            win = ctx[-E7.CTX:]
            if a.arm != "base" and not valid:
                log["abstain"] = "invalid_native_domain"
            elif a.arm == "sac":
                e = controller.edit(q, ctx, gt["S_post"]); exe = e.executed
                log.update(selected_add=e.added, selected_delete=e.deleted, deletion_vetoed=e.vetoed, replaced=e.replaced,
                           field_source=e.sources, accepted=int(e.abstained is None), changed=int(e.changed), abstain=e.abstained)
            elif a.arm == "oracle":
                ob = reference_state(dst, qdom); fields = {k: ob[k] for k in E if k in ob}
                text = compile_fields(qdom, fields, E); ok = CN.parse_query_v2(text) == (qdom, fields)
                log.update(oracle=True, accepted=int(ok), candidate_text=text)
                if ok and CN.parse_query_v2(text) != (qdom, qraw): exe = text
            elif a.arm == "pdst":
                fields, why, vals = {}, {}, {}
                txt = C.PRE + "\n".join(win) + STATE_PROMPT.format(slots=", ".join(E)); pre = "{"
                if retriever is not None:
                    users = [l for l in win if l.startswith("User: ")]; systems = [l for l in win if l.startswith("System: ")]
                    qv = retriever.query_vec(systems[-1][8:] if systems else "", users[-1][6:] if users else "")
                    txt = exemplar_block(retriever.topk(qv, qdom, k=a.fewshot), qdom) + txt
                ids = B.encode(txt, pre)[0]
                cont, _c, _l, _x = MK.generate(ids, ids.shape[1], [], max_new=STATE_TOKENS)
                cost["calls"] += 1; cost["prefill_tokens"] += int(ids.shape[1]); cost["gen_tokens"] += len(B.tok.encode(cont, add_special_tokens=False))
                raw = RES.parse_state(pre + cont, qdom, E); log["lm_output"] = (pre + cont)[:240]
                if raw is None: log["state_error"] = "unparsable_lm_output"; keys = []
                else:
                    keys = [s for s in E if s in raw]
                    for s_ in keys:
                        v = raw[s_]; vals[s_] = v
                        if v is not None and X.legal(qdom, s_, v, VOC, db): fields[s_] = v; why[s_] = "lm_value"
                        else: why[s_] = "illegal_drop"                       # never borrow the draft's value
                text = compile_fields(qdom, fields, E); ok = CN.parse_query_v2(text) == (qdom, fields)
                log.update(selected_keys=keys, values=vals, field_source=why, accepted=int(ok), candidate_text=text,
                           generation_failures=[k for k, w in why.items() if w == "illegal_drop"])
                if ok: exe = text                                            # the compiled state is the query, even if empty
                else: log["state_error"] = log.get("state_error") or "compile_reparse_failed"
            elif a.arm == "t5dst":
                seq = "\n".join(l.replace("User: ", "user: ", 1).replace("System: ", "system: ", 1) for l in win)
                t5t0 = time.time()
                enc = t5tok(seq, max_length=512, truncation=True, return_tensors="pt").to("cuda")
                with M.t.no_grad(): out_ids = t5.generate(**enc, max_length=64, num_beams=1)
                raw = t5tok.decode(out_ids[0], skip_special_tokens=True).strip()
                cost["seconds"] += time.time() - t5t0; log["t5_raw"] = raw; log["t5_calls"] = 1
                state = {}
                if raw != "none":
                    for seg in raw.split(" | "):
                        pd_, pk_ = CN.parse_query_v2(seg)
                        if pd_: state[pd_] = pk_ or {}
                pred = state.get(qdom) or {}; fields, why = {}, {}                # only the draft's domain is kept
                for s_ in E:
                    v = pred.get(s_)
                    if v is None: continue
                    if str(v).strip().lower() in ("dontcare", "do nt care"): why[s_] = "t5:dontcare_omit"; continue
                    if X.legal(qdom, s_, v, VOC, db): fields[s_] = v; why[s_] = "t5"
                    else: why[s_] = "t5:illegal_omit"                         # no fallback to the draft
                text = compile_fields(qdom, fields, E); ok = CN.parse_query_v2(text) == (qdom, fields)
                log.update(selected_keys=sorted(fields), values=dict(pred), field_source=why, accepted=int(ok), candidate_text=text)
                if ok: exe = text
                else: log["abstain"] = "compile_reparse_failed"
            cost["seconds"] += time.time() - tc
            edom, eraw = CN.parse_query_v2(exe)
            dbtxt, names, _u = E7.db_block(db, edom, eraw); name_match = E7.LAST_NAME_MATCH
            base_ctx = "\n".join(win)
            rtext = C.PRE + base_ctx + E7.RESP_STEP.format(db=dbtxt)
            rids, _ro, _rc, rH = MK.prepare(rtext, len(C.PRE + base_ctx))
            stext, _tr, _l2, _n2 = MK.generate(rids, rH, [], max_new=X.BUDGET)
            Gt = reference_state(dst, dom)                                    # evaluation only (goal domain)
            ev = {"native": S.score(q, dom, Gt, db), "executed": S.score(exe, dom, Gt, db)}
            if gate is not None: states.append(hs[gate.L])
            turns.append({"t": t, "user": utext, "query_text": q, "qdom": qdom, "qraw": qraw, "gate": gt, "control": log,
                          "executed_text": exe, "executed_qdom": edom, "executed_qraw": eraw, "db_names": sorted(names), "name_match": name_match,
                          "system": stext, "gold": Gt, "prior_vals": {k: sorted(v) for k, v in prior_vals.items()}, "eval": ev,
                          "act_index": (len(states) - 1) if gate is not None else None})
            try: parsed = nlu.predict(stext, context=[x.split(": ", 1)[-1] for x in ctx[-3:]])
            except Exception: parsed = []
            EV.add_sys_da(parsed); ctx.append(f"System: {stext}"); sys_act = parsed
            for k_, v_ in Gt.items(): prior_vals[k_].add(NT.canon(str(v_)))
            if usr.is_terminated(): break
        good = all(ln.startswith("User: ") if i % 2 == 0 else ln.startswith("System: ") for i, ln in enumerate(ctx)) and \
               all(ctx[2 * x["t"]] == f"User: {x['user']}" and ctx[2 * x["t"] + 1] == f"System: {x['system']}" for x in turns)
        inv["history_lines_ok" if good else "history_lines_bad"] += 1
        try: succ = int(EV.task_success(ref2goal=True))
        except Exception: succ = 0
        try: inf = EV.inform_F1(ref2goal=True, aggregate=True)
        except Exception: inf = (None, None, None)
        try: match = float(EV.final_goal_analyze())
        except Exception: match = None
        goals_out.append({"seed": sd, "domain": dom, "lines": ctx, "success": succ, "inform_precision": inf[0], "inform_recall": inf[1],
                          "inform_f1": inf[2], "entity_match": match, "turns_n": len(turns), "terminated": int(usr.is_terminated()), "cost": cost, "turns": turns})
        print(f"  {gi+1}/{len(seeds)} goals, {sum(len(x['turns']) for x in goals_out)} turns, {(time.time()-t0)/60:.1f} min", flush=True)

    if gate is not None:                                                      # decision-layer states of every search turn (float16)
        np.save(str(od / f"{stem}.states.npy"), np.stack(states).astype(np.float16) if states else np.zeros((0,), np.float16))
    meta = {"model": a.model, "arm": label, "method": a.arm, "split": a.split, "shard": a.shard, "nshard": a.nshard, "smoke": a.smoke, "manifest_hash": man_hash,
            "tau_add": a.tau_add if a.arm == "sac" else None, "tau_del": a.tau_del if a.arm == "sac" else None, "protect": a.protect if a.arm == "sac" else None,
            "fewshot": a.fewshot if a.arm == "pdst" else None, "t5_checkpoint": "/".join(Path(a.t5).parts[-2:]) if a.arm == "t5dst" else None, "paraphrase": (para.counts if para else None), "paraphrase_mode": a.paraphrase,
            "gate": gate.provenance if gate is not None else None, "n_goals": len(goals_out), "n_search_turns": sum(len(g["turns"]) for g in goals_out),
            "invariants": inv, "status": "COMPLETE", "query_prompt_version": E7.QUERY_PROMPT_VERSION,
            "weight_devices": sorted({str(p_.device) for p_ in M.lm.parameters()}), "wall_minutes": (time.time() - t0) / 60,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0))}
    tmp = od / f"{stem}.json.tmp"; tmp.write_text(json.dumps({"meta": meta, "goals": goals_out})); tmp.rename(od / f"{stem}.json")
    print(f"CLOSED_LOOP_DONE {label} {a.model} {stem} goals={len(goals_out)} turns={meta['n_search_turns']} inv {inv}")


if __name__ == "__main__":
    main()
