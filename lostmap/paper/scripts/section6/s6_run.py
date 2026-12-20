#!/usr/bin/env python
"""Section 6 Experiment 1: non-oracle structural gate viability (local, single-turn FORCE_SLOT evaluation).

BASE    the corrected-v2 closed-loop BASE dialogue, unchanged (same engine/prompt/decoding/simulator/NLU/evaluator
        as sb_e2e.py BASE and s53cl_run.py; response budget 224; canonical v2 DB lookup). The dialogue ALWAYS
        continues with the NATIVE query's DB result; nothing computed below can reach the trajectory.
Per SEARCH turn, AFTER the native query is generated:
  gate    gate(hs, qdom, qraw) sees ONLY the SEARCH-PRE activation and the native parse. Frozen Section 5.2 S probe
          (probes/<m>.npz, decision layer + Platt map from CALIBRATION_<m>.json; no refit). Executable slots =
          CONSTRAIN[native qdom] (& probe slots); absent = not in the native parsed constraints (the frozen parser
          already drops null values). s* = argmax_{absent} S_post; S(s*) recorded. No gold, no value competence, no
          profile, no error label.  Thresholds are applied OFFLINE (the candidate does not depend on tau), so FORCE is
          run for s* on every turn that has a candidate.
  FORCE   the corrected Section 5.3 operator unchanged: native body (cut after the last query line, parse asserted
          unchanged) + "; {s*}:" (or the model's own empty key); the LM writes the value (12 tokens, cut at ';' /
          newline). Only the predicted key is supplied.
  guard   (no gold) accept iff: parses; same domain as native; s* present with a non-null value that is LEGAL for
          (domain, s*) (canonical DB value vocabulary; `name` via the frozen v2 canonical name map); every native
          parsed constraint present with the same value; no slot other than s* added. Else fall back to native.
  eval    (gold used ONLY here, for scoring) exact / DB-equivalence of native, raw FORCE and guarded query vs the
          query-eligible gold state; retrospective value margins (5.2 candidate set, final layer) for omitted gold
          slots so 5.2 profiles can be assigned offline (never read by the gate).
Stored: goal lines + outcome; per turn: history index, native text/parse/DB, gold, prior values, gate scores, FORCE
raw + guarded outputs; SEARCH-PRE activations (all layers, fp16) in the data root.
usage: LIG_QUERY_PROMPT=v2 s6_run.py --model qwen7b --split s6dev --shard i --nshard k
       LIG_QUERY_PROMPT=v2 s6_run.py --model qwen7b --validate 12 --shard i --nshard k   (BASE reproduction vs stored v2 test500)
"""
import argparse, glob, hashlib, json, random, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / "breakpoint"))
import bp_common as C
import bp_analyze as A
import s53_run as S

R = C.R; E7, PP, NT, CN = C.E7, C.PP, C.NT, C.CN
OUT = R / "results/section6/runs"; ACT = C.DATA.parent / "section6" / "activations"
BUDGET = 224
NULLV = set(C.CN.NULLV) if hasattr(C.CN, "NULLV") else {"any", "none", "n/a", "unknown", "not specified", "not mentioned", "unspecified"}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Gate:
    """Frozen 5.2 structural readout. Inputs: SEARCH-PRE activation + native parse. Nothing else."""
    def __init__(self, m):
        from lostmap.probes import check_probe_file      # never apply one model's probe to another
        check_probe_file(C.DATA / "probes" / f"{m}.npz", m)
        z = np.load(C.DATA / "probes" / f"{m}.npz"); cal = json.load(open(A.OUT / f"CALIBRATION_{m}.json"))
        self.L = cal["S"]["layer"]; self.platt = cal["S"]["platt"]
        self.MU, self.SD, self.W, self.B = z["MU"][self.L], z["SD"][self.L], z["W_S"][self.L], z["B_S"][self.L]
        self.provenance = {"probe_npz_sha256": sha(C.DATA / "probes" / f"{m}.npz"), "calibration_sha256": sha(A.OUT / f"CALIBRATION_{m}.json"),
                           "decision_layer": self.L, "platt": self.platt}

    def __call__(self, hs, qdom, qraw):
        x = (hs[self.L].astype(np.float32) - self.MU) / self.SD
        raw = 1 / (1 + np.exp(-(x @ self.W + self.B)))
        if qdom not in C.DOMS: return {"executable": [], "S_post": {}, "cand": None, "S_cand": None, "n_absent": 0}
        exe = [s for s in PP.CONSTRAIN.get(qdom, ()) if s in C.SLOTS]
        post = {s: float(A.post(raw[C.SLOTS.index(s)], self.platt)) for s in exe}
        absent = [s for s in exe if s not in (qraw or {})]
        cand = max(absent, key=lambda s: (post[s], -exe.index(s))) if absent else None
        return {"executable": exe, "S_post": post, "cand": cand, "S_cand": post[cand] if cand else None, "n_absent": len(absent)}


def legal(dom, slot, v, VOC, db):
    if v is None or str(v).strip() == "" or str(v).strip().lower() in NULLV: return False
    if slot == "name": return E7._canon_name(v) in E7._name_map(db, dom) or NT.canon(str(v)) in VOC.get((dom, slot), [])
    return NT.canon(str(v)) in VOC.get((dom, slot), [])


def guard(nq, fq, slot, VOC, db):
    """(accepted, reasons). nq/fq = (qdom, qraw) of native / forced. No gold."""
    (nd, nr), (fd, fr) = nq, fq; nr, fr = nr or {}, fr or {}; why = []
    if fd is None: why.append("forced_parse_failed")
    if fd != nd: why.append("domain_changed")
    if slot not in fr: why.append("slot_absent_or_null")
    elif not legal(nd, slot, fr[slot], VOC, db): why.append("value_not_legal")
    if any(k not in fr or fr[k] != v for k, v in nr.items()): why.append("native_constraint_changed")
    if set(fr) - set(nr) - {slot}: why.append("new_unrelated_slot")
    return (not why), why


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--split", default="s6dev", choices=["s6dev"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--validate", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    MAN = json.load(open(R / "results/section6/MANIFEST_S6.json"))
    if a.validate:
        stored = {g["seed"]: g for f in sorted(glob.glob(str(R / f"results/source_binding_v2/e2e/{a.model}/test500/BASE_a0_b0_shard*of8.json")))
                  for g in json.load(open(f))["goals"]}
        seeds = sorted(stored)[:a.validate][a.shard::a.nshard]; dom_of = {s: stored[s]["domain"] for s in seeds}
        tag, mhash = "validate_test500_base", hashlib.sha256(json.dumps(sorted(stored)[:a.validate]).encode()).hexdigest()
    else:
        U = {c["seed"]: c for c in json.load(open(R / MAN["meta"]["universe_file"]))["goals"]}
        allseeds = MAN[a.split]; assert hashlib.sha256(json.dumps(allseeds).encode()).hexdigest() == MAN["hash"][a.split]
        S5 = json.load(open(R / "results/source_binding_v2/MANIFESTS.json")); assert not set(allseeds) & set(S5["test500"])
        seeds = allseeds[a.shard::a.nshard]; dom_of = {s: U[s]["domain"] for s in seeds}; tag, mhash = a.split, MAN["hash"][a.split]
    if a.smoke: seeds = seeds[:a.smoke]
    base_o, base_a = (OUT.parent / "smoke", ACT.parent / "smoke_activations") if a.smoke else (OUT, ACT)
    od = base_o / a.model; od.mkdir(parents=True, exist_ok=True); ad = base_a / a.model; ad.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}_shard{a.shard}of{a.nshard}"
    if (od / f"{stem}.json").exists(): raise SystemExit(f"REFUSING_OVERWRITE {od / stem}.json")
    from convlab.policy.rule.multiwoz.policy_agenda_multiwoz import UserPolicyAgendaMultiWoz
    from convlab.nlg.template.multiwoz import TemplateNLG
    from convlab.evaluator.multiwoz_eval import MultiWozEvaluator
    from convlab.dst.rule.multiwoz import RuleDST
    E7.PF.install_nlu_shim()
    from convlab.nlu.jointBERT.unified_datasets import BERTNLU
    nlu = BERTNLU(mode="sys", config_file="multiwoz21_sys_context3.json", model_file=E7.PF.NLU_URL)
    usr = UserPolicyAgendaMultiWoz(); nlg = TemplateNLG(is_user=True)
    M = C.Model(a.model); MK, B = M.MK, M.B; db = PP.load_db(); VOC = C.value_vocab(); gate = Gate(a.model)
    t0 = time.time(); goals_out, Hs = [], []
    chk = {"determinism_first_turn": None, "turn_query_match": 0, "turn_system_match": 0, "turns_compared": 0, "goal_success_match": 0, "goals_compared": 0}
    for gi, sd in enumerate(seeds):
        dom = dom_of[sd]
        random.seed(sd); np.random.seed(sd)
        usr.init_session(); goal = usr.get_goal(); EV = MultiWozEvaluator(); EV.add_goal(goal)
        dst = RuleDST(); dst.init_session()
        ctx, sys_act, turns = [], [], []
        from collections import defaultdict as _dd
        prior_vals = _dd(set)
        for t in range(E7.MAX_TURNS):
            ua = usr.predict(sys_act); utext = nlg.generate(ua) if ua else ""
            EV.add_usr_da(ua); dst.update(ua); ctx.append(f"User: {utext}")
            # ---------------- native SEARCH (BASE)
            ptxt, qc = M.prompt(ctx)
            hs, q = M.pre_and_action(ptxt, qc)
            if chk["determinism_first_turn"] is None:
                ids_, _o, _c, H_ = MK.prepare(ptxt, qc); q2, _a, _b, _d = MK.generate(ids_, H_, [], max_new=E7.QUERY_TOKENS)
                chk["determinism_first_turn"] = int(q2 == q)
            qdom, qraw = CN.parse_query_v2(q)
            dbtxt, names, _u = E7.db_block(db, qdom, qraw); name_match = E7.LAST_NAME_MATCH
            # ---------------- gate (activation + native parse only)
            gt = gate(hs, qdom, qraw)
            # ---------------- FORCE_SLOT for the candidate (predicted key only)
            fo = None
            if gt["cand"]:
                s_ = gt["cand"]; nb_ = S.native_body(q)
                if CN.parse_query_v2(nb_) != (qdom, qraw):
                    fo = {"status": "scaffold_changes_native_parse"}
                else:
                    _k, _p = S.key_pattern(s_)
                    scaf = nb_ if re.search(r"(?i)(^|;|\n)\s*(" + "|".join(re.escape(k) for k in _k) + r")\s*[:=]$", nb_) else nb_ + f"; {s_}:"
                    assert scaf.startswith(nb_) and scaf[len(nb_):] in ("", f"; {s_}:")
                    sids = B.encode(ptxt, scaf)[0]
                    cont, _c, _l, _x = MK.generate(sids, sids.shape[1], [], max_new=12)
                    val = cont.split(";")[0].split("\n")[0].strip(); fq = scaf + " " + val
                    fd, fr = CN.parse_query_v2(fq)
                    ok, why = guard((qdom, qraw), (fd, fr), s_, VOC, db)
                    fo = {"status": "ran", "slot": s_, "scaffold": scaf, "value": val, "text": fq, "qdom": fd, "qraw": fr,
                          "accepted": int(ok), "guard_reasons": why}
            # ---------------- response from the NATIVE DB result (BASE trajectory)
            base_ctx = "\n".join(ctx[-E7.CTX:])
            rtext = C.PRE + base_ctx + E7.RESP_STEP.format(db=dbtxt)
            rids, _ro, _rc, rH = MK.prepare(rtext, len(C.PRE + base_ctx))
            stext, _tr, _l2, _n2 = MK.generate(rids, rH, [], max_new=BUDGET)
            # ---------------- evaluation only (gold enters here, after every decision above)
            Gt = {}
            for gd, sv in (dst.state["belief_state"] or {}).items():
                if gd != dom: continue
                for gs, gv in (sv or {}).items():
                    gs_n = gs.replace(" ", "")
                    if gv not in ("", "not mentioned", None) and gs_n in PP.CONSTRAIN.get(dom, ()): Gt[gs_n] = NT.canon(gv)
            ev = {"native": S.score(q, dom, Gt, db)}
            if fo and fo["status"] == "ran":
                ev["forced_raw"] = S.score(fo["text"], dom, Gt, db)
                ev["guarded"] = ev["forced_raw"] if fo["accepted"] else ev["native"]
            retro = {}
            exn = ev["native"]["exec"]
            if qdom == dom:
                for s_ in sorted(k for k in Gt if k not in exn):
                    cur = Gt[s_]; olds = sorted(prior_vals.get(s_, set()) - {cur})
                    cands = [cur] + olds
                    cands += [v for v in M.first_token_rank(ptxt, dom, s_, VOC.get((dom, s_), []), k=5) if v not in cands]
                    lp = M.value_margins(ptxt, dom, s_, cands)
                    retro[s_] = {"current": cur, "olds": olds, "lp_final": {v: float(x[-1]) for v, x in lp.items()}}
            Hs.append(hs)
            turns.append({"t": t, "n_ctx_lines": len(ctx), "user": utext, "query_text": q, "qdom": qdom, "qraw": qraw,
                          "db_names": sorted(names), "name_match": name_match, "system": stext, "gold": Gt,
                          "prior_vals": {k: sorted(v) for k, v in prior_vals.items()}, "gate": gt, "force": fo, "eval": ev,
                          "retro_margins_eval_only": retro, "act_index": len(Hs) - 1})
            try: parsed = nlu.predict(stext, context=[x.split(": ", 1)[-1] for x in ctx[-3:]])
            except Exception: parsed = []
            EV.add_sys_da(parsed); ctx.append(f"System: {stext}"); sys_act = parsed
            for _k, _v in Gt.items(): prior_vals[_k].add(NT.canon(str(_v)))
            if usr.is_terminated(): break
        try: succ = int(EV.task_success(ref2goal=True))
        except Exception: succ = 0
        try: inf = EV.inform_F1(ref2goal=True, aggregate=True)
        except Exception: inf = (None, None, None)
        try: match = float(EV.final_goal_analyze())
        except Exception: match = None
        g_ = {"seed": sd, "domain": dom, "lines": ctx, "success": succ, "inform_recall": inf[1], "inform_f1": inf[2], "entity_match": match,
              "turns_n": len(turns), "terminated": int(usr.is_terminated()), "turns": turns}
        if a.validate:
            st = stored[sd]; chk["goals_compared"] += 1; chk["goal_success_match"] += int(st["success"] == succ)
            for x, y in zip(turns, st["turns"]):
                chk["turns_compared"] += 1; chk["turn_query_match"] += int(x["query_text"] == y["query_text"]); chk["turn_system_match"] += int(x["system"] == y["system"])
            chk["turns_compared"] += abs(len(turns) - len(st["turns"]))
        goals_out.append(g_)
        print(f"  {gi+1}/{len(seeds)} goals, {sum(len(x['turns']) for x in goals_out)} turns, {(time.time()-t0)/60:.1f} min, chk {chk}", flush=True)
    np.save(str(ad / f"{stem}.npy"), np.stack(Hs).astype(np.float16) if Hs else np.zeros((0,), np.float16))
    ph = hashlib.sha256()
    for p in (R / "scripts/v2_e7c_closedloop.py", R / "scripts/v2_canon.py", Path(C.__file__), Path(S.__file__), Path(__file__)): ph.update(Path(p).read_bytes())
    meta = {"model": a.model, "split": tag, "manifest_hash": mhash, "shard": a.shard, "nshard": a.nshard, "n_goals": len(goals_out),
            "n_search_turns": sum(len(g["turns"]) for g in goals_out), "native_checks": chk, "status": "COMPLETE",
            "query_prompt_version": E7.QUERY_PROMPT_VERSION, "query_step_sha256": hashlib.sha256(E7.QUERY_STEP.encode()).hexdigest(),
            "protocol_hash": ph.hexdigest(), "script_sha256": sha(__file__), "common_sha256": sha(C.__file__), "s53_run_sha256": sha(S.__file__),
            "gate": gate.provenance, "activations": str(ad / f"{stem}.npy"), "response_budget": BUDGET, "wall_minutes": (time.time() - t0) / 60}
    tmp = od / f"{stem}.json.tmp"; tmp.write_text(json.dumps({"meta": meta, "goals": goals_out})); tmp.rename(od / f"{stem}.json")
    print(f"S6_DONE {a.model} {stem} goals={len(goals_out)} turns={meta['n_search_turns']} chk {chk}")


if __name__ == "__main__":
    main()
