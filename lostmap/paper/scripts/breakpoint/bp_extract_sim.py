#!/usr/bin/env python
"""Section 5.2: simulator SEARCH decisions from the v2 BASE trajectories (test500 = analysis; dev = calibration).

Per stored SEARCH turn:
  1. REPLAY the ConvLab simulator deterministically on the stored trajectory (same seed; the NLU is run on the
     stored system text exactly as sb_e2e.py did) and ASSERT every replayed user utterance equals the stored one.
     This yields the revealed request state (DST request_state) that the BASE logs do not store.
  2. Rebuild the exact v2 SEARCH prompt, capture SEARCH-PRE at every layer, regenerate the native query and ASSERT
     it equals the stored BASE query (reproduction gate; mismatches are counted and the turn is dropped).
  3. For every relevant slot (gold-active or emitted, CONSTRAIN of the goal domain) with a gold value: per-layer
     value-resolution margins over candidates {current, superseded values, emitted value, top-5 first-token
     values of the slot's DB vocabulary}. Extra (emitted, not gold) slots get no margin (no current value).
No probe is fitted here; nothing is tuned on these turns.
usage: LIG_QUERY_PROMPT=v2 bp_extract_sim.py --model qwen7b --split test500|dev --shard i --nshard k
"""
import argparse, glob, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import bp_common as C


ABBR = {"addr": "address", "post": "postcode", "fee": "entrancefee", "price": "pricerange", "ref": "ref",
        "phone": "phone", "area": "area", "type": "type", "stars": "stars", "internet": "internet",
        "parking": "parking", "food": "food", "name": "name", "entrancefee": "entrancefee", "address": "address",
        "postcode": "postcode", "pricerange": "pricerange"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--split", required=True, choices=["test500", "dev"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    od = C.DATA / ("smoke" if a.limit else "sim") / a.model; od.mkdir(parents=True, exist_ok=True)
    stem = od / f"sim_{a.split}_shard{a.shard}of{a.nshard}"
    if Path(str(stem) + ".json").exists(): raise SystemExit(f"REFUSING_OVERWRITE {stem}")
    fs = sorted(glob.glob(str(C.R / f"results/source_binding_v2/e2e/{a.model}/{a.split}/BASE_a0_b0_shard*of*.json")))
    assert fs, "no v2 BASE trajectories"
    goals = []
    for f in fs:
        d = json.load(open(f)); m = d["meta"]
        assert m["query_prompt_version"] == "v2" and m["name_lookup"] == "canonical" and m["arm"] == "BASE"
        goals += d["goals"]
    goals = sorted(goals, key=lambda g: g["seed"])
    if a.limit: goals = goals[:a.limit]
    goals = goals[a.shard::a.nshard]

    from convlab.policy.rule.multiwoz.policy_agenda_multiwoz import UserPolicyAgendaMultiWoz
    from convlab.nlg.template.multiwoz import TemplateNLG
    from convlab.dst.rule.multiwoz import RuleDST
    C.E7.PF.install_nlu_shim()
    from convlab.nlu.jointBERT.unified_datasets import BERTNLU
    nlu = BERTNLU(mode="sys", config_file="multiwoz21_sys_context3.json", model_file=C.E7.PF.NLU_URL)
    usr = UserPolicyAgendaMultiWoz(); nlg = TemplateNLG(is_user=True)
    M = C.Model(a.model); VOC = C.value_vocab()
    H, rows, gate, t0 = [], [], {"replay_mismatch": 0, "repro_mismatch": 0, "ok": 0}, time.time()
    for n, g in enumerate(goals):
        random.seed(g["seed"]); np.random.seed(g["seed"])
        usr.init_session(); usr.get_goal(); dst = RuleDST(); dst.init_session()
        dom, ctx, sys_act, broke = g["domain"], [], [], False
        for tr in g["turns"]:
            ua = usr.predict(sys_act); utext = nlg.generate(ua) if ua else ""
            if utext != tr["user"]:
                gate["replay_mismatch"] += 1; broke = True; break
            dst.update(ua); ctx.append(f"User: {utext}")
            # requests made IN THIS user turn (same meaning as recorded MultiWOZ `requested_slots`);
            # the DST's outstanding request_state is kept separately for reference
            req = sorted({ABBR.get(str(a[2]).lower().replace(" ", ""), str(a[2]).lower().replace(" ", ""))
                          for a in (ua or []) if str(a[0]).lower() == "request" and str(a[1]).lower() == dom})
            req_state = sorted({C.norm_req(k) for k in ((dst.state.get("request_state") or {}).get(dom) or {})})
            ptxt, qc = M.prompt(ctx)
            hs, q = M.pre_and_action(ptxt, qc)
            try:
                sys_act = nlu.predict(tr["system"], context=[x.split(": ", 1)[-1] for x in ctx[-3:]])
            except Exception:
                sys_act = []
            ctx.append(f"System: {tr['system']}")
            if q != tr["query_text"]:
                gate["repro_mismatch"] += 1; continue
            gate["ok"] += 1
            G = tr["gold"]; qraw = tr["qraw"] or {}
            emitted = {k: C.NT.canon(str(v)) for k, v in qraw.items() if k in C.PP.CONSTRAIN.get(dom, ())}
            prior = {k: set(v) for k, v in tr["prior_vals"].items()}
            margins = {}
            for s in sorted(set(G) | set(emitted)):
                if s not in G: continue
                cur = G[s]; olds = sorted(prior.get(s, set()) - {cur})
                cands = [cur] + olds + ([emitted[s]] if s in emitted and emitted[s] not in [cur] + olds else [])
                cands += [v for v in M.first_token_rank(ptxt, dom, s, VOC.get((dom, s), []), k=5) if v not in cands]
                lp = M.value_margins(ptxt, dom, s, cands)
                margins[s] = {"current": cur, "olds": olds, "emitted": emitted.get(s), "lp": lp}
            H.append(hs)
            rows.append({"seed": g["seed"], "t": tr["t"], "dom": dom, "gold": G, "req": req, "req_state": req_state,
                         "prior_vals": tr["prior_vals"],
                         "query_text": q, "qdom": tr["qdom"], "emitted": sorted(emitted), "emitted_vals": emitted,
                         "db_equiv": tr["db_equiv"], "query_exact": tr["query_exact"], "success": g["success"],
                         "margins": margins})
        if (n + 1) % 5 == 0:
            print(f"  {n+1}/{len(goals)} goals, {(time.time()-t0)/60:.1f} min, gate {gate}", flush=True)
    np.save(str(stem) + ".npy", np.stack(H) if H else np.zeros((0,)))
    json.dump({"meta": {"model": a.model, "split": a.split, "shard": a.shard, "nshard": a.nshard, "limit": a.limit,
                        "gate": gate, "n": len(rows), "query_prompt_version": C.E7.QUERY_PROMPT_VERSION,
                        "query_step_sha256": hashlib.sha256(C.E7.QUERY_STEP.encode()).hexdigest(),
                        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "common_sha256": hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest()},
               "rows": rows}, open(str(stem) + ".json", "w"))
    print(f"BP_SIM_DONE {a.model} {a.split} shard{a.shard}of{a.nshard} n={len(rows)} gate {gate}")


if __name__ == "__main__":
    main()
