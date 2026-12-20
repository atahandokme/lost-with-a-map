#!/usr/bin/env python
"""Offline SEARCH-query replay on real MultiWOZ 2.2 test dialogues (no simulator).

For each population turn the Base LM drafts a SEARCH query from the real human user turns and
wizard-written system turns, then the State-Action Controller edits it with the frozen 70/50
logic. Both queries are scored against the gold belief state for the turn's single executable
domain. Terminal task success is not defined here because nothing is rolled out; this is a
query-level evaluation of transfer to human phrasing.

The controller code is imported from selector_attribution_replay.lsx_execute, so the edit logic,
evidence protection, value resolution, legality checks, compilation and fallback are byte-identical
to the ones used in the DEV500 analysis.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "scripts/section6")); sys.path.insert(0, str(R / "scripts/breakpoint"))
import bp_common as C
import s53_run as S
SC = S.SC
import s6_run as X
import s6_resolve2 as RS2
import s6_resolve as RES
import s6_resolve3 as RS3
import json as _json
from selector_attribution_replay import lsx_execute          # the frozen controller edit logic
PP, CN, E7 = C.PP, C.CN, C.E7
import re


def _name_provenance(ctx, gold_name):
    """Where does the gold venue name appear? B1 showed 64% of name misses are cases where the
    user never said it and only the system did, so evidence protection (user turns only) cannot
    veto a deletion of a name the Base LM copied from a system turn."""
    if not gold_name:
        return None
    gn = E7._canon_name(gold_name)
    u = any(gn and gn in E7._canon_name(l) for l in ctx if l.startswith("User:"))
    sy = any(gn and gn in E7._canon_name(l) for l in ctx if l.startswith("System:"))
    return "user" if u else ("system_only" if sy else "absent")


def _exact_ex_name(exec_dict, gold, qdom, dom):
    """Exact-query ignoring the `name` slot, to separate categorical transfer from the name issue."""
    if qdom != dom:
        return 0
    a = {k: v for k, v in (exec_dict or {}).items() if k != "name"}
    b = {k: v for k, v in (gold or {}).items() if k != "name"}
    return int(a == b)
OUT = R / "results/section6/realtext"
POP = OUT / "REALTEXT_POPULATION.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", default="BASE_SAC")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--baselines", type=int, default=1)   # also run Prompted DST and T5-DST
    ap.add_argument("--improved", type=int, default=0)    # also run SAC with the B3 resolver
    ap.add_argument("--multi", type=int, default=0)       # B4: the excluded multi-domain turns
    ap.add_argument("--fewshot", type=int, default=0)     # k retrieved exemplars on top of PDST
    a = ap.parse_args()
    POPF = (OUT / "REALTEXT_POPULATION_MULTI.json") if a.multi else POP
    items = json.load(open(POPF))[a.shard::a.nshard]
    if a.limit: items = items[:a.limit]
    od = OUT / a.model / a.arm; od.mkdir(parents=True, exist_ok=True)

    if a.improved:
        _cfg = _json.load(open(R / "results/section6/realtext/B3_RESOLVER_CONFIG.json"))
        RS3.CFG["fuzzy_cutoff"] = _cfg["fuzzy_cutoff"]      # frozen on MultiWOZ dev
    FS = None
    if a.fewshot:
        from pdst_fewshot import FewShotRetriever, exemplar_block
        FS = FewShotRetriever()
        globals()["exemplar_block"] = exemplar_block
    M = C.Model(a.model); db = PP.load_db(); VOC = C.value_vocab(); gate = X.Gate(a.model)
    STATE_PROMPT = ("\n\n[STATE] Write the user's current state for the domain as one JSON object. "
                    "Allowed keys: {slots}. Include key/slots and values. Output only the JSON object.")
    T5TOK = T5 = None
    if a.baselines:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        _p = (__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data")) + "/t5dst_FROZEN")
        T5TOK = AutoTokenizer.from_pretrained(_p); T5TOK.truncation_side = "left"
        T5 = AutoModelForSeq2SeqLM.from_pretrained(_p).to(M.dev).eval()

    def compile_fields(qdom, E, pred, tag):
        """Frozen compile path shared by Prompted DST and T5-DST: legality filter, canonical
        order, reparse. Neither baseline falls back to the Base LM value."""
        fields = {}
        for s_ in E:
            v = pred.get(s_)
            if v is None or str(v).strip().lower() in ("dontcare", "do nt care"):
                continue
            if X.legal(qdom, s_, v, VOC, db):
                fields[s_] = v
        text = "domain: " + qdom + "".join(f"; {k}: {fields[k]}" for k in E if k in fields)
        return (text if CN.parse_query_v2(text) == (qdom, fields) else None)
    rows = []; t0 = time.time()
    for n, it in enumerate(items):
        ctx = it["context_text"].split("\n")
        ptxt, qc = M.prompt(ctx)
        hs, q = M.pre_and_action(ptxt, qc)                       # Base LM draft
        qdom, qraw = CN.parse_query_v2(q); qraw = qraw or {}
        if a.multi:
            # B4 REFERENCE rule: score every arm against the domain the BASE LM parsed, so the
            # arms stay comparable. PDST and T5 are already compiled into qdom by compile_fields,
            # so this matches the frozen protocol rather than relaxing it.
            golds_all = it["golds"]; active = it["active"]
            dom = qdom if qdom in C.DOMS else active[0]
            gold = SC.normalize(golds_all.get(dom, {}))
        else:
            dom, gold = it["domain"], SC.normalize(it["gold"])
        base = S.score(q, dom, gold, db)
        rec = {"step_id": it["step_id"], "domain": dom, "gold": gold,
               "base_text": q, "base_qdom": qdom,
               "base_exact": base["exact"], "base_db": base["db_equiv"]}
        if a.multi:
            rec.update({"active": active, "golds": golds_all, "ref_domain": dom,
                        "ref_domain_active": int(dom in active),
                        "n_active": len(active)})
        if qdom in C.DOMS:
            win = ctx[-C.E7.CTX:]
            E = [s for s in PP.CONSTRAIN.get(qdom, ()) if s in C.SLOTS]
            ev = {s: RS2.evidence(qdom, s, win) for s in E}
            gt = gate(hs, qdom, qraw)
            txt, log = lsx_execute(qdom, qraw, ev, gt["S_post"], VOC, db)
            exe = txt if txt is not None else q
            sc = S.score(exe, dom, gold, db)
            prov = _name_provenance(ctx, gold.get("name"))
            destructive_slots, rescued_slots = [], []
            for k in set(list(gold) + list(base["exec"]) + list(sc["exec"])):
                was = base["exec"].get(k) == gold.get(k)
                now = sc["exec"].get(k) == gold.get(k)
                if was and not now: destructive_slots.append(k)
                elif now and not was: rescued_slots.append(k)
            rec.update({"sac_text": exe, "sac_exact": sc["exact"], "sac_db": sc["db_equiv"],
                        "changed": int(txt is not None),
                        "proposed_add": log["proposed_add"], "executed_add": log["executed_add"],
                        "proposed_del": log["proposed_del"], "executed_del": log["executed_del"],
                        "vetoed": log["vetoed"], "rebinds": log["rebinds"],
                        "base_exact_ex_name": _exact_ex_name(base["exec"], gold, qdom, dom),
                        "sac_exact_ex_name": _exact_ex_name(sc["exec"], gold, qdom, dom),
                        "destructive_slots": destructive_slots, "rescued_slots": rescued_slots,
                        "gold_name_provenance": prov,
                        "deleted_name_system_only": int(
                            "name" in log["executed_del"] and prov == "system_only"),
                        "deleted_name": int("name" in log["executed_del"])})
        else:
            rec.update({"sac_text": q, "sac_exact": base["exact"], "sac_db": base["db_equiv"],
                        "changed": 0, "invalid_domain": 1,
                        "base_exact_ex_name": _exact_ex_name(base["exec"], gold, qdom, dom),
                        "sac_exact_ex_name": _exact_ex_name(base["exec"], gold, qdom, dom),
                        "destructive_slots": [], "rescued_slots": [],
                        "gold_name_provenance": _name_provenance(ctx, gold.get("name")),
                        "deleted_name_system_only": 0, "deleted_name": 0})
        if a.improved and qdom in C.DOMS:
            Ei = [s_ for s_ in PP.CONSTRAIN.get(qdom, ()) if s_ in C.SLOTS]
            evi = {s_: RS3.evidence3(qdom, s_, ctx[-C.E7.CTX:]) for s_ in Ei}
            ti, li = lsx_execute(qdom, qraw, evi, gt["S_post"], VOC, db)
            xi = ti if ti is not None else q
            si = S.score(xi, dom, gold, db)
            rec.update({"sacimp_exact": si["exact"], "sacimp_db": si["db_equiv"],
                        "sacimp_exact_ex_name": _exact_ex_name(si["exec"], gold, si["qdom"], dom),
                        "sacimp_changed": int(ti is not None),
                        "sacimp_executed_del": li["executed_del"],
                        "sacimp_deleted_name": int("name" in li["executed_del"])})
        if a.fewshot and qdom in C.DOMS:
            Ef = [s_ for s_ in PP.CONSTRAIN.get(qdom, ()) if s_ in C.SLOTS]
            win_f = ctx[-C.E7.CTX:]
            _u = [l for l in win_f if l.startswith("User: ")]
            _s = [l for l in win_f if l.startswith("System: ")]
            qv = FS.query_vec(_s[-1][8:] if _s else "", _u[-1][6:] if _u else "")
            exs = FS.topk(qv, qdom, k=a.fewshot)
            # the zero-shot prompt is left byte-identical; exemplars go ON TOP of it
            txt_f = (exemplar_block(exs, qdom)
                     + C.PRE + "\n".join(win_f) + STATE_PROMPT.format(slots=", ".join(Ef)))
            ids_f = M.B.encode(txt_f, "{")[0]
            cont_f, _a1, _a2, _a3 = M.MK.generate(ids_f, ids_f.shape[1], [], max_new=96)
            praw_f = RES.parse_state("{" + cont_f, qdom, Ef)
            ptext_f = compile_fields(qdom, Ef, praw_f or {}, "pdstfs") if praw_f is not None else None
            pq_f = ptext_f if ptext_f is not None else q
            ps_f = S.score(pq_f, dom, gold, db)
            rec.update({"pdstfs_exact": ps_f["exact"], "pdstfs_db": ps_f["db_equiv"],
                        "pdstfs_exact_ex_name": _exact_ex_name(ps_f["exec"], gold, ps_f["qdom"], dom),
                        "pdstfs_parse_failed": int(praw_f is None),
                        "pdstfs_n_examples": len(exs)})
        if a.baselines and qdom in C.DOMS:
            E = [s_ for s_ in PP.CONSTRAIN.get(qdom, ()) if s_ in C.SLOTS]
            # --- Prompted DST: same backbone, one state-generation call ---
            txt = C.PRE + "\n".join(ctx[-C.E7.CTX:]) + STATE_PROMPT.format(slots=", ".join(E))
            ids = M.B.encode(txt, "{")[0]
            cont, _c, _l, _x = M.MK.generate(ids, ids.shape[1], [], max_new=96)
            praw = RES.parse_state("{" + cont, qdom, E)
            ptext = compile_fields(qdom, E, praw or {}, "pdst") if praw is not None else None
            pq = ptext if ptext is not None else q
            ps = S.score(pq, dom, gold, db)
            rec.update({"pdst_text": pq, "pdst_exact": ps["exact"], "pdst_db": ps["db_equiv"],
                        "pdst_exact_ex_name": _exact_ex_name(ps["exec"], gold, ps["qdom"], dom),
                        "pdst_parse_failed": int(praw is None)})
            # --- T5-DST: separately trained tracker, same window ---
            seq = "\n".join(l.replace("User: ", "user: ", 1).replace("System: ", "system: ", 1)
                             for l in ctx[-C.E7.CTX:])
            e_ = T5TOK(seq, max_length=512, truncation=True, return_tensors="pt").to(M.dev)
            with M.t.no_grad():
                o_ = T5.generate(**e_, max_length=64, num_beams=1)
            raw = T5TOK.decode(o_[0], skip_special_tokens=True).strip()
            st = {}
            if raw != "none":
                for seg in raw.split(" | "):
                    pd_, pk_ = CN.parse_query_v2(seg)
                    if pd_: st[pd_] = pk_ or {}
            ttext = compile_fields(qdom, E, st.get(qdom) or {}, "t5")
            tq = ttext if ttext is not None else q
            ts = S.score(tq, dom, gold, db)
            rec.update({"t5_text": tq, "t5_exact": ts["exact"], "t5_db": ts["db_equiv"],
                        "t5_exact_ex_name": _exact_ex_name(ts["exec"], gold, ts["qdom"], dom)})
        rows.append(rec)
        if (n + 1) % 100 == 0:
            print(f"  {n+1}/{len(items)}  {(time.time()-t0)/60:.1f} min", flush=True)
    meta = {"model": a.model, "shard": a.shard, "nshard": a.nshard, "n": len(rows),
            "population": str(POPF), "multi": a.multi, "wall_minutes": (time.time() - t0) / 60,
            "gate": gate.provenance, "note": "real MultiWOZ test text; no simulator; query-level only"}
    json.dump({"meta": meta, "rows": rows},
              open(od / f"realtext_shard{a.shard}of{a.nshard}.json", "w"))
    b = np.mean([r["base_exact"] for r in rows]); s_ = np.mean([r["sac_exact"] for r in rows])
    print(f"REALTEXT_DONE {a.model} n={len(rows)} base_exact={b:.4f} sac_exact={s_:.4f}", flush=True)


if __name__ == "__main__":
    main()
