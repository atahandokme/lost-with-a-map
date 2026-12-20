#!/usr/bin/env python
"""End-to-end preflight: infrastructure integrity ONLY.

Runs the complete interactive pipeline
    user text -> BERTNLU -> rule DST -> DB -> prompt -> dummy system
    -> BERTNLU -> agenda user -> evaluator
on a small pool of AUDIT-ONLY goals that are permanently excluded from
evaluation. No Base / B3 / SFT system is run here and no LLM is loaded.

Also hashes every asset actually touched and fails if any of them is a
Git-LFS pointer or missing.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
CONVLAB = __import__("os").environ.get("CONVLAB_SRC", "")
if CONVLAB:
    sys.path.insert(0, CONVLAB)
from latent_geometry import paths as lg  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
RES = lg.PROJECT_ROOT / "results"
AUDIT_SEEDS = tuple(range(900001, 900017))      # 16 audit-only goals
MAX_TURNS = 20
NLU_URL = ("https://huggingface.co/ConvLab/bert-base-nlu/resolve/main/"
           "bertnlu_unified_multiwoz21_system_context3.zip")


def _load(n):
    s = importlib.util.spec_from_file_location(n, SCRIPTS / f"{n}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


PP = _load("run_phase11a_prep")


def _w(n, o):
    lg.assert_output_path(RES / f"e2e_{n}.json").write_text(
        json.dumps(o, indent=2, default=str) + "\n")
    print(f"  wrote e2e_{n}.json", flush=True)


# ------------------------------------------------------------- NLU shim

def install_nlu_shim():
    """transformers >=4.31 no longer registers the constant
    bert.embeddings.position_ids arange buffer, while the 2022 checkpoint
    carries it and ConvLab re-adds it. Dropping it is mathematically
    inert: it is not a learned parameter. No ConvLab file is edited."""
    from convlab.nlu.jointBERT.jointBERT import JointBERT
    orig = JointBERT.load_state_dict

    def shimmed(self, sd, strict=True, **kw):
        sd = {k: v for k, v in sd.items()
              if k != "bert.embeddings.position_ids"}
        return orig(self, sd, strict=strict, **kw)
    JointBERT.load_state_dict = shimmed
    return "drop bert.embeddings.position_ids before load_state_dict"


# --------------------------------------------------- state bridge

# ConvLab-3 slot names carry spaces; ours do not.
def _our_slot(s):
    return s.replace(" ", "")


def bridge_state(dst_state):
    """ConvLab tracked state -> (belief, requested, intents) in the exact
    format the frozen Phase-11A prompt builder consumes. Uses only
    tracked information: no dataset annotation."""
    bs, req, ints = {}, [], []
    for dom, slots in dst_state["belief_state"].items():
        if dom not in PP.DOMAINS:
            continue
        filled = {_our_slot(k): v for k, v in slots.items() if v not in
                  ("", None, "not mentioned")}
        for k, v in filled.items():
            bs[f"{dom}-{k}"] = v
        if filled:
            ints.append(f"find_{dom}")
        if any(k.startswith("book") for k in filled):
            ints.append(f"book_{dom}")
    for dom, slots in (dst_state.get("request_state") or {}).items():
        if dom not in PP.DOMAINS:
            continue
        for s in slots:
            # observation() renders q.split("-", 1)[1]
            req.append(f"x-{dom}-{_our_slot(s)}")
    return bs, req, sorted(set(ints))


def online_prompt(context_text, dst_state, db):
    """Byte-identical template to the frozen Phase-11A prompt, but every
    field is derived from the ONLINE tracker, never from annotation."""
    bs, req, ints = bridge_state(dst_state)
    dbtxt, rq, counts = PP.observation(bs, req, db)
    cons = "\n".join(f"    {k} = {v}" for k, v in sorted(bs.items())) \
        or "    (none)"
    prompt = (
        "[DIALOGUE]\n" + context_text + "\n\n"
        "[CURRENT STATE]\n"
        f"  intents: {', '.join(ints) if ints else 'none'}\n"
        "  constraints:\n" + cons + "\n"
        f"  requested: {rq}\n\n"
        "[DATABASE]\n" + dbtxt + "\n\n"
        "[SYSTEM RESPONSE]")
    return prompt, bs, req, ints, counts


# ------------------------------------------------------ asset integrity

def _sha(path, cap=None):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
            n += len(b)
            if cap and n >= cap:
                break
    return h.hexdigest()[:32], n


def _is_lfs_pointer(path):
    try:
        with open(path, "rb") as f:
            return f.read(48).startswith(b"version https://git-lfs")
    except Exception:
        return False


def hash_assets(extra):
    assets, bad = {}, []
    cand = [
        f"{CONVLAB}/convlab/policy/rule/multiwoz/policy_agenda_multiwoz.py",
        f"{CONVLAB}/convlab/evaluator/multiwoz_eval.py",
        f"{CONVLAB}/convlab/util/multiwoz/dbquery.py",
        f"{CONVLAB}/convlab/dst/rule/multiwoz/dst.py",
        f"{CONVLAB}/convlab/nlg/template/multiwoz/nlg.py",
        f"{CONVLAB}/convlab/nlu/jointBERT/jointBERT.py",
        f"{CONVLAB}/convlab/nlu/jointBERT/unified_datasets/nlu.py",
    ] + list(extra)
    for d in PP.DOMAINS:
        cand.append(str(PP.DBD / f"{d}_db.json"))
    for p in cand:
        if not os.path.exists(p):
            bad.append({"path": p, "problem": "MISSING"})
            continue
        if _is_lfs_pointer(p):
            bad.append({"path": p, "problem": "GIT-LFS POINTER"})
            continue
        h, n = _sha(p)
        assets[p] = {"sha256_32": h, "bytes": n}
    return assets, bad


# ------------------------------------------------------------- rollout

def dummy_system(turn, dst_state, counts):
    """A deterministic non-LLM stand-in. Its only job is to exercise the
    loop and to produce parseable and unparseable text on purpose."""
    dom = next((d for d in PP.DOMAINS if any(
        k.startswith(d) for k in bridge_state(dst_state)[0])), "restaurant")
    n = counts.get(dom, 0)
    if turn == 0:
        return f"I found {n} places matching that. What area do you prefer?"
    if n == 0:
        return f"I am sorry, there are no {dom} entries matching that."
    return (f"There are {n} options. The first one is available, "
            f"the address is 12 Regent Street and the phone is 01223 000000.")


def main(a):
    from convlab.policy.rule.multiwoz.policy_agenda_multiwoz import (
        UserPolicyAgendaMultiWoz)
    from convlab.nlg.template.multiwoz import TemplateNLG
    from convlab.dst.rule.multiwoz.dst import RuleDST
    from convlab.evaluator.multiwoz_eval import MultiWozEvaluator
    shim = install_nlu_shim()
    from convlab.nlu.jointBERT.unified_datasets import BERTNLU

    db = PP.load_db()
    nlu = BERTNLU(mode="sys", config_file="multiwoz21_sys_context3.json",
                  model_file=NLU_URL)
    usr_nlg = TemplateNLG(is_user=True)
    print("  components loaded", flush=True)

    stages = {k: 0 for k in ("user_act", "user_text", "sys_nlu_parsed",
                             "sys_nlu_empty", "dst_nonempty", "db_queried",
                             "prompt_built", "eval_scored")}
    # GoalGenerator.__init__ defaults to seed=0 and calls random.seed(0)
    # and np.random.seed(0) internally, so any seed set BEFORE construction
    # is wiped and every instantiation yields the identical goal. The
    # policy is therefore constructed once and the seed is set immediately
    # before each init_session(). Caught by this preflight.
    usr = UserPolicyAgendaMultiWoz()
    dialogues, prompts = [], []
    for seed in AUDIT_SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        usr.init_session()
        goal = usr.get_goal()
        dst = RuleDST()
        dst.init_session()
        ev = MultiWozEvaluator()
        ev.add_goal(goal)
        ctx, sys_act, turns = [], [], []
        for t in range(MAX_TURNS):
            ua = usr.predict(sys_act)
            if ua:
                stages["user_act"] += 1
            utext = usr_nlg.generate(ua) if ua else ""
            if utext:
                stages["user_text"] += 1
            ev.add_usr_da(ua)
            dst.update(ua)
            if any(v for d in dst.state["belief_state"].values()
                   for v in d.values()):
                stages["dst_nonempty"] += 1
            ctx.append(f"User: {utext}")
            prompt, bs, req, ints, counts = online_prompt(
                "\n".join(ctx[-6:]), dst.state, db)
            stages["prompt_built"] += 1
            if counts:
                stages["db_queried"] += 1
            stext = dummy_system(t, dst.state, counts)
            parsed = nlu.predict(stext, context=[c.split(": ", 1)[-1]
                                                 for c in ctx[-3:]])
            if parsed:
                stages["sys_nlu_parsed"] += 1
            else:
                stages["sys_nlu_empty"] += 1
            ev.add_sys_da(parsed)
            dst.state["system_action"] = parsed
            ctx.append(f"System: {stext}")
            turns.append({"t": t, "user_act": ua, "user_text": utext,
                          "sys_text": stext, "sys_act_parsed": parsed,
                          "n_belief": len(bs), "db_counts": counts})
            sys_act = parsed
            if usr.is_terminated():
                break
        try:
            succ = ev.task_success()
            comp = ev.complete
            stages["eval_scored"] += 1
        except Exception as e:
            succ, comp = f"ERROR {type(e).__name__}: {e}", None
        dialogues.append({"seed": seed, "n_turns": len(turns),
                          "domains": list(goal.keys()),
                          "task_success": succ, "complete": comp,
                          "turns": turns})
        prompts.append(prompt)
        print(f"  seed {seed}: {len(turns)} turns, success={succ}",
              flush=True)

    # ---- achievability probe: can task_success ever be 1 here? ----
    # An act-level oracle that satisfies each domain goal from the real DB.
    # Purely a harness instrument; it is NOT a system condition and never
    # appears in the experimental comparison.
    from convlab.util.multiwoz.dbquery import Database
    cdb = Database()

    def oracle_acts(goal, dom):
        g = goal[dom]
        acts = []
        info = dict(g.get("info") or {})
        cons = [[k, v] for k, v in info.items() if v != "dontcare"]
        try:
            hits = cdb.query(dom, cons)
        except Exception:
            hits = []
        ent = hits[0] if hits else {}
        for s in (g.get("reqt") or []):
            v = ent.get(s) or ent.get(s.lower())
            acts.append(["inform", dom, s,
                         str(v) if v is not None else "unknown"])
        if g.get("book"):
            acts += [["inform", dom, "Ref", "00000001"],
                     ["book", dom, "none", "none"]]
        if not acts:
            acts.append(["inform", dom, "name",
                         str(ent.get("name", "the place"))])
        return acts

    ach = []
    for seed in AUDIT_SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        usr.init_session()
        goal = usr.get_goal()
        ev = MultiWozEvaluator()
        ev.add_goal(goal)
        sa = []
        for t in range(MAX_TURNS + 5):
            ua = usr.predict(sa)
            ev.add_usr_da(ua)
            if usr.is_terminated():
                break
            sa = [x for d in goal for x in oracle_acts(goal, d)]
            ev.add_sys_da(sa)
        ach.append(ev.task_success())

    # ---- goal-pool composition over the supported four domains ----
    SUP = {"restaurant", "hotel", "attraction", "train"}
    comp = {"scanned": 0, "supported": 0, "by_n_domains": {}}
    for s in range(910001, 910301):
        random.seed(s)
        np.random.seed(s)
        usr.init_session()
        ds = set(usr.get_goal().keys())
        comp["scanned"] += 1
        if ds and ds <= SUP:
            comp["supported"] += 1
            k = str(len(ds))
            comp["by_n_domains"][k] = comp["by_n_domains"].get(k, 0) + 1

    assets, bad = hash_assets([])
    ok = (not bad and stages["eval_scored"] == len(AUDIT_SEEDS)
          and any(x == 1 for x in ach)
          and stages["sys_nlu_parsed"] > 0 and stages["dst_nonempty"] > 0)
    _w("preflight", {
        "purpose": "infrastructure integrity only; no experimental system run",
        "audit_goal_seeds": list(AUDIT_SEEDS),
        "permanently_excluded_from_evaluation": True,
        "max_turns": MAX_TURNS,
        "nlu_shim": shim,
        "stage_counts": stages,
        "n_dialogues": len(dialogues),
        "mean_turns": float(np.mean([d["n_turns"] for d in dialogues])),
        "success_values": [d["task_success"] for d in dialogues],
        "sys_nlu_empty_parse_rate": stages["sys_nlu_empty"] /
        max(1, stages["sys_nlu_parsed"] + stages["sys_nlu_empty"]),
        "achievability_probe": {
            "note": ("act-level goal-satisfying oracle; harness instrument "
                     "only, never a system condition"),
            "per_goal": ach,
            "success_rate": float(np.mean([x == 1 for x in ach])),
            "success_is_achievable": bool(any(x == 1 for x in ach))},
        "goal_pool_composition": comp,
        "asset_problems": bad,
        "assets": assets,
        "example_prompt": prompts[0] if prompts else None,
        "PREFLIGHT_OK": bool(ok)})
    _w("preflight_dialogues", {"dialogues": dialogues})
    print(json.dumps({"PREFLIGHT_OK": ok, "stages": stages,
                      "asset_problems": bad}, indent=2))
    if not ok:
        raise SystemExit("PREFLIGHT FAILED")


if __name__ == "__main__":
    main(argparse.ArgumentParser(description=__doc__).parse_args())
