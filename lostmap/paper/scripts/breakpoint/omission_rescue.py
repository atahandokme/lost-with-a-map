#!/usr/bin/env python
"""Can the controller restore the omissions of a run? (Section 6.3, Table 35)

For every omission of results/breakpoint_v2/EVENTS_<model>.jsonl (step profiles: OMISSION_ONLY turns, one row
per missing slot), the frozen SAC-P (.70/.50, lostmap.controller.Controller) is replayed offline on the logged
Base LM draft of that turn: the window is the turn's own dialogue history (results/source_binding_v2/e2e), the
slot posteriors come from the stored decision-site state of the turn (data/breakpoint_v2/sim, step
profile_sites) through the checkpoint's probe and Platt map. No model call. An omission is rescued when the
controller's query contains the omitted slot with its current value.

Writes results/breakpoint_v2/RESCUE_<model>_per_event.json (one row per omission, in the order of EVENTS):
seed, t, slot, profile, p_s, proposed_add (p > .70 and absent from the draft), added (the slot is in the
query), rescued, wrong_value, unresolved (proposed but no usable user value), nat_exact, sac_exact.
usage: omission_rescue.py --model MODEL
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "section6"))
import bp_common as C
import s53_run as S
import s6_run as X
from lostmap.controller import Controller
from lostmap.query import Database, LEGAL_SLOTS, PROBE_SLOTS, parse_query

R = C.R; NT = C.NT


def load(model, sim_root=None):
    """Omissions, decision-site states, windows and logged turns. sim_root: directory of the states (default: DATA/sim)."""
    om = [e for e in map(json.loads, open(R / f"results/breakpoint_v2/EVENTS_{model}.jsonl")) if e["phenotype"] == "OMISSION_ONLY"]
    need = {(e["seed"], e["t"]) for e in om}
    states = {}
    for f in sorted(glob.glob(str(Path(sim_root or C.DATA / "sim") / model / "sim_test500_shard*of*.json"))):
        rows = json.load(open(f))["rows"]; A = np.load(f[:-5] + ".npy", mmap_mode="r"); assert len(rows) == A.shape[0], f
        for i, r in enumerate(rows):
            if (r["seed"], r["t"]) in need: states[(r["seed"], r["t"])] = np.asarray(A[i])
    window, base = {}, {}
    for f in sorted(glob.glob(str(R / f"results/source_binding_v2/e2e/{model}/test500/BASE_a0_b0_shard*of*.json"))):
        for g in json.load(open(f))["goals"]:
            ctx = []
            for t in g["turns"]:
                ctx.append("User: " + t["user"])
                if (g["seed"], t["t"]) in need: window[(g["seed"], t["t"])] = list(ctx); base[(g["seed"], t["t"])] = (g["domain"], t)
                ctx.append("System: " + t["system"])
    return om, states, window, base


def replay(om, states, window, base, posteriors, controller, db):
    """One row per omission; a turn is edited once and shared by the omissions of that turn."""
    per, cache, missing = [], {}, {"no_turn": 0, "draft_domain_invalid": 0}
    for e in om:
        k = (e["seed"], e["t"])
        if k not in states or k not in window: missing["no_turn"] += 1; continue
        dom, t = base[k]; draft = t["query_text"]; qdom, qraw = parse_query(draft)
        if qdom not in LEGAL_SLOTS: missing["draft_domain_invalid"] += 1; continue
        assert draft == e["query_text"], k
        if k not in cache:
            post = posteriors(states[k], qdom, qraw)
            slots = [s for s in LEGAL_SLOTS[qdom] if s in PROBE_SLOTS]
            proposed = [s for s in slots if s not in (qraw or {}) and post[s] > controller.tau_add]
            ed = controller.edit(draft, window[k], post); fdom, fields = parse_query(ed.executed)
            cache[k] = {"post": post, "proposed": proposed, "fields": fields if fdom == qdom else {},
                        "nat_exact": S.score(draft, dom, t["gold"], db)["exact"], "sac_exact": S.score(ed.executed, dom, t["gold"], db)["exact"]}
        c = cache[k]; s = e["slot"]; gv = NT.canon(str(e["gold"][s])); got = c["fields"].get(s)
        per.append({"seed": e["seed"], "t": e["t"], "slot": s, "profile": e["profile"], "p_s": c["post"].get(s),
                    "proposed_add": int(s in c["proposed"]), "added": int(got is not None),
                    "rescued": int(got is not None and NT.canon(str(got)) == gv), "wrong_value": int(got is not None and NT.canon(str(got)) != gv),
                    "unresolved": int(s in c["proposed"] and got is None), "nat_exact": c["nat_exact"], "sac_exact": c["sac_exact"]})
    return per, missing


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
    out = R / f"results/breakpoint_v2/RESCUE_{a.model}_per_event.json"
    if out.exists(): raise SystemExit(f"REFUSING_OVERWRITE {out}")
    om, states, window, base = load(a.model)
    gate = X.Gate(a.model)
    per, missing = replay(om, states, window, base, lambda hs, d, q: gate(hs, d, q)["S_post"],
                          Controller.named("SAC-P", db=Database(C.PP.DBD)), C.PP.load_db())
    out.write_text(json.dumps(per))
    n = lambda p, k=None: sum((r[k] if k else 1) for r in per if r["profile"] == p)
    print(f"RESCUE_DONE {a.model} omissions {len(om)} replayed {len(per)} missing {missing} rescued Deployment "
          f"{n('DEPLOYMENT', 'rescued')}/{n('DEPLOYMENT')} Binding {n('BINDING', 'rescued')}/{n('BINDING')}")


if __name__ == "__main__":
    main()
