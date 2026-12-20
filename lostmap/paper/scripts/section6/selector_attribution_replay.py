#!/usr/bin/env python
"""DEV500 selector-attribution ablation for the State-Action Controller.

Offline, fixed-prefix, within-turn replay over the logged Base-LM SEARCH turns of the DEV500
closed-loop BASE trajectories (results/section6/closedloop/{model}/BASE). Nothing is generated:
every arm reuses the logged Base draft, the logged dialogue history, and the cached SEARCH-PRE
activations, so no LM call is made.

Arms (all at the frozen 70/50 operating point, R-CUE / V-HIST / P-EV):
  H0 BASE                 execute the logged Base query unchanged
  H1 FULL_SAC_70_50       real calibrated p_s
  H2 RESOLVER_ONLY_P05    p_s = .5 everywhere
  H3 OBSERVABLE_SELECTOR  ternary r_s from the frozen text evidence extractor only
  H4 SHUFFLED_READOUT     real p_s vectors permuted across goals within a domain
  H5 RATE_MATCHED_RANDOM  random proposals matched to H1 counts (only if H4 misses H1's rate)

Only the source of the structural selection signal differs. Protection, resolution, rebinding,
legality, compilation and fallback are the frozen code paths.
"""
import argparse, collections, hashlib, json, os, random, re, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "scripts/section6")); sys.path.insert(0, str(R / "scripts/breakpoint"))
import bp_common as C
import bp_analyze as A
import s53_run as S
SC = S.SC
import s6_run as X
import s6_resolve as RES
import s6_resolve2 as RS2

PP, NT, CN, E7 = C.PP, C.NT, C.CN, C.E7
CTX = 64                                  # v2_e7_closedloop.CTX, frozen
ATH, DTH = .70, .50                       # THE frozen primary operating point for this task
RULE, VSRC, PEV = "CUE", "HIST", True
NB, BSEED = 2000, 954100                  # paper's frozen bootstrap configuration
# DEV500 Base LM runs of closed_loop.py --arm base --split dev500 --save-states: one JSON per shard with
# the decision-layer state of every search turn next to it ({stem}.states.npy, row = turn["act_index"]).
CLROOT = R / "results/section6/runs"
OUTDIR = R / "results/section6/selector_attribution"
SMOKE = False      # --smoke: read the smoke runs and accept any subset of the DEV500 goals


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- frozen LSX execution
def lsx_execute(qdom, qraw, ev_by_slot, p, VOC, db):
    """Exact replication of the SAC-P (.70/.50) edit of the closed-loop runner (section6/closed_loop.py, lostmap.controller).

    `p` is the structural selection signal (real posterior, .5, observable ternary, or shuffled).
    `ev_by_slot[s]` is the frozen RS2.evidence() list for this turn, precomputed once per turn.
    Returns (executed_text, log). executed_text is None when the Base query is kept.
    """
    E = [s for s in PP.CONSTRAIN.get(qdom, ()) if s in C.SLOTS]
    K = [s for s in E if s in qraw]
    dele = [s for s in K if p[s] < DTH]
    add = [s for s in E if s not in qraw and p[s] > ATH]
    proposed_del, proposed_add = list(dele), list(add)
    vetoed = []
    if PEV:
        for s_ in list(dele):
            ev_ = ev_by_slot[s_]
            if ev_ and ev_[-1]["value"] != "dontcare":
                dele.remove(s_); vetoed.append(s_)
    keys = [s for s in E if (s in K and s not in dele) or s in add]
    fields, why, vals, repl_log = {}, {}, {}, []
    for s_ in keys:
        ev = ev_by_slot[s_]; lt = ev[-1] if ev else None
        nat = qraw.get(s_); v = None; src = "none"
        if nat is None:                                              # structurally added slot
            v = lt["value"] if lt else None; src = "hist_latest"
        else:                                                        # retained slot: REBIND path
            ns = RS2.native_source(ev, nat)
            newer = lt is not None and not RS2.same(lt["value"], nat) and \
                    (ns is None or (lt["line"], lt["sent"]) > (ns["line"], ns["sent"]))
            do = newer and lt is not None and lt["cue"]              # RULE == "CUE"
            v = lt["value"] if do else nat
            src = "hist_replace" if do and not RS2.same(lt["value"], nat) else "native_kept"
            if lt is not None and not RS2.same(lt["value"], nat):
                repl_log.append({"slot": s_, "native": nat, "cand": lt["value"], "cue": lt["cue"],
                                 "order": ("unsupported_native" if ns is None else ("newer" if newer else "older_or_same")),
                                 "replaced": bool(do)})
        vals[s_] = v
        if v == "dontcare": why[s_] = src + ":dontcare_omit"; continue
        if v is not None and X.legal(qdom, s_, v, VOC, db): fields[s_] = v; why[s_] = src
        elif nat is not None: fields[s_] = nat; why[s_] = src + ":keep_native"
        else: why[s_] = src + ":omit"
    text = "domain: " + qdom + "".join(f"; {k}: {fields[k]}" for k in E if k in fields)
    ok = CN.parse_query_v2(text) == (qdom, fields)
    changed = ok and CN.parse_query_v2(text) != (qdom, qraw)
    log = {"dropped_non_executable": sorted(set(qraw) - set(E)),
           "proposed_add": proposed_add, "proposed_del": proposed_del, "vetoed": vetoed,
           "executed_del": list(dele), "executed_add": [s for s in add if s in fields],
           "add_unresolved": [s for s in add if s not in fields],
           "rebinds": [r["slot"] for r in repl_log if r["replaced"]],
           "dontcare_omit": [s for s, w in why.items() if w.endswith("dontcare_omit")],
           "keep_native_illegal": [s for s, w in why.items() if w.endswith("keep_native")],
           "compile_ok": int(ok), "changed": int(changed), "field_source": why}
    return (text if changed else None), log


# ----------------------------------------------------------------------------- population
def load_turns(model, VOC, db):
    """Every logged Base-LM SEARCH turn of the DEV500 BASE trajectories, with its cached
    SEARCH-PRE activation, its exactly reconstructed visible window, and its frozen evidence."""
    gate = X.Gate(model)
    turns = []
    man = json.load(open(R / "results/section6/MANIFEST_S6_DEV500.json"))
    seeds = set(man["dev500"]); seen = set()
    root = (R / "results/section6/smoke") if SMOKE else CLROOT
    files = sorted((root / model / "BASE").glob("dev500_shard*of*.json"))
    assert files, f"no DEV500 Base LM runs under {root / model / 'BASE'}"
    for f in files:
        d = json.load(open(f))
        assert d["meta"]["status"] == "COMPLETE" and d["meta"]["arm"] == "BASE"
        assert d["meta"]["invariants"]["history_lines_bad"] == 0, f"history invariant failed in {f}"
        act = np.load(str(f)[:-len(".json")] + ".states.npy")
        for g in d["goals"]:
            sd = g["seed"]; assert sd in seeds and sd not in seen; seen.add(sd)
            ctx = []
            for t in g["turns"]:
                ctx.append("User: " + t["user"])                       # window as the controller saw it
                win = ctx[-CTX:]
                qdom, qraw = t["qdom"], t["qraw"] or {}
                rec = {"model": model, "seed": sd, "goal_domain": g["domain"], "t": t["t"],
                       "qdom": qdom, "qraw": qraw, "query_text": t["query_text"], "gold": SC.normalize(t["gold"]),
                       "logged_eval_native": {**t["eval"]["native"], "exact": SC.exact(t["eval"]["native"]["qdom"], t["eval"]["native"]["exec"], g["domain"], t["gold"])}, "valid_d": qdom in C.DOMS}
                if rec["valid_d"]:
                    E = [s for s in PP.CONSTRAIN.get(qdom, ()) if s in C.SLOTS]
                    rec["E"] = E
                    rec["ev"] = {s: RS2.evidence(qdom, s, win) for s in E}
                    hs = act[t["act_index"]]
                    gt = gate(hs, qdom, qraw)
                    rec["post"] = gt["S_post"]
                else:
                    rec["E"], rec["ev"], rec["post"] = [], {}, {}
                turns.append(rec)
                ctx.append("System: " + t["system"])
    assert seen == seeds or (SMOKE and seen <= seeds), f"{model}: goal set != manifest ({len(seen)} vs {len(seeds)})"
    return turns, gate.provenance


# ----------------------------------------------------------------------------- selectors
def sel_full(rec):     return dict(rec["post"])
def sel_p05(rec):      return {s: .5 for s in rec["E"]}


def sel_observable(rec):
    """Ternary status from the frozen text evidence extractor only. No hidden state, no probe,
    no reference state, no reference query, no simulator goal.
      1  explicit current non-dontcare user evidence supports s
      0  the latest explicit evidence for s is a dontcare
      .5 the observable evidence is insufficient to decide (no matched span)
    The frozen extractor represents an explicit negative only as "dontcare"; it has no separate
    retraction status, so r_s = 0 is assigned on dontcare alone."""
    out = {}
    for s in rec["E"]:
        ev = rec["ev"][s]
        if not ev: out[s] = .5
        elif ev[-1]["value"] == "dontcare": out[s] = 0.
        else: out[s] = 1.
    return out


# ----------------------------------------------------------------------------- per-turn outcome
def run_arm(turns, selector, VOC, db, keep_per_turn=False):
    rows, per = [], []
    for rec in turns:
        gold, dom = rec["gold"], rec["goal_domain"]
        nat_ev = rec["logged_eval_native"]
        if not rec["valid_d"]:
            ex_text, log = None, None
        else:
            ex_text, log = lsx_execute(rec["qdom"], rec["qraw"], rec["ev"], selector(rec), VOC, db)
        if ex_text is None:
            ev = nat_ev; changed = 0
        else:
            ev = S.score(ex_text, dom, gold, db); changed = 1
        row = {"seed": rec["seed"], "t": rec["t"], "exact": ev["exact"], "db": ev["db_equiv"],
               "nat_exact": nat_ev["exact"], "nat_db": nat_ev["db_equiv"], "changed": changed,
               "exec": ev["exec"], "qdom": ev["qdom"], "gold": gold,
               "db_changed": int(sorted(ev["db_names"]) != sorted(nat_ev["db_names"]))}
        if log:
            row.update({k: log[k] for k in ("proposed_add", "proposed_del", "vetoed", "executed_add",
                                            "executed_del", "rebinds", "dontcare_omit", "add_unresolved",
                                            "keep_native_illegal", "dropped_non_executable", "compile_ok")})
        rows.append(row)
        if keep_per_turn:
            per.append({**{k: rec[k] for k in ("model", "seed", "t", "qdom", "goal_domain")},
                        "base_query": rec["query_text"], "executed_text": ex_text, "log": log,
                        "exact": ev["exact"], "db_equiv": ev["db_equiv"],
                        "nat_exact": nat_ev["exact"], "nat_db_equiv": nat_ev["db_equiv"]})
    return rows, per


# ----------------------------------------------------------------------------- metrics
def goal_weighted(rows, key):
    per = collections.defaultdict(list)
    for r in rows: per[r["seed"]].append(r[key])
    return float(np.mean([np.mean(v) for v in per.values()]))


def metrics(rows, base_rows):
    n = len(rows)
    tp = fp = fn = 0; unsup = miss = 0
    for r in rows:
        ex, gd = r["exec"], r["gold"]
        for k, v in ex.items():
            if gd.get(k) == v: tp += 1
            else: fp += 1; unsup += 1
        for k, v in gd.items():
            if ex.get(k) != v: fn += 1; miss += 1
    prec = tp / (tp + fp) if tp + fp else 0.
    rec = tp / (tp + fn) if tp + fn else 0.
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.
    resc = sum(1 for r in rows if not r["nat_exact"] and r["exact"])
    dest = sum(1 for r in rows if r["nat_exact"] and not r["exact"])
    nb_ok = sum(1 for r in rows if r["nat_exact"]); nb_bad = n - nb_ok
    m = {"n_turns": n, "n_goals": len({r["seed"] for r in rows}),
         "exact_gw": goal_weighted(rows, "exact"), "db_gw": goal_weighted(rows, "db"),
         "exact_micro": float(np.mean([r["exact"] for r in rows])),
         "db_micro": float(np.mean([r["db"] for r in rows])),
         "slot_precision": prec, "slot_recall": rec, "slot_f1": f1,
         "unsupported_per_turn": unsup / n, "missing_per_turn": miss / n,
         "rescues": resc, "destructive": dest,
         "preservation": (sum(1 for r in rows if r["nat_exact"] and r["exact"]) / nb_ok) if nb_ok else None,
         "repair": (resc / nb_bad) if nb_bad else None,
         "rescue_to_damage": (resc / dest) if dest else (float("inf") if resc else None),
         "frac_turns_changed": float(np.mean([r["changed"] for r in rows])),
         "frac_db_changed": float(np.mean([r["db_changed"] for r in rows]))}
    for k in ("proposed_add", "proposed_del", "executed_add", "executed_del", "rebinds",
              "vetoed", "dontcare_omit", "add_unresolved", "keep_native_illegal", "dropped_non_executable"):
        m["n_" + k] = int(sum(len(r.get(k, [])) for r in rows))
    m["n_compile_fallback"] = int(sum(1 for r in rows if r.get("compile_ok") == 0))
    # structural proposal quality, references used only retrospectively
    ap = ar = an = 0; dp = dr = dn = 0; acc_ok = acc_tot = 0
    for r, b in zip(rows, base_rows):
        gd, nat = r["gold"], b["exec"]
        truly_missing = {k for k in gd if k not in nat}
        truly_unsup = {k for k in nat if gd.get(k) != nat[k]}
        pa, pd = set(r.get("proposed_add", [])), set(r.get("proposed_del", []))
        ap += len(pa & truly_missing); an += len(pa); ar += len(truly_missing)
        dp += len(pd & truly_unsup); dn += len(pd); dr += len(truly_unsup)
        for s in r.get("executed_add", []):
            acc_tot += 1; acc_ok += int(gd.get(s) == r["exec"].get(s))
        for s in r.get("executed_del", []):
            acc_tot += 1; acc_ok += int(s not in gd)
        for s in r.get("rebinds", []):
            acc_tot += 1; acc_ok += int(gd.get(s) == r["exec"].get(s))
    m.update({"add_prop_precision": ap / an if an else None, "add_prop_recall": ap / ar if ar else None,
              "del_prop_precision": dp / dn if dn else None, "del_prop_recall": dp / dr if dr else None,
              "n_truly_missing": ar, "n_truly_unsupported": dr,
              "accepted_edit_precision": acc_ok / acc_tot if acc_tot else None, "n_accepted_edits": acc_tot})
    return m


# ----------------------------------------------------------------------------- shuffled readout
def shuffled_posteriors(turns, seed):
    """Jointly permute the complete slot-posterior vector between turns of DIFFERENT goals,
    within the same native domain so only domain-valid slot coordinates are ever compared."""
    rng = random.Random(seed)
    out = [None] * len(turns)
    by_dom = collections.defaultdict(list)
    for i, rec in enumerate(turns):
        if rec["valid_d"]: by_dom[rec["qdom"]].append(i)
    for dom, idx in by_dom.items():
        perm = idx[:]; rng.shuffle(perm)
        for _ in range(64):                                   # repair same-goal donations
            bad = [j for j in range(len(idx)) if turns[perm[j]]["seed"] == turns[idx[j]]["seed"]]
            if not bad: break
            for j in bad:
                k = rng.randrange(len(idx))
                perm[j], perm[k] = perm[k], perm[j]
        for j, i in enumerate(idx): out[i] = perm[j]
    return out


def make_shuffle_selector(turns, mapping):
    def sel(rec):
        i = rec["_idx"]; src = mapping[i]
        if src is None: return {s: .5 for s in rec["E"]}
        return {s: turns[src]["post"].get(s, .5) for s in rec["E"]}
    return sel


# ----------------------------------------------------------------------------- rate-matched random
def make_rate_matched_selector(turns, target_add, target_del, seed):
    """Choose ADD/DELETE proposals uniformly at random among eligible slots, matching FULL_SAC's
    proposal counts per (domain, edit type, slot) where sample size permits, else per (domain, type)."""
    rng = random.Random(seed)
    elig_add = collections.defaultdict(list); elig_del = collections.defaultdict(list)
    for i, rec in enumerate(turns):
        if not rec["valid_d"]: continue
        for s in rec["E"]:
            (elig_del if s in rec["qraw"] else elig_add)[(rec["qdom"], s)].append(i)
    pick_add = collections.defaultdict(set); pick_del = collections.defaultdict(set)
    for tgt, pool, out in ((target_add, elig_add, pick_add), (target_del, elig_del, pick_del)):
        for key, want in tgt.items():
            cand = pool.get(key, [])
            k = min(want, len(cand))
            for i in rng.sample(cand, k): out[i].add(key[1])
    def sel(rec):
        i = rec["_idx"]
        p = {}
        for s in rec["E"]:
            if s in rec["qraw"]: p[s] = 0. if s in pick_del.get(i, ()) else .5
            else: p[s] = 1. if s in pick_add.get(i, ()) else .5
        return p
    return sel


# ----------------------------------------------------------------------------- H0 and statistics
def run_base(turns, db):
    """H0: execute the logged Base query unchanged. Rescored from scratch to prove reproduction."""
    rows, mism = [], 0
    for rec in turns:
        ev = S.score(rec["query_text"], rec["goal_domain"], rec["gold"], db)
        lg = rec["logged_eval_native"]
        if (ev["exact"], ev["db_equiv"]) != (lg["exact"], lg["db_equiv"]): mism += 1
        rows.append({"seed": rec["seed"], "t": rec["t"], "exact": ev["exact"], "db": ev["db_equiv"],
                     "nat_exact": lg["exact"], "nat_db": lg["db_equiv"], "changed": 0,
                     "exec": ev["exec"], "qdom": ev["qdom"], "gold": rec["gold"], "db_changed": 0})
    return rows, mism


def paired_boot(rows_a, rows_b, key="exact"):
    """Goal-clustered paired bootstrap, 2000 draws at seed 954100 (the paper's frozen config)."""
    ga = collections.defaultdict(list); gb = collections.defaultdict(list)
    for r in rows_a: ga[r["seed"]].append(r[key])
    for r in rows_b: gb[r["seed"]].append(r[key])
    seeds = sorted(ga); assert sorted(gb) == seeds
    a = np.array([np.mean(ga[s]) for s in seeds]); b = np.array([np.mean(gb[s]) for s in seeds])
    d = a - b
    rng = np.random.default_rng(BSEED)
    idx = rng.integers(0, len(d), (NB, len(d)))
    bs = d[idx].mean(1)
    return {"delta": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "a": float(a.mean()), "b": float(b.mean()), "n_goals": len(seeds)}


def mcnemar(rows_a, rows_b, key="exact"):
    b = sum(1 for x, y in zip(rows_a, rows_b) if x[key] and not y[key])
    c = sum(1 for x, y in zip(rows_a, rows_b) if not x[key] and y[key])
    from math import lgamma, log, exp
    n = b + c
    if n == 0: return {"a_only": b, "b_only": c, "p_exact": 1.0}
    k = min(b, c); ln2 = log(2.)
    tms = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) - n * ln2 for i in range(k + 1)]
    mx = max(tms); p = min(1., 2. * exp(mx + log(sum(exp(t - mx) for t in tms))))
    return {"a_only": b, "b_only": c, "p_exact": float(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen7b,llama8b")
    ap.add_argument("--nperm", type=int, default=100)
    ap.add_argument("--smoke", action="store_true", help="read the smoke runs (any subset of DEV500); results go to selector_attribution_smoke/")
    a = ap.parse_args()
    global SMOKE, OUTDIR
    SMOKE = a.smoke
    if a.smoke: OUTDIR = R / "results/section6/selector_attribution_smoke"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    VOC = C.value_vocab(); db = PP.load_db()
    ALL, GATES, PERTURN, RANDOM = {}, {}, [], {}
    for model in a.models.split(","):
        print(f"[{model}] loading population ...", flush=True)
        turns, prov = load_turns(model, VOC, db)
        for i, r in enumerate(turns): r["_idx"] = i
        print(f"[{model}] {len(turns)} SEARCH turns, {len({r['seed'] for r in turns})} goals", flush=True)
        g = {"n_turns": len(turns), "n_goals": len({r["seed"] for r in turns}),
             "gate_provenance": prov, "invalid_native_domain_turns": sum(1 for r in turns if not r["valid_d"])}
        base_rows, mism = run_base(turns, db)
        g["gate1_2_base_rescoring_mismatches"] = mism
        arms = {}
        arms["H0_BASE"] = (base_rows, [])
        for nm, sel in (("H1_FULL_SAC_70_50", sel_full), ("H2_RESOLVER_ONLY_P05", sel_p05),
                        ("H3_OBSERVABLE_SELECTOR", sel_observable)):
            print(f"[{model}] {nm} ...", flush=True)
            arms[nm] = run_arm(turns, sel, VOC, db, keep_per_turn=True)
        g["gate4_H2_structural_proposals"] = int(sum(len(r.get("proposed_add", [])) + len(r.get("proposed_del", []))
                                                     for r in arms["H2_RESOLVER_ONLY_P05"][0]))
        g["gate5_H2_change_paths"] = {
            "turns_changed": int(sum(r["changed"] for r in arms["H2_RESOLVER_ONLY_P05"][0])),
            "rebinds": int(sum(len(r.get("rebinds", [])) for r in arms["H2_RESOLVER_ONLY_P05"][0])),
            "dontcare_omit": int(sum(len(r.get("dontcare_omit", [])) for r in arms["H2_RESOLVER_ONLY_P05"][0])),
            "keep_native_illegal": int(sum(len(r.get("keep_native_illegal", [])) for r in arms["H2_RESOLVER_ONLY_P05"][0])),
            "schema_restriction_non_executable_slot_dropped": int(sum(
                1 for r in arms["H2_RESOLVER_ONLY_P05"][0] if r["changed"] and not r.get("rebinds") and r.get("dropped_non_executable"))),
            "unexplained": int(sum(1 for r in arms["H2_RESOLVER_ONLY_P05"][0] if r["changed"]
                                   and not r.get("rebinds") and not r.get("dontcare_omit") and not r.get("dropped_non_executable")))}
        # H4 shuffled readout
        print(f"[{model}] H4 shuffled readout x{a.nperm} ...", flush=True)
        h4 = []
        for k in range(a.nperm):
            mp = shuffled_posteriors(turns, 954100 + k)
            rws, _ = run_arm(turns, make_shuffle_selector(turns, mp), VOC, db)
            h4.append(metrics(rws, base_rows))
            if k == 0: arms["H4_SHUFFLED_READOUT_seed0"] = (rws, [])
        RANDOM.setdefault(model, {})["H4_SHUFFLED_READOUT"] = h4
        # rate matching check
        m1 = metrics(arms["H1_FULL_SAC_70_50"][0], base_rows)
        r4 = float(np.mean([h["n_proposed_add"] + h["n_proposed_del"] for h in h4]))
        r1 = m1["n_proposed_add"] + m1["n_proposed_del"]
        g["rate_check"] = {"full_sac_proposals": r1, "shuffled_mean_proposals": r4,
                           "ratio": (r4 / r1) if r1 else None}
        need_h5 = r1 > 0 and not (0.8 <= (r4 / r1) <= 1.25)
        g["H5_required"] = bool(need_h5)
        if need_h5:
            print(f"[{model}] H5 rate-matched random x{a.nperm} ...", flush=True)
            ta = collections.Counter(); td = collections.Counter()
            for rec, r in zip(turns, arms["H1_FULL_SAC_70_50"][0]):
                for s in r.get("proposed_add", []): ta[(rec["qdom"], s)] += 1
                for s in r.get("proposed_del", []): td[(rec["qdom"], s)] += 1
            h5 = []
            for k in range(a.nperm):
                sel = make_rate_matched_selector(turns, ta, td, 954100 + k)
                rws, _ = run_arm(turns, sel, VOC, db)
                h5.append(metrics(rws, base_rows))
                if k == 0: arms["H5_RATE_MATCHED_RANDOM_seed0"] = (rws, [])
            RANDOM[model]["H5_RATE_MATCHED_RANDOM"] = h5
        ALL[model] = {nm: metrics(rws, base_rows) for nm, (rws, _) in arms.items()}
        ALL[model]["_rows"] = {nm: rws for nm, (rws, _) in arms.items()}
        GATES[model] = g
        for nm, (_, per) in arms.items():
            for p in per: PERTURN.append({"arm": nm, **p})
    json.dump({"gates": GATES}, open(OUTDIR / "_gates.json", "w"), indent=1)
    # Table 30: per arm and model the metrics of metrics(); the random arms also as the mean over their draws
    summary = {m: {nm: v for nm, v in arms_.items() if nm != "_rows"} for m, arms_ in ALL.items()}
    for m, rnd in RANDOM.items():
        for nm, draws in rnd.items():
            summary[m][nm + "_mean_of_draws"] = {k: float(np.mean([d[k] for d in draws])) for k in draws[0] if isinstance(draws[0][k], (int, float))}
    json.dump(summary, open(OUTDIR / "SELECTOR_ATTRIBUTION.json", "w"), indent=1, default=float)
    for m, arms_ in summary.items():
        for nm, v in arms_.items():
            print(f"  {m:8s} {nm:38s} " + "  ".join(f"{k} {v[k]:.3f}" for k in ("exact_gw", "db_gw") if isinstance(v.get(k), (int, float))), flush=True)
    return ALL, GATES, PERTURN, RANDOM


if __name__ == "__main__":
    main()
