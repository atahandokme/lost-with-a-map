#!/usr/bin/env python
"""Phase-III STAGE 0: transition-label audit on DEV-TUNE (CPU only, no model).

Implements PREREG_PHASE3_DEV section 2. Reads the OM reference trajectories on the development pool, derives
gold turn-level transitions M_{t-1} -> M_t, classifies every changed slot, and reports how the gold value
relates to the user's text. Nothing is designed before this runs.

Gold state M_t is the per-turn `gold` field of the reference trace, which the frozen Phase-II rollout writes as
the canonical belief state for the active domain (NT.canon, restricted to PP.CONSTRAIN[domain]). M_{-1} is
empty.

Reported in three blocks:
  1. counts, rates and design relevance, one row per audited quantity;
  2. mutation density, the partition of turns by |Delta_t|, a separate block because its denominator is turns
     and not operations;
  3. the mutation rows broken down per domain.slot, with the four lexical-support categories, to show whether
     the difficulty is broad or driven by a few slots.

DEV-CONFIRM is not analyzed here. The frozen 500-goal pool is not read.
"""
import json, sys, re, collections
from pathlib import Path
import importlib.util as iu

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]


def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m


E7 = _L("e7c", R / "scripts" / "v2_e7c_closedloop.py")
NT = _L("nt", R / "scripts" / "v2_nat_toy.py")
CN = _L("cn", R / "scripts" / "v2_canon.py")
PP = E7.PP
P3 = R / "results" / "state_io" / "phase3_qwen"
# The development split is only needed by the audit functions below that read SPLIT; importing this module for
# db_value_space() (the matched validity pairs of Section 4.2) must not require the file.
SPLIT = json.load(open(P3 / "DEV_SPLIT.json")) if (P3 / "DEV_SPLIT.json").exists() else None

LEX = ("exact_copy", "variant_normalization", "earlier_turn_only", "no_lexical_support")


def verbatim(text, v):
    return bool(re.search(r"\b" + re.escape(str(v).lower()) + r"\b", str(text).lower()))


def db_value_space():
    """Observed canonical values per (domain, slot) in the frozen database: the enumerable value space."""
    db = PP.load_db()
    space = collections.defaultdict(set)
    for dom in E7.DOMAINS:
        entries = db.get(dom) if isinstance(db, dict) else None
        if entries is None:
            continue
        for e in entries:
            if not isinstance(e, dict):
                continue
            for slot in PP.CONSTRAIN[dom]:
                v = e.get(slot)
                if isinstance(v, (str, int, float)) and str(v).strip():
                    space[(dom, slot)].add(NT.canon(v))
    return space


def transitions(trace):
    """Gold Delta_t over the union of M_{t-1} and M_t, per PREREG_PHASE3_DEV section 2."""
    out, prev = [], {}
    for rec in trace:
        cur = rec.get("gold")
        if cur is None:
            continue
        ops = []
        for slot in sorted(set(prev) | set(cur)):
            if slot in cur and slot not in prev:
                ops.append({"op": "SET", "kind": "new", "slot": slot, "value": cur[slot], "old": None})
            elif slot in cur and slot in prev and cur[slot] != prev[slot]:
                ops.append({"op": "SET", "kind": "correction", "slot": slot, "value": cur[slot], "old": prev[slot]})
            elif slot in prev and slot not in cur:
                ops.append({"op": "CLEAR", "kind": "removal", "slot": slot, "value": None, "old": prev[slot]})
            else:
                ops.append({"op": "KEEP", "kind": "unchanged", "slot": slot, "value": cur[slot], "old": prev[slot]})
        out.append({"t": rec["t"], "user": rec.get("user", ""), "prev": dict(prev), "cur": dict(cur), "ops": ops})
        prev = dict(cur)
    return out


def lex_class(user, earlier_users, value):
    """How the gold value relates to the user's text. Fixed before any writer exists."""
    if verbatim(user, value):
        return "exact_copy"
    if NT.says(user, value):
        return "variant_normalization"
    if any(NT.says(u, value) for u in earlier_users):
        return "earlier_turn_only"
    return "no_lexical_support"


def pct(n, d):
    return (n / d) if d else 0.0


def main():
    # Corrected reference trajectories (PREREG_STATE_IO_PHASE2_CORRECTED) are the governing labels. The
    # superseded defective run is kept under SUPERSEDED_stage0_v1/ and is not read here.
    refs = sorted((P3 / "dev_ref_v2").glob("ref_OM_qwen7b_dev_shard*of*.json"))
    if not refs:
        raise SystemExit("no corrected reference trajectories under results/state_io/phase3_qwen/dev_ref_v2/")
    goals, metas = [], []
    for f in refs:
        d = json.load(open(f)); metas.append(d["meta"]); goals.extend(d["goals"])
    tune = set(SPLIT["dev_tune"]["seeds"])
    confirm = set(SPLIT["dev_confirm"]["seeds"])
    got = {g["seed"] for g in goals}
    missing = sorted(tune - got)
    goals = [g for g in goals if g["seed"] in tune]

    space = db_value_space()
    C = collections.Counter()
    per_ds = collections.defaultdict(collections.Counter)          # (domain, slot) -> counts
    gold_values = collections.defaultdict(set)
    val_diff = collections.Counter()
    density = collections.Counter()
    ontology, examples = [], collections.defaultdict(list)
    n_turns = 0
    per_goal = []

    for g in goals:
        dom = g["domain"]
        tr = transitions(g["trace"])
        users = []
        g_sets = g_clears = 0
        for turn in tr:
            n_turns += 1
            users.append(turn["user"])
            mutations = [o for o in turn["ops"] if o["op"] in ("SET", "CLEAR")]
            density[min(len(mutations), 2)] += 1
            if len(mutations) >= 1:
                C["turns_with_mutation"] += 1
            if len(mutations) > 1:
                C["turns_multi_mutation"] += 1
            if not mutations:
                C["turns_empty_delta"] += 1
            C["n_mutations"] += len(mutations)
            for o in turn["ops"]:
                key = o["op"] if o["op"] != "SET" else f"SET_{o['kind']}"
                C[key] += 1
                per_ds[(dom, o["slot"])][key] += 1
                if o["op"] == "SET":
                    g_sets += 1
                    gold_values[(dom, o["slot"])].add(o["value"])
                    if o["slot"] not in PP.CONSTRAIN[dom]:
                        C["schema_violations"] += 1
                        ontology.append({"issue": "slot_outside_domain_schema", "domain": dom, "slot": o["slot"],
                                         "value": o["value"], "seed": g["seed"], "t": turn["t"]})
                    elif (dom, o["slot"]) in space and o["value"] not in space[(dom, o["slot"])]:
                        C["schema_violations"] += 1
                        ontology.append({"issue": "value_outside_db_value_space", "domain": dom, "slot": o["slot"],
                                         "value": o["value"], "seed": g["seed"], "t": turn["t"]})
                    cls = lex_class(turn["user"], users[:-1], o["value"])
                    C[cls] += 1
                    per_ds[(dom, o["slot"])][cls] += 1
                    val_diff[f"{cls}|{o['kind']}"] += 1
                    if len(examples[cls]) < 12:
                        examples[cls].append({"seed": g["seed"], "t": turn["t"], "slot": o["slot"],
                                              "value": o["value"], "old": o["old"], "kind": o["kind"],
                                              "user": turn["user"][:220]})
                elif o["op"] == "CLEAR":
                    g_clears += 1
                    if len(examples["CLEAR"]) < 12:
                        examples["CLEAR"].append({"seed": g["seed"], "t": turn["t"], "slot": o["slot"],
                                                  "old": o["old"], "user": turn["user"][:220]})
        # a domain leak is gold state naming a slot outside the goal's own domain schema
        for turn in tr:
            for s in turn["cur"]:
                if s not in PP.CONSTRAIN[dom]:
                    C["domain_leaks"] += 1
                    break
        per_goal.append({"seed": g["seed"], "domain": dom, "turns": len(tr), "sets": g_sets, "clears": g_clears,
                         "final_state_size": len(tr[-1]["cur"]) if tr else 0})

    n_set = C["SET_new"] + C["SET_correction"]
    C_exact = pct(C["exact_copy"], n_set)
    C_variant = pct(C["exact_copy"] + C["variant_normalization"], n_set)

    rows = [
        ("SET-new", C["SET_new"], pct(C["SET_new"], n_turns), "per turn", "How often state acquisition is required"),
        ("SET-correction / overwrite", C["SET_correction"], pct(C["SET_correction"], n_turns), "per turn",
         "How central explicit overwrite is"),
        ("CLEAR", C["CLEAR"], pct(C["CLEAR"], n_turns), "per turn", "Whether CLEAR deserves modeling capacity"),
        ("KEEP", C["KEEP"], pct(C["KEEP"], n_turns), "per turn", "Base-rate / class-imbalance context"),
        ("Empty-delta turns", C["turns_empty_delta"], pct(C["turns_empty_delta"], n_turns), "of turns",
         "How often the writer should do nothing"),
        ("Turns with >= 1 mutation", C["turns_with_mutation"], pct(C["turns_with_mutation"], n_turns), "of turns",
         "Actual frequency of nontrivial WRITE"),
        ("Turns with > 1 mutation", C["turns_multi_mutation"], pct(C["turns_multi_mutation"], n_turns), "of turns",
         "Whether multi-operation decoding matters"),
        ("Gold SET exact copy from current turn", C["exact_copy"], pct(C["exact_copy"], n_set), "of gold SETs",
         "Simple extraction ceiling"),
        ("Gold SET normalized variant in current turn", C["variant_normalization"],
         pct(C["variant_normalization"], n_set), "of gold SETs", "Need for canonicalization"),
        ("Gold SET supported only by earlier turn", C["earlier_turn_only"], pct(C["earlier_turn_only"], n_set),
         "of gold SETs", "Whether a current-turn-only writer is structurally insufficient"),
        ("Gold SET with no lexical support", C["no_lexical_support"], pct(C["no_lexical_support"], n_set),
         "of gold SETs", "Semantic / ontology interpretation burden"),
        ("Schema violations", C["schema_violations"], pct(C["schema_violations"], n_set), "of gold SETs",
         "Dataset / interface issue"),
        ("Domain leaks", C["domain_leaks"], pct(C["domain_leaks"], len(goals)), "of goals",
         "Domain-state boundary issue"),
    ]

    out = {
        "prereg": "PREREG_PHASE3_DEV v1.0, Stage 0",
        "block": "DEV-TUNE",
        "n_goals": len(goals), "n_goals_expected": len(tune), "missing_goals": missing, "n_turns": n_turns,
        "n_gold_sets": n_set,
        "dev_confirm_analyzed": False, "dev_confirm_n": len(confirm), "frozen_test_pool_read": False,
        "reference": {"cell": "OM", "n_shards": len(refs),
                      "gold_state": "corrected (pricerange normalization)",
                      "prereg_correction": "PREREG_STATE_IO_PHASE2_CORRECTED v1.0",
                      "corrected_rollout_sha256": sorted({m["declared_change"]["corrected_rollout_sha256"]
                                                          for m in metas}),
                      "frozen_rollout_sha256": sorted({m["declared_change"]["frozen_rollout_sha256"]
                                                       for m in metas}),
                      "dev_split_sha256": sorted({m["dev_split_sha256"] for m in metas})},
        "audit_rows": [{"audit": r[0], "count": r[1], "rate": r[2], "denominator": r[3], "relevance": r[4]}
                       for r in rows],
        "operation_counts": dict(C),
        "mutation_density": {"P_delta_0": pct(density[0], n_turns), "P_delta_1": pct(density[1], n_turns),
                             "P_delta_ge2": pct(density[2], n_turns),
                             "n_delta_0": density[0], "n_delta_1": density[1], "n_delta_ge2": density[2],
                             "mean_mutations_per_turn": pct(C["n_mutations"], n_turns)},
        "ceilings": {"C_exact": C_exact, "C_variant": C_variant,
                     "earlier_turn_only": pct(C["earlier_turn_only"], n_set),
                     "no_lexical_support": pct(C["no_lexical_support"], n_set)},
        "per_domain_slot": {f"{d}.{s}": dict(c, n_distinct_values=len(gold_values[(d, s)]))
                            for (d, s), c in sorted(per_ds.items(), key=lambda x: -sum(x[1].values()))},
        "gold_values_per_slot": {f"{d}.{s}": sorted(v) for (d, s), v in sorted(gold_values.items())},
        "value_difficulty_by_kind": dict(val_diff),
        "ontology_issues": {"n": len(ontology),
                            "by_issue": dict(collections.Counter(o["issue"] for o in ontology)),
                            "examples": ontology[:25]},
        "examples": dict(examples),
        "per_goal": per_goal,
    }
    (P3 / "STAGE0_AUDIT.json").write_text(json.dumps(out, indent=1))

    # ---- markdown report --------------------------------------------------------------------------------
    L = []
    L.append("# Phase-III Stage 0: transition-label audit (DEV-TUNE)\n")
    L.append(f"Reference trajectories: the Phase-II OM cell on the development pool with the CORRECTED gold "
             f"state (PREREG_STATE_IO_PHASE2_CORRECTED v1.0), {len(refs)} shards. The rollout differs from "
             f"frozen `v2_state_io_e2e.py` by exactly the declared pricerange normalization "
             f"(`{out['reference']['frozen_rollout_sha256'][0][:16]}` -> "
             f"`{out['reference']['corrected_rollout_sha256'][0][:16]}`).")
    L.append(f"Goals {len(goals)} of {len(tune)}, turns {n_turns}, gold SETs {n_set}. "
             f"DEV-CONFIRM ({len(confirm)} goals) not analyzed. The frozen 500-goal pool was not read.\n")

    L.append("\n## 1. Counts\n")
    L.append("| Audit | Count | % / rate | Design relevance |")
    L.append("|---|---|---|---|")
    for name, n, r, den, rel in rows:
        L.append(f"| {name} | {n} | {r:.3f} {den} | {rel} |")

    L.append("\n## 2. Mutation density\n")
    L.append("A partition of turns by the number of slot mutations in the gold delta, so these three rows sum "
             "to 1. The denominator is turns, not operations, which is why this is not folded into the rates "
             "above.\n")
    L.append("| Quantity | Count | Share of turns |")
    L.append("|---|---|---|")
    L.append(f"| P(abs Delta_t = 0) | {density[0]} | {pct(density[0], n_turns):.3f} |")
    L.append(f"| P(abs Delta_t = 1) | {density[1]} | {pct(density[1], n_turns):.3f} |")
    L.append(f"| P(abs Delta_t >= 2) | {density[2]} | {pct(density[2], n_turns):.3f} |")
    L.append(f"\nMean mutations per turn {pct(C['n_mutations'], n_turns):.3f}. "
             f"Of the {C['turns_with_mutation']} turns that mutate at all, "
             f"{pct(C['turns_multi_mutation'], C['turns_with_mutation']):.3f} carry more than one operation.\n")

    L.append("\n## 3. Current-turn lexical ceiling\n")
    L.append(f"- `C_exact` = {C_exact:.3f}: the gold canonical value appears literally in u_t.")
    L.append(f"- `C_variant` = {C_variant:.3f}: literally, or as a frozen recognized wording variant in u_t.")
    L.append(f"- earlier-turn-only = {pct(C['earlier_turn_only'], n_set):.3f}: the value is absent from u_t but "
             f"present in some earlier user turn.")
    L.append(f"- no lexical support = {pct(C['no_lexical_support'], n_set):.3f}: the value appears in no user "
             f"turn so far and must be inferred.\n")
    L.append(f"The gap `C_variant - C_exact` = {C_variant - C_exact:.3f} is what better canonicalization alone "
             f"could reach. The remaining {1 - C_variant:.3f} is evidence the pair (M_t-1, u_t) does not "
             f"contain, so it bounds any writer that sees only the previous state and the current turn, which "
             f"is the frozen Phase-I writer's input.\n")

    L.append("\n## 4. Per domain.slot\n")
    L.append("| domain.slot | SET-new | SET-corr | CLEAR | KEEP | distinct values | exact | variant | earlier | none |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for (d, s), c in sorted(per_ds.items(), key=lambda x: -(x[1]["SET_new"] + x[1]["SET_correction"] + x[1]["CLEAR"])):
        L.append(f"| {d}.{s} | {c['SET_new']} | {c['SET_correction']} | {c['CLEAR']} | {c['KEEP']} | "
                 f"{len(gold_values[(d, s)])} | {c['exact_copy']} | {c['variant_normalization']} | "
                 f"{c['earlier_turn_only']} | {c['no_lexical_support']} |")

    L.append("\n## 5. Schema and ontology\n")
    L.append(f"Schema violations {C['schema_violations']}, domain leaks {C['domain_leaks']}, "
             f"ontology issues {len(ontology)} "
             f"({dict(collections.Counter(o['issue'] for o in ontology)) or 'none'}).\n")
    (P3 / "STAGE0_AUDIT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {P3/'STAGE0_AUDIT.md'} and {P3/'STAGE0_AUDIT.json'}")


if __name__ == "__main__":
    main()
