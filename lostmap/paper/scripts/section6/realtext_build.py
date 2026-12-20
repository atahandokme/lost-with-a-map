#!/usr/bin/env python
"""Build the real-human-text evaluation population from MultiWOZ 2.2 test dialogues, and measure
how much of the gold state the frozen evidence resolver can even find in human phrasing.

Motivation: every Section 6 closed-loop result uses ConvLab's template user NLG. This population
replaces the simulator with actual MultiWOZ test turns, so the Base LM drafts a SEARCH query from
human user turns AND wizard-written system turns. That is a double distribution shift relative to
the closed loop, not only a user-phrasing shift, and it is the honest test of transfer.

No task success is computable here: nothing is rolled out. This is a query-level evaluation only.

Multi-domain care: a MultiWOZ dialogue can carry train/taxi constraints alongside an executable
domain. A single SEARCH query names one domain, so items are restricted to turns whose gold state
constrains exactly one of {hotel, restaurant, attraction}; turns constraining two or more are
excluded and counted, because scoring them against one domain would be wrong either way.

This script is CPU-only and touches no model.
"""
import json, os, sys, collections
from pathlib import Path

os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "scripts/section6")); sys.path.insert(0, str(R / "scripts/breakpoint"))
import bp_common as C
import s6_resolve2 as RS2
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import scorer as SC      # corrected query scorer (dontcare = no constraint)
PP, NT = C.PP, C.NT
STEPS = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data")) + "/bs1_belief_state/steps.jsonl"))
OUT = R / "results/section6/realtext"
EXEC_DOMS = ["hotel", "restaurant", "attraction"]


def gold_for(sv, dom):
    """Gold constraints for `dom`, restricted to executable slots, canonicalised like the closed loop."""
    out = {}
    for k, v in sv.items():
        d, _, s = k.partition("-")
        if d != dom or s not in C.SLOTS or s not in PP.CONSTRAIN.get(dom, ()):
            continue
        val = v[0] if isinstance(v, list) else v
        val = NT.canon(str(val).strip())
        if val and val not in ("", "not mentioned", "none"):
            out[s] = val
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items, stats = [], collections.Counter()
    for line in open(STEPS):
        r = json.loads(line)
        if r["split"] != "test":
            continue
        stats["test_turns"] += 1
        golds = {d: gold_for(r["slot_values"], d) for d in EXEC_DOMS}
        active = [d for d in EXEC_DOMS if golds[d]]
        if not active:
            stats["no_executable_constraint"] += 1; continue
        if len(active) > 1:
            stats["multi_executable_domain_excluded"] += 1; continue
        dom = active[0]
        items.append({"step_id": r["step_id"], "dialogue": r["dialogue"], "k": r["k"],
                      "domain": dom, "gold": golds[dom], "context_text": r["context_text"]})
        stats["kept"] += 1
        stats["kept_" + dom] += 1

    # resolver coverage: of the gold (slot,value) pairs, how many can the frozen extractor find
    # in the visible USER text, and how many does it find with the correct value?
    cov = collections.Counter()
    per_slot = collections.defaultdict(lambda: collections.Counter())
    for it in items:
        win = it["context_text"].split("\n")[-C.E7.CTX:]
        for s, gv in SC.normalize(it["gold"]).items():
            cov["gold_pairs"] += 1; per_slot[s]["gold"] += 1
            ev = RS2.evidence(it["domain"], s, win)
            if not ev:
                cov["no_evidence"] += 1; per_slot[s]["none"] += 1; continue
            cov["some_evidence"] += 1; per_slot[s]["some"] += 1
            if any(RS2.same(e["value"], gv) for e in ev):
                cov["value_found"] += 1; per_slot[s]["found"] += 1
                if RS2.same(ev[-1]["value"], gv):
                    cov["latest_is_correct"] += 1; per_slot[s]["latest"] += 1
            else:
                cov["evidence_but_wrong_value"] += 1; per_slot[s]["wrong"] += 1

    json.dump(items, open(OUT / "REALTEXT_POPULATION.json", "w"))
    rep = {"population": dict(stats), "resolver_coverage": dict(cov),
           "per_slot": {s: dict(v) for s, v in sorted(per_slot.items())},
           "note": "coverage is measured on visible USER turns only, the same window the "
                   "controller reads; it bounds what historical value resolution can achieve "
                   "on human text regardless of the structural readout."}
    json.dump(rep, open(OUT / "RESOLVER_COVERAGE.json", "w"), indent=1)

    g = cov["gold_pairs"]
    print(f"  test turns scanned           {stats['test_turns']}")
    print(f"  no executable constraint     {stats['no_executable_constraint']}")
    print(f"  multi-domain excluded        {stats['multi_executable_domain_excluded']}")
    print(f"  KEPT                         {stats['kept']}  "
          f"(hotel {stats['kept_hotel']}, restaurant {stats['kept_restaurant']}, attraction {stats['kept_attraction']})")
    print(f"\n  gold (slot,value) pairs      {g}")
    for k, lab in (("no_evidence", "no evidence found        "),
                   ("evidence_but_wrong_value", "evidence, wrong value    "),
                   ("value_found", "correct value present    "),
                   ("latest_is_correct", "latest evidence correct  ")):
        print(f"  {lab} {cov[k]:6d}  {cov[k]/g:.3f}")
    print("\n  per slot (gold / latest-correct):")
    for s, v in sorted(per_slot.items(), key=lambda x: -x[1]["gold"]):
        print(f"    {s:12s} {v['gold']:5d}  {v['latest']/max(1,v['gold']):.3f}")


if __name__ == "__main__":
    main()
