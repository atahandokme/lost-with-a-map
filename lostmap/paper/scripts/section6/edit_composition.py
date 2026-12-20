#!/usr/bin/env python
"""What the controller changes, and what legality alone would change (Section 6.3, Table 34).

From closed-loop logs only (no model call):
  edit composition   on SAC-P's own search turns whose draft names the goal's domain, the executed query
                     against the Base LM draft of the same turn: deletions (a supported key of the draft is
                     gone), additions (a key that the draft lacks), replacements (same key, other value);
                     deletions of database-illegal values are counted separately.
  legality-only      on the Base LM's logged turns: drop every supported key whose value the database does not
                     know, add nothing, and score again: exact-query accuracy and database equivalence averaged
                     over each goal's turns, then goals. Also reported: the share of turns whose parsed draft
                     loses a key (an illegal value or a key the domain does not support); this share is not the
                     "Turns changed" column of Table 34.
Means over models weight the models equally. Paper: 21,591 edits on TEST1000 for the five-model panel (12,641
deletions, 4,556 of them illegal values, 8,595 additions, 355 replacements); legality-only exact .355 -> .500,
database equivalence .379 -> .552.
usage: edit_composition.py --base 'GLOB' [...] --sac 'GLOB' [...] [--out FILE]      (globs of closed_loop.py run files)
"""
import argparse, glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from lostmap.query import LEGAL_SLOTS, Database, parse_query
from lostmap import scoring

DB = Database()                      # the MultiWOZ tables shipped with the package


def supported(domain, raw):
    return {k: str(v).strip().lower() for k, v in (raw or {}).items() if k in LEGAL_SLOTS.get(domain, ())}


def goals_by_model(patterns):
    out = defaultdict(dict)
    for f in sorted(x for p in patterns for x in glob.glob(p)):
        d = json.load(open(f))
        for g in d["goals"]:
            assert g["seed"] not in out[d["meta"]["model"]], f"goal {g['seed']} twice"
            out[d["meta"]["model"]][g["seed"]] = g
    return out


def edits(goals):
    c = defaultdict(int)
    for g in goals.values():
        for t in g["turns"]:
            if not t.get("eval"): continue
            dd, dr = parse_query(t["query_text"]); ed, er = parse_query(t["executed_text"])
            if dd != g["domain"] or ed != dd: continue          # drafts that name the goal's domain
            a, b = supported(dd, dr), supported(ed, er)
            dele = [k for k in a if k not in b]; add = [k for k in b if k not in a]; rep = [k for k in a if k in b and a[k] != b[k]]
            c["deletions"] += len(dele); c["illegal_deletions"] += sum(not DB.is_legal(dd, k, a[k]) for k in dele)
            c["additions"] += len(add); c["replacements"] += len(rep); c["turns"] += 1; c["turns_changed"] += bool(dele or add or rep)
    c["edits"] = c["deletions"] + c["additions"] + c["replacements"]
    return dict(c)


def legality_only(goals):
    ex0, ex1, db0, db1, changed, turns = [], [], [], [], 0, 0
    for g in goals.values():
        e0, e1, d0, d1 = [], [], [], []
        gold_names = None
        for t in g["turns"]:
            if not t.get("eval"): continue
            dom, raw = parse_query(t["query_text"]); gold = t["gold"] or {}
            keep = {k: v for k, v in supported(dom, raw).items() if DB.is_legal(dom, k, v)} if dom in LEGAL_SLOTS else supported(dom, raw)
            turns += 1; changed += dom in LEGAL_SLOTS and keep != {k: str(v).strip().lower() for k, v in (raw or {}).items()}
            gnames = {(h.get("name") or "").lower() for h in DB.search(g["domain"], scoring.normalize(gold))}
            for cons, E, D in ((supported(dom, raw), e0, d0), (keep, e1, d1)):
                E.append(scoring.exact(dom, cons if dom == g["domain"] else {}, g["domain"], gold))
                names = DB.execute(dom, cons)[1]; D.append(int(bool(names) and set(names) == gnames))
        for src, dst in ((e0, ex0), (e1, ex1), (d0, db0), (d1, db1)):
            if src: dst.append(float(np.mean(src)))
    return {"exact_before": float(np.mean(ex0)), "exact_after": float(np.mean(ex1)), "dbeq_before": float(np.mean(db0)),
            "dbeq_after": float(np.mean(db1)), "turns_losing_a_key": changed / turns, "turns": turns, "goals": len(ex0)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", nargs="+", required=True); ap.add_argument("--sac", nargs="+", required=True); ap.add_argument("--out")
    a = ap.parse_args(); res = {"edits": {}, "legality_only": {}}
    for m, gs in sorted(goals_by_model(a.sac).items()): res["edits"][m] = edits(gs)
    for m, gs in sorted(goals_by_model(a.base).items()): res["legality_only"][m] = legality_only(gs)
    if res["edits"]:
        res["edits"]["total"] = {k: sum(v[k] for m, v in res["edits"].items()) for k in next(iter(res["edits"].values()))}
    if len(res["legality_only"]) > 1:
        res["legality_only"]["mean"] = {k: float(np.mean([v[k] for v in res["legality_only"].values()])) for k in ("exact_before", "exact_after", "dbeq_before", "dbeq_after", "turns_losing_a_key")}
    for k, v in res.items():
        for m, x in v.items(): print(f"{k:14s} {m:10s} " + "  ".join(f"{kk} {vv:.3f}" if isinstance(vv, float) else f"{kk} {vv}" for kk, vv in x.items()))
    if a.out: Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
