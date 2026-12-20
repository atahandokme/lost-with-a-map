#!/usr/bin/env python
"""Section 5.2 step 1: natural failure phenotypes on v2 BASE test500 trajectories (CPU only, no model).

Per SEARCH turn t: gold G_t = RuleDST observed state after the user act of turn t (current domain, CONSTRAIN
slots), exactly as logged by sb_e2e.py; prior_vals = gold values of the same slot at turns < t.
Defect labels (NOT mutually exclusive):
  parse_schema    no domain, or no constraints without an explicit `domain:` key (free text / [RESPONSE])
  wrong_domain    parsed domain != goal domain
  omission        a gold slot is absent from the executable query
  extra           an executable slot absent from gold
  strict_stale    slot value says a superseded value and not the current one
  conjunction     slot value says both the superseded and the current value
  other_value     slot value says neither, or says the current value but also another value of the slot, a
                  negation of it, or a comparison the user's turns do not use (lostmap.scoring.stated_value_problem);
                  a value with an embedded constraint for another slot counts as extra
Clean phenotypes: CORRECT (executable query == gold on the goal domain), <X>_ONLY (exactly one defect family),
MIXED (>= 2). Also: DB-equivalence, surface-form-only differences, terminal success of the dialogue.
usage: bp_phenotypes.py qwen7b llama8b ... [--allow-partial]
"""
import collections, glob, json, os, re, sys
from pathlib import Path
import importlib.util as iu

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]
os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
s = iu.spec_from_file_location("vass", R / "scripts/phase6/vass.py"); VA = iu.module_from_spec(s)
sys.modules["vass"] = VA; s.loader.exec_module(VA)
NT, PP = VA.NT, VA.PP
import scorer as SC      # corrected query scorer (dontcare = no constraint)
FAM = ["omission", "extra", "strict_stale", "conjunction", "other_value", "wrong_domain", "parse_schema"]
ONLY = {"omission": "OMISSION_ONLY", "extra": "EXTRA_ONLY", "strict_stale": "STALE_ONLY",
        "conjunction": "CONJUNCTION_ONLY", "other_value": "OTHER_VALUE_ONLY",
        "wrong_domain": "WRONG_DOMAIN_ONLY", "parse_schema": "PARSE_ONLY"}


from lostmap.scoring import stated_value_problem   # noqa: E402
_VOCAB = {}


def _vocab(dom, slot):
    """The slot's values in the MultiWOZ database of the domain (yes/no for parking and internet)."""
    if (dom, slot) not in _VOCAB:
        from lostmap.query import Database
        rows = Database().tables.get(dom, [])
        vals = {str(r[slot]).strip().lower() for r in rows if r.get(slot) not in (None, "", "?")}
        _VOCAB[(dom, slot)] = sorted(vals | ({"yes", "no"} if slot in ("parking", "internet") else set()))
    return _VOCAB[(dom, slot)]


def label(g, t):
    dom = g["domain"]; con = PP.CONSTRAIN.get(dom, ()); G = SC.normalize(t["gold"])
    prior = {k: set(v) for k, v in t["prior_vals"].items()}
    q = {k: NT.canon(str(v)) for k, v in (t["qraw"] or {}).items()}
    tags, slots = set(), {}
    explicit = re.search(r"(?i)\bdomain\s*[:=]", t.get("query_text") or "") is not None
    if t["qdom"] is None or (not t["qraw"] and not explicit):
        # parse/schema failure: no domain, or no constraints AND no explicit `domain:` key (the frozen parser's
        # domain-word fallback would otherwise turn a free-text "[RESPONSE] ... restaurants" into an empty query).
        # An explicit "domain: X" with zero constraints is a valid EMPTY query.
        tags.add("parse_schema")
    elif t["qdom"] != dom:
        tags.add("wrong_domain")
    else:
        nat = {k: v for k, v in q.items() if k in con}
        for k, v in G.items():
            if k not in nat:
                tags.add("omission"); slots[k] = "omission"; continue
            if nat[k] == v or NT.says(nat[k], v) and not any(NT.says(nat[k], o) for o in prior.get(k, set()) - {v}):
                # semantic eligibility (lostmap.scoring.stated_value_problem): a value that names the current
                # value but also another value, an embedded constraint, a negation or an unsupported qualifier
                why = None if nat[k] == v else stated_value_problem(
                    k, nat[k], v, _vocab(dom, k), [x["user"] for x in g["turns"] if x["t"] <= t["t"]])
                if why is None:
                    slots[k] = "current"; continue
                f = "extra" if why == "embedded constraint" else "other_value"
                tags.add(f); slots[k] = why.replace(" ", "_"); continue
            old = prior.get(k, set()) - {v}
            sn, so = NT.says(nat[k], v), any(NT.says(nat[k], o) for o in old)
            f = "conjunction" if (sn and so) else "strict_stale" if so else "other_value"
            tags.add(f); slots[k] = f
        for k in nat:
            if k not in G: tags.add("extra"); slots[k] = "extra"
    ph = "CORRECT" if not tags else (ONLY[next(iter(tags))] if len(tags) == 1 else "MIXED")
    return tags, ph, slots


def main():
    out = {}; partial = "--allow-partial" in sys.argv      # small runs: any number of shards and goals
    for m in [x for x in sys.argv[1:] if not x.startswith("--")]:
        fs = sorted(glob.glob(str(R / f"results/source_binding_v2/e2e/{m}/test500/BASE_a0_b0_shard*of8.json")))
        if len(fs) < 8 and not partial: print(f"{m}: BASE test500 incomplete ({len(fs)}/8 shards)"); continue
        G_ = [g for f in fs for g in json.load(open(f))["goals"]]
        assert len(G_) == 500 or partial
        fam, ph, rows = collections.Counter(), collections.Counter(), []
        for g in G_:
            for t in g["turns"]:
                tags, p, slots = label(g, t)
                for x in tags: fam[x] += 1
                ph[p] += 1
                rows.append({"seed": g["seed"], "t": t["t"], "phenotype": p, "defects": sorted(tags), "slots": slots,
                             "db_equiv": t["db_equiv"], "query_exact": t["query_exact"], "success": g["success"]})
        n = len(rows)
        out[m] = {"goals": len(G_), "success": sum(g["success"] for g in G_), "turns": n, "defect_families": dict(fam),
                  "phenotypes": dict(ph), "db_equiv": sum(r["db_equiv"] for r in rows)}
        od = R / "results/breakpoint_v2"; od.mkdir(exist_ok=True)
        with open(od / f"PHENOTYPES_{m}.jsonl", "w") as fo:
            for r in rows: fo.write(json.dumps(r) + "\n")
        print(f"\n{m}: {len(G_)} goals, success {out[m]['success']}, {n} SEARCH turns, DB-equiv {out[m]['db_equiv']/n:.3f}")
        print("  defect families (non-exclusive, % of turns): " +
              "  ".join(f"{k} {fam[k]} ({fam[k]/n:.1%})" for k in FAM))
        print("  clean phenotypes: " + "  ".join(f"{k} {v}" for k, v in ph.most_common()))
    json.dump(out, open(R / "results/breakpoint_v2/PHENOTYPE_COUNTS.json", "w"), indent=1)


if __name__ == "__main__":
    main()
