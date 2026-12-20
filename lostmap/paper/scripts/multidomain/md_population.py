#!/usr/bin/env python
"""Multi-domain extension, step 1: the turn populations (Appendix E.6, Table 43).

  md_population.py [--smoke]

Every MultiWOZ 2.2 user turn with at least one constraint in an executable domain (hotel, restaurant, attraction), per
split, from data/bs1_belief_state/steps.jsonl (Section 5 step multiwoz_turns). A turn is multi-domain when two or more
executable domains are active. The test split is the 4,490 single-domain turns of the human-authored replay
(REALTEXT_POPULATION.json, checked when present) plus the 1,686 multi-domain turns of Table 43. target is the reference
multi-line query (dontcare omitted, domains and slots in canonical order); roundtrip says it scores exact against
itself. Full run: train 46,809, dev 6,219, test 6,176 turns; the files are checked against the paper's checksums.
--smoke keeps the first 40 train, 20 dev and 10 test dialogues (a pipeline check, not the paper's population).
Writes results/multidomain/md_{train,dev,test}.jsonl and MANIFESTS.json.
"""
import collections, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import md_common as M
from realtext_build import gold_for, EXEC_DOMS, STEPS

FROZEN = {"train": "2be56b7fb7f19ab42ed48a99ce085d63cf0701e5943f8909cc263bcb0cac689d",
          "dev": "221a8c549378f906fe816dcf9feaa49419ad816284613a9137776f553063769b",
          "test": "28038d6f20567f53773b38696a96ca1eebe5a1543c5fdc7ab89b394c8d211392"}
SMOKE = {"train": 40, "dev": 20, "test": 10}


def main():
    smoke = "--smoke" in sys.argv[1:]
    DB = M.PP.load_db(); M.OUT.mkdir(parents=True, exist_ok=True); rows = collections.defaultdict(list); st = collections.Counter(); seen = collections.defaultdict(list)
    for l in open(STEPS):
        r = json.loads(l); sp = r["split"]
        if smoke:
            if r["dialogue"] not in seen[sp]:
                if len(seen[sp]) >= SMOKE[sp]: continue
                seen[sp].append(r["dialogue"])
        st[sp, "all"] += 1
        golds = {d: gold_for(r["slot_values"], d) for d in EXEC_DOMS}; golds = {d: g for d, g in golds.items() if g}
        if not golds: st[sp, "no_exec"] += 1; continue
        Rq, Op = M.split_gold(golds); tgt = M.serialize(Rq) or "domain: " + sorted(Op)[0]
        ok = bool(M.score_md(tgt, golds, DB)["exact"])
        st[sp, "active%d" % len(golds)] += 1; st[sp, "roundtrip_ok" if ok else "roundtrip_fail"] += 1
        rows[sp].append({"step_id": r["step_id"], "dialogue": r["dialogue"], "k": r["k"], "flag": "multi" if len(golds) > 1 else "single", "n_active": len(golds),
                         "active": list(golds), "golds": golds, "target": tgt, "roundtrip": ok, "context_text": r["context_text"]})
    pop = M.R / "results/section6/realtext/REALTEXT_POPULATION.json"
    if pop.exists() and not smoke:
        single = {x["step_id"] for x in json.load(open(pop))}
        if {x["step_id"] for x in rows["test"] if x["flag"] == "single"} != single:
            raise SystemExit("single-domain test turns differ from the human-authored replay population")
    info = {"mode": "smoke" if smoke else "full", "counts": {f"{a}.{b}": v for (a, b), v in sorted(st.items())}, "files": {}}
    for sp in ("train", "dev", "test"):
        p = M.OUT / f"md_{sp}.jsonl"
        with open(p, "w") as f:
            for x in rows[sp]: f.write(json.dumps(x) + "\n")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        info["files"][sp] = {"n": len(rows[sp]), "single": sum(x["flag"] == "single" for x in rows[sp]), "multi": sum(x["flag"] == "multi" for x in rows[sp]),
                             "dialogues": len({x["dialogue"] for x in rows[sp]}), "sha256": sha, "equals_paper": None if smoke else sha == FROZEN[sp]}
        print(f"{sp}: {len(rows[sp])} turns ({info['files'][sp]['multi']} multi-domain, {info['files'][sp]['dialogues']} dialogues)"
              + ("" if smoke else f", checksum {'equals' if sha == FROZEN[sp] else 'DIFFERS FROM'} the paper's"))
    json.dump(info, open(M.OUT / "MANIFESTS.json", "w"), indent=1)
    if not smoke and not all(v["equals_paper"] for v in info["files"].values()):
        raise SystemExit("the populations differ from the paper's (check the MultiWOZ 2.2 and EmoWOZ inputs of steps.jsonl)")


if __name__ == "__main__":
    main()
