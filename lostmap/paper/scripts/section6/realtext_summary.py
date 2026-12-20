#!/usr/bin/env python
"""Human-authored dialogues, fixed histories (Section 6.4, Table 40): Base LM against SAC-P on every turn.

Reads the per-turn rows of realtext_replay.py (results/section6/realtext/<model>/<arm>/realtext_shard*.json) and the
population (REALTEXT_POPULATION.json); every model must cover every turn of the population. Both queries of a turn
are scored again with the corrected scorer: exact-query accuracy (the executed constraints of the turn's domain
equal the reference after dontcare is removed) and database equivalence (same, non-empty set of entities as the
reference). Per turn the values are averaged over the models, then over turns. Also: a correct Base LM draft
turned incorrect ("broken") and the share of turns the controller edits. Intervals: 2,000 dialogue-clustered
bootstrap draws (seed 954100); a draw resamples dialogues with replacement and weights their turns.
Terminal task success is not defined here (nothing is rolled out).
usage: realtext_summary.py MODEL [MODEL ...] [--arm BASE_SAC] [--out results/section6/realtext/REALTEXT_SUMMARY.json]
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1] / "breakpoint"))
import bp_common as C
import s53_run as S
SC = S.SC; PP, CN, E7 = C.PP, C.CN, C.E7
R = C.R; RT = R / "results/section6/realtext"; NB, SEED = 2000, 954100
pct = lambda b: [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    args = sys.argv[1:]
    arm = args.pop(args.index("--arm") + 1) if "--arm" in args else "BASE_SAC"
    if "--arm" in args: args.remove("--arm")
    out = Path(args.pop(args.index("--out") + 1)) if "--out" in args else RT / "REALTEXT_SUMMARY.json"
    if "--out" in args: args.remove("--out")
    models = args; DB = PP.load_db()
    POP = {x["step_id"]: x for x in json.load(open(RT / "REALTEXT_POPULATION.json"))}
    rows = {m: {r["step_id"]: r for f in glob.glob(str(RT / m / arm / "realtext_shard*.json")) for r in json.load(open(f))["rows"]} for m in models}
    ids = sorted(set.intersection(*[set(v) for v in rows.values()]))
    complete = all(set(v) == set(POP) for v in rows.values())
    dial = np.array([i.split("#")[0] for i in ids]); u, inv = np.unique(dial, return_inverse=True)
    rng = np.random.default_rng(SEED); W = np.zeros((NB, len(u)))
    for b in range(NB): np.add.at(W[b], rng.choice(np.arange(len(u)), size=len(u), replace=True), 1)
    nd = np.bincount(inv).astype(float)
    ci = lambda x: [float(x.mean()), *pct(W @ np.bincount(inv, weights=x) / (W @ nd))]
    refn = {i: {(h.get("name") or "").lower() for h in PP.query(DB, POP[i]["domain"], SC.normalize(POP[i]["gold"]))} for i in ids}
    V = {}
    for m in models:
        o = {k: [] for k in ("be", "se", "bd", "sd", "ed")}
        for i in ids:
            r = rows[m][i]; g, dom = SC.normalize(r["gold"]), r["domain"]
            for a, text in (("b", r["base_text"]), ("s", r.get("sac_text") or r["base_text"])):
                q, raw = CN.parse_query_v2(text); e = S.execq(q, raw, dom)
                o[a + "e"].append(int(q == dom and SC.normalize(e) == g))
                names = E7.db_block(DB, q, raw)[1]; o[a + "d"].append(int(bool(names) and set(names) == refn[i]))
            o["ed"].append(int(bool(r.get("changed"))))
        V[m] = {k: np.array(v, float) for k, v in o.items()}
    A = {k: np.mean([V[m][k] for m in models], 0) for k in ("be", "se", "bd", "sd", "ed")}
    brk = np.mean([(V[m]["be"] == 1) & (V[m]["se"] == 0) for m in models], 0)
    res = {"models": models, "arm": arm, "turns": len(ids), "dialogues": len(u), "covers_population": complete,
           "exact": {"base": ci(A["be"]), "sac": ci(A["se"]), "diff": ci(A["se"] - A["be"])},
           "db": {"base": ci(A["bd"]), "sac": ci(A["sd"]), "diff": ci(A["sd"] - A["bd"])},
           "broken": ci(brk), "edited": ci(A["ed"]),
           "per_model": {m: {k: float(V[m][k].mean()) for k in ("be", "se", "bd", "sd", "ed")} for m in models}}
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1))
    f = lambda v: f"{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]"
    print(f"{len(ids)} turns, {len(u)} dialogues, models {models}{'' if complete else ' (partial population)'}")
    for k in ("exact", "db"): print(f"  {k:6s} base {f(res[k]['base'])}  SAC-P {f(res[k]['sac'])}  difference {f(res[k]['diff'])}")
    print(f"  broken {f(res['broken'])}  edited {f(res['edited'])}")


if __name__ == "__main__":
    main()
