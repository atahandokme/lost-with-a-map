#!/usr/bin/env python
"""Build and cache the Phase-5 natural goal universe ONCE, so every shard reads an identical, hashed list.

The enumeration is the frozen v2_store_e2e candidate order, extended past 500. The first 500 entries are
therefore exactly the Track D TEST pool: the natural universe is a strict superset, not a resample.
"""
import hashlib, json, random, sys
from pathlib import Path
import importlib.util as iu
import numpy as np

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]


def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m
    s.loader.exec_module(m); return m


SI = _L("storeI", R / "scripts" / "v2_store_e2e.py")
E7, NT, PP = SI.E7, SI.NT, SI.PP
CACHE = R / "results" / "phase5" / "universe"


def build(n):
    from convlab.policy.rule.multiwoz.policy_agenda_multiwoz import UserPolicyAgendaMultiWoz
    usr = UserPolicyAgendaMultiWoz()
    cands = []
    for sd in range(NT.SEED_BASE, NT.SEED_BASE + 400000):
        random.seed(sd); np.random.seed(sd); usr.init_session(); goal = usr.get_goal()
        if any((goal.get(d) or {}).get("book") for d in goal if isinstance(goal.get(d), dict)):
            continue
        act = [d for d in goal if isinstance(goal.get(d), dict)
               and ((goal[d].get("info") or {}) or (goal[d].get("reqt") or []))]
        if len(act) != 1 or act[0] not in E7.DOMAINS:
            continue
        dom = act[0]
        info = {k.replace(" ", ""): NT.canon(v) for k, v in ((goal[dom].get("info") or {}).items())}
        info = {k: v for k, v in info.items() if k in PP.CONSTRAIN[dom]}
        if not info or not (goal[dom].get("reqt") or []):
            continue
        cands.append({"seed": sd, "domain": dom, "info": info, "reqt": sorted(goal[dom]["reqt"])})
        if len(cands) >= n:
            break
    return cands


def load(n):
    f = CACHE / f"universe_{n}.json"
    d = json.load(open(f))
    assert len(d["goals"]) == n, f"universe size {len(d['goals'])} != {n}"
    h = hashlib.sha256(json.dumps([c["seed"] for c in d["goals"]]).encode()).hexdigest()
    assert h == d["hash"], "universe hash mismatch"
    return d["goals"], h


if __name__ == "__main__":
    n = int(sys.argv[1])
    CACHE.mkdir(parents=True, exist_ok=True)
    g = build(n)
    h = hashlib.sha256(json.dumps([c["seed"] for c in g]).encode()).hexdigest()
    (CACHE / f"universe_{n}.json").write_text(json.dumps({"n": n, "hash": h, "goals": g}))
    # identity check against the frozen Track D pool: the first 500 must reproduce its hash
    p500 = hashlib.sha256(json.dumps(sorted(c["seed"] for c in g[:500])).encode()).hexdigest()
    print(f"universe_{n}.json  hash {h[:16]}  seeds {g[0]['seed']}..{g[-1]['seed']}")
    print(f"first-500 sorted-seed hash: {p500}")
    print(f"  matches FROZEN Track D pool 07a8656b...: {p500 == '07a8656b04df728334b9a216783deeda12673891828886d2a3496b59a68890a1'}")
