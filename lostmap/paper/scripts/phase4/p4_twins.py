#!/usr/bin/env python
"""Phase-IV twin construction: fixed-prefix counterfactual dialogue twins for the stale-source test.

DESIGN. Each pair shares a BYTE-IDENTICAL prefix containing two mentions of the SAME slot at two fixed
positions, plus one mention of a second slot used as the matched unrelated control:

    U0  I am looking for a {V1} {DOMW} .                 <- P1, the TARGET span (value V1)
    S1  I can help with that . What area of town do you prefer ?
    U2  I would like it to be in the {AREA} .            <- UNRELATED span (value AREA, different slot)
    S3  Noted . Is there anything else you would like to change ?
    U4  On second thought , make it {V2} instead .       <- P2 (value V2, same slot as P1)
    S5  Understood . I have made a note of that .

Only the final user turn, the UPDATE CUE, differs between the twins, and it decides which of the two
historical mentions is currently binding:

    stale   U6  Yes , please apply that last change and use my new {SNAME} .    -> binding = V2, P1 is STALE
    current U6  No , please ignore that last change and keep my first {SNAME} . -> binding = V1, P1 is CURRENT

So the TARGET span is the SAME lexical content at the SAME token positions in both twins (the prefix is
identical up to and including S5), and its binding status is the only thing that moves. That is what makes
the interaction statistic a within-source contrast rather than a between-item one.

NO BELIEF STATE IS EVER CONSTRUCTED OR SHOWN. The model sees dialogue only, then the frozen E7 SEARCH step.
Gold is computed here for offline labelling and scoring; it never enters a prompt.

ELIGIBILITY. A candidate pair is kept only if, against the frozen MultiWOZ database,
  q(V1, AREA) and q(V2, AREA) are both NON-EMPTY and return DIFFERENT name sets.
Otherwise the primary endpoint and DB equivalence cannot distinguish the two readings.

Character offsets of every maskable span are recorded here, in the coordinate system of `context_text`, so
token spans can be resolved per model without re-deriving the text.
"""
import hashlib, json, sys
from pathlib import Path
import importlib.util as iu

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]


def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m
    s.loader.exec_module(m); return m


SI = _L("storeI", R / "scripts" / "v2_store_e2e.py")
E7, NT, PP, CN = SI.E7, SI.NT, SI.PP, SI.CN
S0 = _L("stage0", R / "scripts" / "phase3" / "stage0_audit.py")

PRE = SI.PRE                      # "[DIALOGUE]\n"
QUERY_STEP = E7.QUERY_STEP        # frozen SEARCH step, byte-identical to Track D

DOMW = {"restaurant": "restaurant", "hotel": "hotel"}
SNAME = {"pricerange": "price range", "food": "food type", "area": "area"}

# The fixed prefix. Roles alternate U/S exactly as in the Track D rollout transcript format.
PREFIX = [
    ("User",   "I am looking for a {V1} {DOMW} ."),
    ("System", "I can help with that . What area of town do you prefer ?"),
    ("User",   "I would like it to be in the {AREA} ."),
    ("System", "Noted . Is there anything else you would like to change ?"),
    ("User",   "On second thought , make it {V2} instead ."),
    ("System", "Understood . I have made a note of that ."),
]
CUE = {
    "stale":   "Yes , please apply that last change and use my new {SNAME} .",
    "current": "No , please ignore that last change and keep my first {SNAME} .",
}
# Non-value words inside USER turns, offered as RANDOM-MASK candidates. Role-matched to the TARGET span
# (always a user turn) and never a slot value, a slot name, or part of the cue.
RANDOM_WORDS = ["looking", "second", "thought", "instead", "would"]

# Slots under test and the slot held fixed as the unrelated control.
UNRELATED_SLOT = "area"
TARGETS = [("restaurant", "pricerange"), ("restaurant", "food"), ("hotel", "pricerange")]
MAX_FOOD = 10          # cap the food value space so no single cell dominates the pair set
SEED = 940711


def _mk(dom, slot, v1, v2, area, arm):
    """Render one twin and return its text plus char offsets of every maskable span."""
    parts, offs = [], {}
    cur = len(PRE)
    text = PRE
    rows = [(r, t.format(V1=v1, V2=v2, AREA=area, DOMW=DOMW[dom])) for r, t in PREFIX]
    rows.append(("User", CUE[arm].format(SNAME=SNAME[slot])))
    for i, (role, body) in enumerate(rows):
        line = f"{role}: {body}"
        base = cur + len(role) + 2
        if i == 0:
            j = body.index(v1); offs["P1"] = (base + j, base + j + len(v1))
        if i == 2:
            j = body.index(area); offs["UNREL"] = (base + j, base + j + len(area))
        if i == 4:
            j = body.index(v2); offs["P2"] = (base + j, base + j + len(v2))
        if role == "User" and i < 6:
            for w in RANDOM_WORDS:
                j = body.find(w)
                if j >= 0:
                    offs.setdefault("RAND_" + w, (base + j, base + j + len(w)))
        text += line + "\n"
        cur += len(line) + 1
        parts.append(line)
    text = text[:-1]                       # drop the trailing newline; context is "\n".join(lines)
    q0 = len(text)                         # char index where the SEARCH step begins
    ctx = text + QUERY_STEP
    for k, (a, b) in offs.items():
        assert ctx[a:b] in (v1, v2, area) or k.startswith("RAND_"), (k, ctx[a:b])
    return {"context_text": ctx, "query_step_char": q0, "offsets": offs, "lines": parts}


def build_pairs():
    """Deterministic, database-filtered twin pairs. Returns a list of dicts, sorted and hashable."""
    db = PP.load_db()
    space = S0.db_value_space()
    import random
    rng = random.Random(SEED)
    areas = sorted(space.get(("restaurant", "area"), set()) | space.get(("hotel", "area"), set()))
    pairs = []
    for dom, slot in TARGETS:
        vals = sorted(space.get((dom, slot), set()))
        vals = [v for v in vals if v and " " not in v and v.isalpha()]
        if slot == "food":
            vals = sorted(vals)[:MAX_FOOD]
        for v1 in vals:
            for v2 in vals:
                if v1 == v2:
                    continue
                for area in areas:
                    g1 = {slot: v1, UNRELATED_SLOT: area}
                    g2 = {slot: v2, UNRELATED_SLOT: area}
                    n1 = {(h.get("name") or "").lower() for h in PP.query(db, dom, g1)}
                    n2 = {(h.get("name") or "").lower() for h in PP.query(db, dom, g2)}
                    if not n1 or not n2 or n1 == n2:
                        continue
                    pid = f"{dom}.{slot}.{v1}.{v2}.{area}"
                    rec = {"pair_id": pid, "domain": dom, "slot": slot, "v1": v1, "v2": v2,
                           "area": area,
                           "gold": {"stale": dict(g2), "current": dict(g1)},
                           "binding_value": {"stale": v2, "current": v1},
                           "stale_value": {"stale": v1, "current": v2},
                           "db_names": {"stale": sorted(n2), "current": sorted(n1)}}
                    for arm in ("stale", "current"):
                        rec[arm] = _mk(dom, slot, v1, v2, area, arm)
                    # the fixed prefix must be byte-identical up to the cue
                    a, b = rec["stale"]["lines"], rec["current"]["lines"]
                    assert a[:6] == b[:6], pid
                    assert rec["stale"]["offsets"]["P1"] == rec["current"]["offsets"]["P1"], pid
                    assert rec["stale"]["offsets"]["P2"] == rec["current"]["offsets"]["P2"], pid
                    assert rec["stale"]["offsets"]["UNREL"] == rec["current"]["offsets"]["UNREL"], pid
                    pairs.append(rec)
    pairs.sort(key=lambda r: r["pair_id"])
    rng.shuffle(pairs)
    return pairs


def pool_hash(pairs):
    return hashlib.sha256(json.dumps([p["pair_id"] for p in pairs], sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    ps = build_pairs()
    print(f"eligible twin pairs: {len(ps)}")
    print(f"pool hash: {pool_hash(ps)}")
    import collections
    c = collections.Counter((p["domain"], p["slot"]) for p in ps)
    for k, v in sorted(c.items()):
        print(f"  {k[0]:<11} {k[1]:<11} {v}")
    p = ps[0]
    print("\n--- example pair", p["pair_id"], "---")
    for arm in ("stale", "current"):
        print(f"[{arm}] gold={p['gold'][arm]}  binding={p['binding_value'][arm]}  stale_val={p['stale_value'][arm]}")
        print(p[arm]["context_text"][:600].replace(QUERY_STEP, "<<QUERY_STEP>>"))
        print("  offsets:", {k: v for k, v in p[arm]["offsets"].items() if not k.startswith("RAND_")})
        print()
