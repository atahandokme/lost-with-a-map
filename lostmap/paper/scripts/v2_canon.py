#!/usr/bin/env python
"""Conservative query canonicalizer, v2.

A strict superset of the frozen E7 parser. Two deterministic serialization variants are accepted in
addition to the canonical form, both of which carry fully explicit slot-value content:

  1. '=' as the slot-value separator, alongside ':'.
  2. A bare leading domain token, so 'restaurant; area=west' is not unparsable merely for lacking the
     literal 'domain:' prefix. The token must be an unambiguous member of the frozen domain synonym
     map and must be the first ';'-separated part.

Nothing else changes. The frozen synonym maps, the frozen value normalizations and the frozen
null-value vocabulary are reused verbatim. No natural-language extraction, no value inference, no
model-specific behavior, no gold-label special casing.

Relation to the frozen parser: identical except for the two accepted variants above and the single
added null literal "unspecified". The added literal means the result is NOT a strict superset: a
query stating a slot as "unspecified" previously yielded that string as a constraint and now yields
none, which is the intended correction. Both directions of divergence are measured and reported.
"""
import re, sys, hashlib
from pathlib import Path
import importlib.util as iu
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
E7 = _L("e7c_canon", R / "scripts" / "v2_e7c_closedloop.py")
SLOTKEYS, DOMSYN, VALNORM, DOMAINS = E7.SLOTKEYS, E7.DOMSYN, E7.VALNORM, E7.DOMAINS
# Frozen null vocabulary, plus the single literal "unspecified". Audited before adoption: absent
# from the gold slot-value ontology (810 values, 35 slots), absent from the MultiWOZ database (222
# entries), and absent from all 233,756 gold searchable (slot, value) pairs. It is the one-word form
# of the already-frozen "not specified". No other synonym or normalization is added.
NULLV = ("any", "none", "n/a", "unknown", "not specified", "not mentioned", "unspecified")
DOMKEYS = ("domain", "type of place", "category", "service")

def parse_query_v2(txt):
    dom, cons = None, {}
    parts = re.split(r"[;\n]", txt.lower())
    for i, part in enumerate(parts):
        p = part.strip()
        if not p: continue
        # variant 2: a bare leading domain token, unambiguous and in first position
        if i == 0 and ":" not in p and "=" not in p:
            t = p.strip(" -*.\t\"'")
            if t in DOMSYN: dom = DOMSYN[t]
            continue
        # variant 1: ':' preferred when present, so frozen behaviour is reproduced exactly
        sep = ":" if ":" in p else ("=" if "=" in p else None)
        if sep is None: continue
        k, v = p.split(sep, 1)
        k = k.strip(" -*.\t"); v = v.strip(" -*.\t\"'")
        if not v or v in NULLV: continue
        v = VALNORM.get(v, v)
        if k in DOMKEYS:
            dom = DOMSYN.get(v, v if v in DOMAINS else None)
        elif k in SLOTKEYS:
            cons[SLOTKEYS[k]] = v
    if dom is None:
        low = txt.lower()
        for word, d in DOMSYN.items():
            if word in low: dom = d; break
    if dom == "hotel" and cons.get("type") in ("guesthouse", "guest house"): cons["type"] = "guesthouse"
    return dom, cons

def canon_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def frozen_hash():
    return hashlib.sha256((R / "scripts" / "v2_e7c_closedloop.py").read_bytes()).hexdigest()
