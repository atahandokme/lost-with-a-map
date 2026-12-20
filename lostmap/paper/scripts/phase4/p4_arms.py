#!/usr/bin/env python
"""Phase-IV arm definitions: which historical columns each arm blinds.

  BASE            nothing. Same three-phase code path, empty column set.
  TARGET_MASK     the FIXED source span P1, identical lexical content at identical token positions in both
                  twins. Stale in the `stale` twin, currently binding in the `current` twin. This is the arm
                  the interaction statistic is defined on.
  CURRENT_MASK    whichever mention is actively binding: P2 in the `stale` twin, P1 in the `current` twin.
                  In the `current` twin this coincides with TARGET_MASK by construction; that coincidence is
                  a property of a two-mention design, not a bug, and is reported rather than hidden.
  UNRELATED_MASK  the `area` value mention: a different slot, same speaker role, comparable span length,
                  historical distance between P1 and P2.
  RANDOM_MASK     a non-value word inside a user turn, chosen to match the TARGET span on token length
                  first and historical distance second. Deterministic given the model's tokenizer.
"""
ARMS = ["BASE", "TARGET_MASK", "CURRENT_MASK", "UNRELATED_MASK", "RANDOM_MASK"]


def resolve(arm, pair, twin, MK, off, c_off, H):
    """Return (columns, provenance dict). Columns are absolute key positions in the prompt."""
    o = pair[twin]["offsets"]
    tgt = MK.span_of(off, c_off, o["P1"])
    if arm == "BASE":
        return [], {"span": None, "n_tok": 0, "dist": None}
    if arm == "TARGET_MASK":
        cols = tgt
        key = "P1"
    elif arm == "CURRENT_MASK":
        key = "P2" if twin == "stale" else "P1"
        cols = MK.span_of(off, c_off, o[key])
    elif arm == "UNRELATED_MASK":
        key = "UNREL"
        cols = MK.span_of(off, c_off, o[key])
    elif arm == "RANDOM_MASK":
        want_n, want_d = len(tgt), H - max(tgt)
        best = None
        for k in sorted(o):
            if not k.startswith("RAND_"):
                continue
            c = MK.span_of(off, c_off, o[k])
            if not c:
                continue
            score = (abs(len(c) - want_n), abs((H - max(c)) - want_d), k)
            if best is None or score < best[0]:
                best = (score, k, c)
        if best is None:
            return None, {"span": None, "n_tok": 0, "dist": None}
        key, cols = best[1], best[2]
    else:
        raise SystemExit(f"unknown arm {arm}")
    if not cols:
        return None, {"span": key, "n_tok": 0, "dist": None}
    return cols, {"span": key, "n_tok": len(cols), "dist": H - max(cols),
                  "first": min(cols), "last": max(cols)}
