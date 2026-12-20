#!/usr/bin/env python
"""Oracle state-binding classification for Phase 11. Current turn only; no future leakage.

Given the gold belief state history up to turn t, every localizable historical user span is
placed in exactly one class:

  CURRENT_RELEVANT   gold[k] == v at turn t, k in CONSTRAIN[dom]        -> +alpha
  SUPERSEDED         gold[k] == v at some turn < t, and gold[k] != v now -> -beta
  CURRENT_IRRELEVANT k not in CONSTRAIN[dom] but still asserted          ->  0
  UNLOCALIZED        span not findable inside the visible window         ->  0 (abstain)

Distinctions the spec insists on, enforced here:
  * "current" does not imply action-relevant: only CONSTRAIN[dom] slots enter the executable
    query, so a current binding on a non-informable slot is CURRENT_IRRELEVANT.
  * "absent from the current query" does NOT imply superseded. Supersession requires a LATER
    assignment to the SAME variable. Nothing about the model's query is consulted.
  * a span outside the visible window is an abstention, never a guess.
"""
import sys
from pathlib import Path
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]
import importlib.util as iu
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m
    s.loader.exec_module(m); return m
VA = _L("vass_ol", R / "scripts/phase6/vass.py")
NT, PP = VA.NT, VA.PP
C = lambda v: NT.canon(str(v)) if v is not None else None


def locate(value, lines, win_start, upto_line):
    """Latest USER line at or before upto_line, inside the window, whose text supports `value`."""
    best = None
    for li in range(0, min(upto_line + 1, len(lines)), 2):
        if li < win_start:
            continue
        txt = lines[li].split(": ", 1)[-1] if ": " in lines[li] else lines[li]
        try:
            sp = VA.norm_span_in(txt, str(value))
        except Exception:
            sp = None
        if sp:
            best = (li, sp)
    return best


def classify(gold_now, prior_vals, dom, lines, win_start, t):
    """Returns (current_relevant_spans, superseded_spans, stats). NO future turn is read:
    `gold_now` is the state AT t and `prior_vals` only accumulates turns < t."""
    con = set(PP.CONSTRAIN.get(dom, ()))
    upto = 2 * t
    cur, sup = [], []
    st = {"n_current_relevant": 0, "n_current_irrelevant": 0, "n_superseded": 0,
          "n_unlocalized_current": 0, "n_unlocalized_superseded": 0}
    for k, v in gold_now.items():
        if k not in con:
            st["n_current_irrelevant"] += 1
            continue
        st["n_current_relevant"] += 1
        s = locate(v, lines, win_start, upto)
        if s:
            cur.append(s)
        else:
            st["n_unlocalized_current"] += 1
    for k, vs in prior_vals.items():
        if k not in con:
            continue
        for v in vs:
            if v == gold_now.get(k):
                continue                       # still current: not superseded
            st["n_superseded"] += 1
            s = locate(v, lines, win_start, upto)
            if s:
                sup.append(s)
            else:
                st["n_unlocalized_superseded"] += 1
    # a span cannot be both; current wins and the demotion is dropped
    curset = {(li, tuple(sp)) for li, sp in cur}
    sup = [x for x in sup if (x[0], tuple(x[1])) not in curset]
    return cur, sup, st
