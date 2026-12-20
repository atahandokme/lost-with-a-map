#!/usr/bin/env python
"""FOQR: factorized oracle query repair.

Three repair families applied to the BASE model's own parsed query, before database execution.
  V  value-correct   for s in Q and G with Q[s] != G[s], set Q[s] = G[s]
  A  add-missing     for s in G but not Q, add Q[s] = G[s]
  D  drop-unsupported for s in Q but not G, delete s

The result is computed set-theoretically in one pass, so it depends only on (Q, G) and the three
flags, never on an edit order. No model is trained and no hidden state is touched.
"""
ARMS = ("000", "100", "010", "001", "110", "101", "011", "111")
NAME = {"000": "BASE", "100": "V", "010": "A", "001": "D",
        "110": "V+A", "101": "V+D", "011": "A+D", "111": "V+A+D"}

def repair(Q, G, v, a, d):
    """Q and G are slot -> value maps. Returns a new map; inputs are never mutated."""
    out = {}
    for s, q in Q.items():
        if s in G:
            out[s] = G[s] if v else q          # V rewrites values, never membership
        elif not d:
            out[s] = q                          # D is the only operation that removes
    if a:
        for s, g in G.items():
            if s not in Q: out[s] = g           # A is the only operation that introduces
    return out

def arm(Q, G, code):
    return repair(Q, G, code[0] == "1", code[1] == "1", code[2] == "1")

def opportunities(Q, G):
    """Which repair families have anything to do on this turn."""
    return {"V": any(s in G and G[s] != q for s, q in Q.items()),
            "A": any(s not in Q for s in G),
            "D": any(s not in G for s in Q)}
