"""Corrected query scorer for "Lost with a Map" (camera-ready). Single source of truth: every corrected number goes through this file.

Semantics
  * A reference or executed value `dontcare` states that the user has no preference. It imposes no database constraint, so it is
    removed from both sides before comparison (Appendix F.1.1: "a resolved value of dontcare is represented by omission").
  * For the two boolean hotel slots, parking and internet, `free` means `yes`. The query parser already rewrites an emitted `free` to `yes`
    (VALNORM), and the database stores only yes/no, so a reference value `free` was unreachable and matched no entity.
  * Nothing else changes. A wrong domain, a wrong value, a missing real constraint or an extra real constraint is still an error.
    Free text such as "don't care" that the executor sends to the database as a literal string is a real (failing) restriction and stays an error.
The submitted version compared exec == reference without this normalization; `exact_submitted` keeps that rule for reproduction.
No dependencies: safe to import anywhere.
"""
NO_CONSTRAINT = "dontcare"
BOOLEAN_SLOTS = ("parking", "internet")


def normalize(constraints):
    """Executable constraints only: drop `dontcare`, read `free` as `yes` on the boolean slots."""
    return {s: ("yes" if s in BOOLEAN_SLOTS and v == "free" else v) for s, v in (constraints or {}).items() if v != NO_CONSTRAINT}


def is_constraint(value):
    return value != NO_CONSTRAINT


def exact(query_domain, query, ref_domain, reference):
    """1 iff the query names the reference domain and states exactly the reference's executable constraints."""
    return int(query_domain == ref_domain and normalize(query) == normalize(reference))


def exact_submitted(query_domain, query, ref_domain, reference):
    return int(query_domain == ref_domain and dict(query or {}) == dict(reference or {}))


def slot_counts(query, reference):
    """(true positives, false positives, false negatives) over executable constraints; a wrong value counts as both fp and fn."""
    q, g = normalize(query), normalize(reference)
    tp = sum(g.get(s) == v for s, v in q.items())
    return tp, len(q) - tp, len(g) - tp


def omitted_slots(query, reference):
    """Slots whose real reference constraint is absent from the query."""
    q = normalize(query)
    return [s for s in normalize(reference) if s not in q]


def rescore_goals(goals):
    """Recompute the `exact` flag of every logged SEARCH turn in place. Logs written before the correction carry the submitted flag."""
    for g in goals:
        for t in g["turns"]:
            if t.get("eval"):
                for e in (t["eval"]["executed"], t["eval"]["native"]): e["exact"] = exact(e.get("qdom"), e.get("exec"), g["domain"], t.get("gold"))
    return goals
