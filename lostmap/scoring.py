"""Query scoring (Appendix A.3).

``exact`` is the only definition of exact-query accuracy in this package. It implements the
evaluation correction described in the paper's reproducibility statement:

* ``dontcare`` states that the user has no preference. It is not a database constraint, so it is
  removed from the query and from the reference before they are compared.
* For hotel ``parking`` and ``internet``, ``free`` means ``yes``, as in the query parser.

Nothing else is forgiven: a wrong domain, a wrong value, a missing constraint or an extra
constraint is an error. ``exact_submitted`` keeps the rule of the earlier version for comparison.
"""
from __future__ import annotations

from .query import Database, executable, parse_query

NO_CONSTRAINT = "dontcare"
BOOLEAN_SLOTS = ("parking", "internet")


def normalize(constraints):
    """Executable constraints only: drop ``dontcare``; read ``free`` as ``yes`` on boolean slots."""
    return {s: ("yes" if s in BOOLEAN_SLOTS and v == "free" else v)
            for s, v in (constraints or {}).items() if v != NO_CONSTRAINT}


def is_constraint(value) -> bool:
    return value != NO_CONSTRAINT


def exact(query_domain, query, reference_domain, reference) -> int:
    """1 if the query names the reference domain and states exactly the reference constraints."""
    return int(query_domain == reference_domain and normalize(query) == normalize(reference))


def exact_submitted(query_domain, query, reference_domain, reference) -> int:
    """The rule of the earlier version (literal comparison). Kept for comparison only."""
    return int(query_domain == reference_domain and dict(query or {}) == dict(reference or {}))


def slot_counts(query, reference):
    """(true positives, false positives, false negatives). A wrong value counts once as each."""
    q, g = normalize(query), normalize(reference)
    tp = sum(g.get(s) == v for s, v in q.items())
    return tp, len(q) - tp, len(g) - tp


def omitted_slots(query, reference):
    """Slots with a real reference constraint that the query leaves out."""
    q = normalize(query)
    return [s for s in normalize(reference) if s not in q]


def score_query(text, goal_domain, reference, db: Database, canonical_names=True):
    """Score one query line against the reference constraints of the goal domain.

    Database equivalence requires the query and the reference to return the same, non-empty set
    of entity names. It is computed on the complete returned set.
    """
    domain, raw = parse_query(text)
    # Constraints are compared only when the query names the goal domain; another domain is an error.
    constraints = ({k: str(v).strip().lower() for k, v in executable(goal_domain, raw).items()}
                   if domain == goal_domain else {})
    _, names, _ = db.execute(domain, raw, canonical_names=canonical_names)
    gold_names = {(h.get("name") or "").lower() for h in db.search(goal_domain, normalize(reference))}
    return {
        "text": text,
        "domain": domain,
        "constraints": constraints,
        "exact": exact(domain, constraints, goal_domain, reference),
        "db_equivalent": int(bool(names) and set(names) == gold_names),
        "entities": sorted(names),
    }


def f1(tp, fp, fn) -> float:
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def goal_mean(per_goal_turn_values):
    """Mean over goals of the mean over each goal's own search turns (goals without a search
    turn are skipped). This is how exact-query accuracy and database equivalence are averaged."""
    means = [sum(v) / len(v) for v in per_goal_turn_values if v]
    return sum(means) / len(means) if means else float("nan")


def edit_diagnostics(draft_exact, executed_exact):
    """Preservation, repair and destructive edits from paired per-turn flags (Appendix E.4).

    Both lists describe the same turns of one arm's own trajectory: was the Base LM draft exact,
    and was the executed query exact.
    """
    kept = sum(b and e for b, e in zip(draft_exact, executed_exact))
    broken = sum(b and not e for b, e in zip(draft_exact, executed_exact))
    fixed = sum((not b) and e for b, e in zip(draft_exact, executed_exact))
    wrong = sum((not b) and (not e) for b, e in zip(draft_exact, executed_exact))
    return {
        "preservation": kept / (kept + broken) if kept + broken else float("nan"),
        "repair": fixed / (fixed + wrong) if fixed + wrong else float("nan"),
        "destructive": broken,
        "rescued": fixed,
    }


# ------------------------------------------------------------------ omission eligibility (Section 5.2, Appendix D.2)
# A turn is analyzed as omission-only when the draft leaves out at least one reference constraint and every
# value it does state is the current value. A stated value is the current value when it names the reference
# value or one of its listed wording variants on whole words (``controller.says``; so ``free wifi`` is ``yes``
# and ``3 star`` is ``3``) and none of the following holds:
#   additional value      it also names another value of the slot (``centre, east`` for ``centre``; any other number for a
#                         numeric slot, ``4 or 5 stars``); a negated
#                         mention of another value is not one (``no free parking`` for ``no``)
#   embedded constraint   it contains a key-value pair for a slot (``north, pricerange:moderate``)
#   negated value         a negation or exclusion stands right before the value (``not expensive``, ``anything but cheap``)
#   unsupported qualifier a comparison qualifies the value (``at least 4``, ``4 stars or above``, ``less expensive``) that the
#                         user's own turns do not
#                         use with that value (the simulated user's ``at least a 4 star location`` supports it)
# Wording around the value that names nothing else (``the south``, ``0 (as per user's request ...)``) is allowed.
_QUALIFIERS = {"ge": ("at least", "or more", "or higher", "or above", "or better", "or up", "minimum of", "at minimum", "minimum", "no less than"),
               "le": ("at most", "or less", "or fewer", "up to", "no more than", "maximum of"),
               "gt": ("more than", "greater than", "higher than"),
               "lt": ("less than", "fewer than", "lower than")}
_NEGATIONS = ("not", "no", "non", "without", "never", "isn't", "don't", "doesn't")


def _spans(text, forms):
    import re
    out = []
    for w in forms:
        out += [(m.start(), m.end()) for m in re.finditer(r"\b" + re.escape(w) + r"\b", text)]
    return out


_AFTER = {"ge": ("or more", "or higher", "or above", "or better", "or greater", "or up", "and up", "and above", "and higher", "and over",
                  "at least", "at minimum", "minimum", "plus"),
          "le": ("or less", "or fewer", "or lower", "or below", "or under", "and below", "and under", "and lower", "at most",
                 "at the most", "maximum", "max")}
_COMPARATIVES = {"less": "lt", "lower": "lt", "fewer": "lt", "more": "gt", "higher": "gt", "greater": "gt"}


def _qualifier(text, span):
    """Direction of a comparison phrase near ``span`` (``at least a 4``, ``4 stars or above``, ``less expensive``), else None."""
    import re
    words_before = re.findall(r"[\w']+", text[:span[0]])
    before = " ".join(words_before[-4:])
    after_words = re.findall(r"[\w']+", text[span[1]:])[:4]
    afters = (" ".join(after_words), " ".join(after_words[1:]))          # a unit word may come first (``stars``)
    for direction, phrases in _QUALIFIERS.items():                        # before the value (``at least a 4``)
        for p in phrases:
            if p.split()[0] != "or" and re.search(r"\b" + re.escape(p) + r"(\s+\w+)?$", before):
                if direction == "gt" and re.search(r"\bno more than$", before):
                    continue
                return direction
    for direction, phrases in _AFTER.items():                             # after it (``4 stars or above``, ``4 and up``)
        if any(re.match(re.escape(p) + r"\b", x) for p in phrases for x in afters):
            return direction
    if words_before and words_before[-1] in _COMPARATIVES:                 # ``less expensive``, ``higher than``-less forms
        return _COMPARATIVES[words_before[-1]]
    if text[span[1]:span[1] + 1] == "+":                                   # ``4+ stars``
        return "ge"
    return None


def stated_value_problem(slot, text, reference, other_values=(), user_lines=()):
    """Why a value the query states for ``slot`` is not the current ``reference`` value, or None if it is.

    ``other_values`` are the slot's other values (the database vocabulary of the domain and slot);
    ``user_lines`` are the user's turns up to the decision, used only to check a qualifier.
    The caller has already established that ``text`` names ``reference`` (``controller.says``)."""
    import re
    from .controller import VALUE_VARIANTS, says
    text, ref = str(text).strip().lower(), str(reference).strip().lower()
    if text == ref:
        return None
    keys = sorted({k for k in __import__("lostmap.query", fromlist=["SLOT_ALIASES"]).SLOT_ALIASES}, key=len, reverse=True)
    if re.search(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\s*[:=]", text):
        return "embedded constraint"
    forms = lambda v: VALUE_VARIANTS.get(v, (v,))
    ref_spans = _spans(text, forms(ref))
    inside = lambda s: any(a <= s[0] and s[1] <= b for a, b in ref_spans)
    def negated(s):
        """A negation or exclusion right before the value (not across punctuation: ``no preference, cheap``), or a
        rejection right after it (``expensive is out``)."""
        head = re.split(r"[,;:.!?()]", text[:s[0]])[-1]
        before = re.findall(r"[\w']+", head)
        tail = re.split(r"[,;:.!?()]", text[s[1]:])[0]
        after = re.findall(r"[\w']+", tail)
        if any(w in _NEGATIONS for w in before[-2:]) or re.search(
                r"\b(anything but|everything but|all but|other than|rather than|except|excluding|apart from|instead of)$", " ".join(before[-3:])):
            return True
        for rest in (after, after[1:]):                                    # a unit word may come first (``stars``)
            if re.match(r"(is |are )?(out|excluded|not (ok|okay|wanted|needed|required|fine|acceptable))\b", " ".join(rest[:4])):
                return True
        return False
    if ref.isdigit() and any(m.group() != ref and not inside(m.span()) and not negated(m.span())
                             for m in re.finditer(r"\b\d+\b", text)):
        return "additional value"                         # another number for a numeric slot (``4 or 5 stars``)
    for other in other_values:
        other = str(other).strip().lower()
        if other in ("", ref) or ref in forms(other) or other in forms(ref):
            continue
        # a negated mention of another value says the slot is NOT that value (``no free parking`` for ``no``)
        if any(not inside(s) and not negated(s) for s in _spans(text, forms(other))):
            return "additional value"
    for s in ref_spans:
        if negated(s) and not (slot in BOOLEAN_SLOTS and ref == "no"):
            return "negated value"
    quals = {q for s in ref_spans for q in [_qualifier(text, s)] if q}
    if quals:
        supported = set()
        for line in user_lines:
            line = str(line).lower()
            if says(line, ref):
                supported |= {q for s in _spans(line, forms(ref)) for q in [_qualifier(line, s)] if q}
        if not quals <= supported:
            return "unsupported qualifier"
    return None
