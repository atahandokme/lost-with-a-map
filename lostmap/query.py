"""Search queries: parsing, legality, database execution.

A query is one line of the form ``domain: DOMAIN; slot: value; ...``. This module is the single
definition of how such a line is read (``parse_query``), which keys a domain supports
(``LEGAL_SLOTS``), and how the MultiWOZ database answers it (``Database``).

Rules that matter for scoring (Appendix A.3 of the paper):

* Slot order and whitespace are ignored. Key and value aliases map to canonical forms.
* If a key occurs more than once, the last occurrence is kept.
* A key that the parsed domain does not support is dropped before execution and before scoring
  (``executable``).
* A supported key with a value the database does not know is kept and executed. It returns no
  entity and counts as an error.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

DOMAINS = ("hotel", "restaurant", "attraction")

# Slots the database can filter on, per domain, in canonical order.
LEGAL_SLOTS = {
    "restaurant": ("food", "pricerange", "area", "name"),
    "hotel": ("type", "pricerange", "area", "parking", "internet", "stars", "name"),
    "attraction": ("type", "area", "name"),
}
# The eight slots covered by the slot-presence probe, in the probe's output order.
PROBE_SLOTS = ("area", "pricerange", "food", "type", "stars", "parking", "internet", "name")

SLOT_ALIASES = {
    "area": "area", "location": "area", "region": "area", "part of town": "area",
    "pricerange": "pricerange", "price range": "pricerange", "price": "pricerange",
    "price_range": "pricerange", "budget": "pricerange", "cost": "pricerange",
    "food": "food", "cuisine": "food", "food type": "food", "type": "type",
    "attraction type": "type", "stars": "stars", "star rating": "stars",
    "parking": "parking", "internet": "internet", "wifi": "internet", "wi-fi": "internet",
    "name": "name",
}
DOMAIN_ALIASES = {
    "hotel": "hotel", "accommodation": "hotel", "guesthouse": "hotel", "lodging": "hotel",
    "place to stay": "hotel", "restaurant": "restaurant", "place to eat": "restaurant",
    "dining": "restaurant", "attraction": "attraction", "place to go": "attraction",
    "entertainment": "attraction", "sightseeing": "attraction",
}
VALUE_ALIASES = {
    "city center": "centre", "city centre": "centre", "center": "centre", "town centre": "centre",
    "town center": "centre", "the centre": "centre", "downtown": "centre",
    "north side": "north", "south side": "south", "east side": "east", "west side": "west",
    "inexpensive": "cheap", "budget": "cheap", "affordable": "cheap",
    "moderately priced": "moderate",
    "yes": "yes", "no": "no", "free": "yes", "available": "yes",
}
NULL_VALUES = ("any", "none", "n/a", "unknown", "not specified", "not mentioned", "unspecified")
DOMAIN_KEYS = ("domain", "type of place", "category", "service")

# Fields shown to the model for each returned entity, and how many entities are shown.
SHOWN_FIELDS = {
    "restaurant": ("name", "food", "pricerange", "area", "phone", "address", "postcode"),
    "hotel": ("name", "type", "pricerange", "area", "stars", "phone", "address", "postcode"),
    "attraction": ("name", "type", "area", "phone", "address", "postcode", "entrance fee"),
}
MAX_SHOWN = 3


def parse_query(text: str):
    """Read a query line. Returns ``(domain or None, {slot: value})``.

    The result keeps every recognized slot key, including keys the domain does not support;
    use ``executable`` to drop those.
    """
    domain, constraints = None, {}
    parts = re.split(r"[;\n]", text.lower())
    for i, part in enumerate(parts):
        p = part.strip()
        if not p:
            continue
        if i == 0 and ":" not in p and "=" not in p:      # a bare leading domain word
            token = p.strip(" -*.\t\"'")
            if token in DOMAIN_ALIASES:
                domain = DOMAIN_ALIASES[token]
            continue
        sep = ":" if ":" in p else ("=" if "=" in p else None)
        if sep is None:
            continue
        key, value = p.split(sep, 1)
        key = key.strip(" -*.\t")
        value = value.strip(" -*.\t\"'")
        if not value or value in NULL_VALUES:
            continue
        value = VALUE_ALIASES.get(value, value)
        if key in DOMAIN_KEYS:
            domain = DOMAIN_ALIASES.get(value, value if value in DOMAINS else None)
        elif key in SLOT_ALIASES:
            constraints[SLOT_ALIASES[key]] = value        # a repeated key: the last one wins
    if domain is None:
        low = text.lower()
        for word, d in DOMAIN_ALIASES.items():
            if word in low:
                domain = d
                break
    if domain == "hotel" and constraints.get("type") in ("guesthouse", "guest house"):
        constraints["type"] = "guesthouse"
    return domain, constraints


def executable(domain, constraints):
    """The constraints that reach the database: keys the domain supports, nothing else."""
    return {k: v for k, v in (constraints or {}).items() if k in LEGAL_SLOTS.get(domain, ())}


def compile_query(domain, fields):
    """Write ``fields`` as a canonical query line, slots in the domain's canonical order."""
    order = [s for s in LEGAL_SLOTS.get(domain, ()) if s in PROBE_SLOTS]
    return "domain: " + domain + "".join(f"; {k}: {fields[k]}" for k in order if k in fields)


def canonical_name(name) -> str:
    """Entity names are compared after this normalization (lower case, no punctuation, no leading
    "the", no trailing venue word)."""
    x = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    x = re.sub(r"\s+", " ", x).strip()
    x = re.sub(r"^the ", "", x)
    return re.sub(r" (restaurant|hotel|guesthouse|guest house)$", "", x).strip()


def _lower(x) -> str:
    return str(x).strip().lower()


class Database:
    """The MultiWOZ 2.2 hotel, restaurant and attraction tables.

    ``Database()`` loads the copy shipped with the package; pass a directory that contains
    ``{domain}_db.json`` files to use another copy.
    """

    def __init__(self, directory=None):
        directory = Path(directory) if directory else Path(__file__).parent / "assets" / "multiwoz_db"
        self.tables = {d: json.loads((directory / f"{d}_db.json").read_text()) for d in DOMAINS}
        self._names = {}

    def search(self, domain, constraints):
        """Rows of ``domain`` whose fields equal every constraint (case-insensitive)."""
        hits = []
        for row in self.tables.get(domain, []):
            ok = True
            for k, v in constraints.items():
                if _lower(v) in ("", "dontcare", "not mentioned", "none"):
                    continue
                rv = row.get(k, row.get(k.lower()))
                if rv is None or _lower(rv) != _lower(v):
                    ok = False
                    break
            if ok:
                hits.append(row)
        return hits

    def name_map(self, domain):
        """canonical name -> name as stored, for one domain."""
        if domain not in self._names:
            m = {}
            for row in self.tables.get(domain, []):
                name = (row.get("name") or "").strip()
                if name:
                    key = canonical_name(name)
                    assert key not in m, f"canonical name collision in {domain}: {key}"
                    m[key] = name
            self._names[domain] = m
        return self._names[domain]

    def execute(self, domain, constraints, canonical_names=True):
        """Run a parsed query. Returns ``(text shown to the model, entity names, constraints used)``.

        Only supported keys are used. With ``canonical_names`` (search prompt v2), a ``name`` value
        is matched after ``canonical_name``; without a match the raw value is kept and returns
        nothing.
        """
        if not domain:
            return "no search performed", [], {}
        use = executable(domain, constraints)
        if canonical_names and use.get("name"):
            cmap = self.name_map(domain)
            q = str(use["name"])
            if q.strip().lower() not in {v.lower() for v in cmap.values()} and canonical_name(q) in cmap:
                use["name"] = cmap[canonical_name(q)]
        try:
            hits = self.search(domain, use)
        except Exception:
            hits = []
        names = [(h.get("name") or "").strip().lower() for h in hits if (h.get("name") or "").strip()]
        lines = []
        for h in hits[:MAX_SHOWN]:
            shown = [(k, h.get(k, h.get(k.lower()))) for k in SHOWN_FIELDS[domain]]
            lines.append("candidate: " + "; ".join(f"{k}={v}" for k, v in shown if v not in (None, "")))
        return ("\n".join(lines) if lines else f"no {domain} matches"), names, use

    @lru_cache(maxsize=None)
    def vocabulary(self):
        """{(domain, slot): sorted values the database knows}. Hotel parking and internet also
        accept yes and no."""
        voc = {}
        for d in DOMAINS:
            for row in self.tables.get(d, []):
                for s in PROBE_SLOTS:
                    v = row.get(s)
                    if v not in (None, "", "?"):
                        voc.setdefault((d, s), set()).add(_lower(v))
        for s in ("parking", "internet"):
            voc.setdefault(("hotel", s), set()).update({"yes", "no"})
        return {k: sorted(v) for k, v in voc.items()}

    def is_legal(self, domain, slot, value):
        """True if ``value`` is a value the database knows for this domain and slot."""
        if value is None or str(value).strip() == "" or _lower(value) in NULL_VALUES:
            return False
        known = self.vocabulary().get((domain, slot), [])
        if slot == "name":
            return canonical_name(value) in self.name_map(domain) or _lower(value) in known
        return _lower(value) in known
