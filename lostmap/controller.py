"""State-Action Controller (SAC), Section 6.1 and Appendix E.1.

The controller edits the Base LM's draft query at one search decision. Its inputs are

* the draft query text,
* the visible dialogue window (at most 64 ``User:``/``System:`` lines; only user lines are read),
* one calibrated slot-presence probability per slot of the draft's domain,
* the database vocabulary.

It never sees the simulator goal, the reference state or query, system-side NLU output, or
future turns. It keeps no state across turns and makes no language-model call.

Steps: propose additions (p > tau_add) and deletions (p < tau_del); *protect* a deletion that the
latest explicit user evidence contradicts; *resolve* values from the latest explicit user
evidence; *validate* by compiling and re-parsing. If validation fails, or the draft's domain is
not one of the three supported domains, the draft is executed unchanged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .query import (DOMAINS, LEGAL_SLOTS, PROBE_SLOTS, VALUE_ALIASES, Database, canonical_name,
                    compile_query, parse_query)

# (tau_add, tau_del). SAC-P is the primary setting, chosen on development goals.
OPERATING_POINTS = {"SAC-C": (0.90, 0.30), "SAC-P": (0.70, 0.50), "SAC-B": (0.50, 0.50)}

EXTRA_ALIASES = {"guest house": "guesthouse", "concert hall": "concerthall",
                 "swimming pool": "swimmingpool", "night club": "nightclub",
                 "multiple sports": "mutliple sports",      # spelled this way in the database
                 "moderately": "moderate", "expensively": "expensive", "cheaply": "cheap"}
SLOT_WORDS = {"area": r"area|part of town|location", "pricerange": r"price(?: range)?|cost",
              "food": r"food|cuisine", "type": r"type", "name": r"name", "stars": r"stars?|rating",
              "parking": r"parking", "internet": r"internet|wifi|wi-fi"}
NEGATION = re.compile(r"(n't|\bnot\b|\bno\b|\bwithout\b)")
NO_PREFERENCE = re.compile(r"(do n't|don't|do not|does n't|doesn't) (really )?(care|matter)")
# A sentence with one of these cues may replace a value that is already in the draft.
UPDATE_CUE = re.compile(
    r"\b(actually|instead|rather|prefer|preferably|how about|what about|try|change (?:it |that )?to|"
    r"changed my mind|make (?:it|that)|i meant|i mean|correction|on second thought|scratch that|"
    r"switch)\b|^\s*no\b|\bno ,")
# Wordings accepted as the same value when two values are compared.
VALUE_VARIANTS = {"yes": ("yes", "free", "available", "included"), "no": ("no", "none", "without"),
                  "centre": ("centre", "center", "central"),
                  "guesthouse": ("guesthouse", "guest house"),
                  "moderate": ("moderate", "moderately"),
                  "cheap": ("cheap", "budget", "inexpensive"),
                  "expensive": ("expensive", "upscale", "pricey")}


def says(text, value) -> bool:
    """True if ``text`` contains ``value`` or one of its listed wording variants as whole words."""
    t = str(text).lower()
    variants = VALUE_VARIANTS.get(str(value).lower(), (str(value).lower(),))
    return any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in variants)


def same_value(a, b) -> bool:
    return a == b or (a not in (None, "dontcare") and b not in (None, "dontcare") and says(str(a), str(b)))


def _sentences(line):
    body = line.split(": ", 1)[-1].lower()
    return [s for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]


class EvidenceResolver:
    """Explicit user evidence for a domain and slot, read from user lines with fixed rules."""

    def __init__(self, db: Database | None = None):
        self.db = db or Database()
        self._aliases = {}

    def aliases(self, domain, slot):
        key = (domain, slot)
        if key not in self._aliases:
            out = {v: v for v in self.db.vocabulary().get(key, [])}
            for surface, value in list(VALUE_ALIASES.items()) + list(EXTRA_ALIASES.items()):
                if value in out:
                    out[surface] = value
            self._aliases[key] = out
        return self._aliases[key]

    def sentence_value(self, domain, slot, sentence):
        """The value one lower-cased sentence states for the slot, ``"dontcare"``, or None."""
        if NO_PREFERENCE.search(sentence) and re.search(r"\b(" + SLOT_WORDS[slot] + r")\b", sentence):
            return "dontcare"
        if slot in ("parking", "internet"):
            m = re.search(r"\b(" + SLOT_WORDS[slot] + r")\b", sentence)
            if m and "?" not in sentence:               # a question is a request, not a constraint
                return "no" if NEGATION.search(sentence[:m.start()]) else "yes"
            return None
        if slot == "stars":
            m = re.findall(r"\b([0-5])[\s-]*star", sentence)
            return m[-1] if m and m[-1] in self.db.vocabulary().get((domain, slot), []) else None
        if slot == "name":
            text, best = canonical_name(sentence), None
            for key in self.db.name_map(domain):
                if (len(key) > 3 and re.search(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", text)
                        and (best is None or len(key) > len(best))):
                    best = key
            return best
        hits = []
        for surface, value in self.aliases(domain, slot).items():
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(surface) + r"(?![a-z0-9])", sentence):
                hits.append((m.start(), m.end(), value))
        # the longest match wins; a shorter match nested inside a longer one is dropped
        hits = [h for h in hits if not any(o[0] <= h[0] and h[1] <= o[1] and (o[1] - o[0]) > (h[1] - h[0])
                                           for o in hits)]
        return max(hits, key=lambda h: (h[0], h[1] - h[0]))[2] if hits else None

    def evidence(self, domain, slot, window):
        """Every user sentence in the window that states a value for the slot, in dialogue order."""
        out = []
        for i, line in enumerate(window):
            if not line.startswith("User:"):
                continue
            for j, sentence in enumerate(_sentences(line)):
                value = self.sentence_value(domain, slot, sentence)
                if value is not None:
                    out.append({"line": i, "sentence": j, "value": value,
                                "cue": bool(UPDATE_CUE.search(sentence))})
        return out


def _source_of(evidence, value):
    matches = [e for e in evidence if same_value(e["value"], value)]
    return matches[-1] if matches else None


@dataclass
class Edit:
    """Result of one controller decision."""
    executed: str                       # query text to execute (the draft if nothing was accepted)
    changed: bool                       # executed query parses differently from the draft
    abstained: str | None = None        # reason when the controller did not act
    added: list = field(default_factory=list)
    deleted: list = field(default_factory=list)
    vetoed: list = field(default_factory=list)
    replaced: list = field(default_factory=list)
    sources: dict = field(default_factory=dict)


class Controller:
    """SAC at one operating point. ``Controller.named("SAC-P")`` gives the paper's primary setting."""

    def __init__(self, tau_add=0.70, tau_del=0.50, db: Database | None = None, protect=True):
        self.tau_add, self.tau_del, self.protect = tau_add, tau_del, protect
        self.db = db or Database()
        self.resolver = EvidenceResolver(self.db)

    @classmethod
    def named(cls, name, **kw):
        tau_add, tau_del = OPERATING_POINTS[name]
        return cls(tau_add, tau_del, **kw)

    def edit(self, draft: str, window, posteriors) -> Edit:
        """Edit one draft.

        ``window``: dialogue lines up to and including the current user turn (the last 64 are
        read). ``posteriors``: ``{slot: probability}`` for the slots of the draft's domain.
        """
        window = list(window)[-64:]
        domain, raw = parse_query(draft)
        raw = raw or {}
        if domain not in DOMAINS:
            return Edit(executed=draft, changed=False, abstained="invalid_native_domain")
        slots = [s for s in LEGAL_SLOTS[domain] if s in PROBE_SLOTS]
        present = [s for s in slots if s in raw]
        p = posteriors
        delete = [s for s in present if p[s] < self.tau_del]
        add = [s for s in slots if s not in raw and p[s] > self.tau_add]
        vetoed = []
        if self.protect:                                            # 1. protect
            for s in list(delete):
                ev = self.resolver.evidence(domain, s, window)
                if ev and ev[-1]["value"] != "dontcare":
                    delete.remove(s)
                    vetoed.append(s)
        keys = [s for s in slots if (s in present and s not in delete) or s in add]
        fields, sources, replaced = {}, {}, []
        for s in keys:                                              # 2. resolve
            ev = self.resolver.evidence(domain, s, window)
            latest = ev[-1] if ev else None
            native = raw.get(s)
            if native is None:                                      # an added slot
                value, source = (latest["value"] if latest else None), "latest_user_value"
            else:                                                   # a slot the draft already has
                origin = _source_of(ev, native)
                newer = (latest is not None and not same_value(latest["value"], native)
                         and (origin is None or (latest["line"], latest["sentence"])
                              > (origin["line"], origin["sentence"])))
                replace = newer and latest["cue"]
                value = latest["value"] if replace else native
                source = "replaced" if replace else "draft_kept"
            if value == "dontcare":
                sources[s] = source + ":dontcare_omitted"
                continue
            if value is not None and self.db.is_legal(domain, s, value):
                fields[s] = value
                sources[s] = source
                if source == "replaced":
                    replaced.append(s)
            elif native is not None:
                fields[s] = native
                sources[s] = source + ":draft_kept"
            else:
                sources[s] = source + ":omitted"
        text = compile_query(domain, fields)                        # 3. validate
        accepted = parse_query(text) == (domain, fields)
        changed = accepted and parse_query(text) != (domain, raw)
        return Edit(executed=text if changed else draft, changed=changed,
                    abstained=None if accepted else "validation_failed",
                    added=[s for s in add if s in fields], deleted=delete, vetoed=vetoed,
                    replaced=replaced, sources=sources)
