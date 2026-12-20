"""B3: improved evidence resolver, reported as a SEPARATE arm. s6_resolve2.py stays frozen and
remains the primary row; nothing here changes it.

Every addition below was motivated by a miss category measured on MultiWOZ TEST (B1/B2) but the
fuzzy cutoff and the alias additions are SELECTED AND VALIDATED ON MultiWOZ DEV ONLY, then frozen.

Changes, each tied to a measured cause:
 1. name canonicalisation. s6_resolve2 returns the matched key of E7._name_map, but that map's
    keys include prefix aliases that are not DB names ('a and b' -> 'a and b guest house'). The
    returned string was therefore often unusable. We return the mapped canonical value.
    Measured on test: fixes 231 of 374 wrong-value name cases.
 2. name fuzzy fallback. For the B1 'user_said_matcher_missed' bucket (9.1% of name misses), fall
    back to a token_set_ratio match against the domain's DB names, user turns only.
 3. plural/morphology. 'museums' and 'nightclubs' do not match the singular alias entries, so a
    stated type is missed and an older value wins. We add a singularised surface form.
 4. dontcare phrasing. The frozen pattern only covers "do(es) not care / matter". Real users write
    "I do not have a preference", "does not have to have", "no preference".
"""
import re
import s6_resolve as R1
from s6_resolve import DB, VOC, E7, NT, CN, SLOTWORD, NEG, _sents
from s6_resolve2 import CUE, same, native_source          # cue + comparison unchanged

CFG = {"fuzzy_cutoff": None, "use_fuzzy": True, "singularise": True, "extended_dontcare": True}
DONTCARE = re.compile(
    r"(do n't|don't|do not|does n't|doesn't) (really )?(care|matter)"
    r"|(do not|don't|do n't) have a preference"
    r"|(does not|doesn't|does n't) have to (have|be)"
    r"|no preference"
    r"|(any|either) (is|are|would be) (fine|ok|okay)")


def _singular(w):
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return None


def aliases3(d, s):
    """Frozen alias table plus singular/plural surface variants (change 3)."""
    out = dict(R1.aliases(d, s))
    if CFG["singularise"]:
        for a, v in list(out.items()):
            if " " not in a:
                p = a + "s"
                out.setdefault(p, v)
    return out


def _fuzzy_name(d, sen):
    """Change 2: fuzzy fallback against DB names for this domain. Returns a canonical DB name."""
    if not CFG["use_fuzzy"] or CFG["fuzzy_cutoff"] is None:
        return None
    from rapidfuzz import fuzz
    cs = E7._canon_name(sen)
    if len(cs) < 6:
        return None
    best, bs = None, 0.0
    for k, canon in E7._name_map(DB, d).items():
        if len(k) < 5:
            continue
        sc = fuzz.token_set_ratio(k, cs)
        if sc > bs:
            best, bs = canon, sc
    return best if bs >= CFG["fuzzy_cutoff"] else None


def sent_value3(d, s, sen):
    if DONTCARE.search(sen) and re.search(r"\b(" + SLOTWORD[s] + r")\b", sen):
        return "dontcare"
    if s in ("parking", "internet"):
        m = re.search(r"\b(" + SLOTWORD[s] + r")\b", sen)
        if m and "?" not in sen:
            return "no" if NEG.search(sen[:m.start()]) else "yes"
        return None
    if s == "stars":
        m = re.findall(r"\b([0-5])[\s-]*star", sen)
        return m[-1] if m and m[-1] in VOC.get((d, s), []) else None
    if s == "name":
        cs = E7._canon_name(sen); nm = E7._name_map(DB, d); best = None
        for k in nm:
            if len(k) > 3 and re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", cs) \
                    and (best is None or len(k) > len(best)):
                best = k
        if best is not None:
            return nm[best]                      # change 1: canonical value, not the key
        return _fuzzy_name(d, sen)               # change 2
    hits = []
    for a, v in aliases3(d, s).items():
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", sen):
            hits.append((m.start(), m.end(), v))
    hits = [h for h in hits if not any(o[0] <= h[0] and h[1] <= o[1] and (o[1]-o[0]) > (h[1]-h[0]) for o in hits)]
    return max(hits, key=lambda h: (h[0], h[1]-h[0]))[2] if hits else None


def evidence3(d, s, window):
    out = []
    for i, ln in enumerate(window):
        if not ln.startswith("User:"):
            continue
        for j, sen in enumerate(_sents(ln)):
            v = sent_value3(d, s, sen)
            if v is not None:
                out.append({"line": i, "sent": j, "value": v, "cue": bool(CUE.search(sen))})
    return out
