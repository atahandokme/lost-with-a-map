"""Evidence-with-source extension of s6_resolve.py (which stays frozen for the W3 arms). Per-sentence rule identical to
s6_resolve.resolve; the latest item of evidence() equals s6_resolve.resolve() by construction (asserted in the runner).
evidence(d, s, window): every user sentence in the visible window that yields a value for slot s, in dialogue order:
  {"line": index in window, "sent": sentence index, "value": canonical value or "dontcare", "cue": update cue present}
native_source(...): the latest evidence item whose value equals the native value (None = native value has no user support).
CUE (frozen before any Exp-4 run): actually | instead | rather | prefer(ably) | how about | what about | try | change (it|that)
to | changed my mind | make (it|that) | i meant | i mean | correction | on second thought | scratch that | switch |
sentence-initial "no" or "no ,"."""
import re
import s6_resolve as R1
from s6_resolve import DB, VOC, E7, NT, CN, aliases, SLOTWORD, NEG, _sents
CUE = re.compile(r"\b(actually|instead|rather|prefer|preferably|how about|what about|try|change (?:it |that )?to|changed my mind|make (?:it|that)|"
                 r"i meant|i mean|correction|on second thought|scratch that|switch)\b|^\s*no\b|\bno ,")


def sent_value(d, s, sen):
    if re.search(r"(do n't|don't|do not|does n't|doesn't) (really )?(care|matter)", sen) and re.search(r"\b(" + SLOTWORD[s] + r")\b", sen):
        return "dontcare"
    if s in ("parking", "internet"):
        m = re.search(r"\b(" + SLOTWORD[s] + r")\b", sen)
        if m and "?" not in sen: return "no" if NEG.search(sen[:m.start()]) else "yes"
        return None
    if s == "stars":
        m = re.findall(r"\b([0-5])[\s-]*star", sen)
        return m[-1] if m and m[-1] in VOC.get((d, s), []) else None
    if s == "name":
        cs = E7._canon_name(sen); best = None
        for k in E7._name_map(DB, d):
            if len(k) > 3 and re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", cs) and (best is None or len(k) > len(best)): best = k
        return best
    hits = []
    for a, v in aliases(d, s).items():
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", sen): hits.append((m.start(), m.end(), v))
    hits = [h for h in hits if not any(o[0] <= h[0] and h[1] <= o[1] and (o[1] - o[0]) > (h[1] - h[0]) for o in hits)]
    return max(hits, key=lambda h: (h[0], h[1] - h[0]))[2] if hits else None


def evidence(d, s, window):
    out = []
    for i, ln in enumerate(window):
        if not ln.startswith("User:"): continue
        for j, sen in enumerate(_sents(ln)):
            v = sent_value(d, s, sen)
            if v is not None: out.append({"line": i, "sent": j, "value": v, "cue": bool(CUE.search(sen))})
    return out


def same(a, b): return a == b or (a not in (None, "dontcare") and b not in (None, "dontcare") and NT.says(str(a), str(b)))


def native_source(ev, native_value):
    m = [x for x in ev if same(x["value"], native_value)]
    return m[-1] if m else None
