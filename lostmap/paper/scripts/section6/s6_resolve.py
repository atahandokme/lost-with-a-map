"""Deterministic, update-aware historical-evidence value resolver + LM-output parsers (Section 6 whole-query arms).
resolve(d, s, window): scan the VISIBLE window's USER lines only (latest line first; within a line, latest sentence
first) and return the value the user most recently stated for slot s of domain d:
  - explicit "don't care about the <slot word>" -> "dontcare"  (compiled as omission = DB wildcard)
  - parking / internet: a sentence with the keyword and no '?' (questions are requests); a negation cue before the
    keyword (n't, not, no, without) -> "no", else "yes"
  - stars: "<digit> star"
  - name: longest canonical DB name (v2 canonical-name map) contained in the canonicalised sentence
  - otherwise: legal DB values of (d, s) plus frozen aliases (E7.VALNORM + the surface forms below), whole-word match;
    longest match wins, then the latest position in the sentence
  - nothing found -> None (the caller keeps the native value or omits the slot)
No system text, no future turns, no gold. Aliases fixed before any whole-query run."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "breakpoint"))
import bp_common as C
E7, NT, CN, PP = C.E7, C.NT, C.CN, C.PP
DB = PP.load_db(); VOC = C.value_vocab()
EXTRA = {"guest house": "guesthouse", "concert hall": "concerthall", "swimming pool": "swimmingpool", "night club": "nightclub",
         "multiple sports": "mutliple sports", "moderately": "moderate", "expensively": "expensive", "cheaply": "cheap"}
SLOTWORD = {"area": r"area|part of town|location", "pricerange": r"price(?: range)?|cost", "food": r"food|cuisine", "type": r"type",
            "name": r"name", "stars": r"stars?|rating", "parking": r"parking", "internet": r"internet|wifi|wi-fi"}
NEG = re.compile(r"(n't|\bnot\b|\bno\b|\bwithout\b)")


def _sents(line):
    body = line.split(": ", 1)[-1].lower()
    return [s for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]


def aliases(d, s):
    out = {v: v for v in VOC.get((d, s), [])}
    for k, v in list(E7.VALNORM.items()) + list(EXTRA.items()):
        if v in out: out[k] = v
    return out


def resolve(d, s, window):
    users = [ln for ln in window if ln.startswith("User:")]
    for ln in reversed(users):
        for sen in reversed(_sents(ln)):
            if re.search(r"(do n't|don't|do not|does n't|doesn't) (really )?(care|matter)", sen) and re.search(r"\b(" + SLOTWORD[s] + r")\b", sen):
                return "dontcare"
            if s in ("parking", "internet"):
                m = re.search(r"\b(" + SLOTWORD[s] + r")\b", sen)
                if m and "?" not in sen: return "no" if NEG.search(sen[:m.start()]) else "yes"
                continue
            if s == "stars":
                m = re.findall(r"\b([0-5])[\s-]*star", sen)
                if m and m[-1] in VOC.get((d, s), []): return m[-1]
                continue
            if s == "name":
                cs = E7._canon_name(sen); best = None
                for k in E7._name_map(DB, d):
                    if len(k) > 3 and re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", cs) and (best is None or len(k) > len(best)): best = k
                if best: return best
                continue
            hits = []
            for a, v in aliases(d, s).items():
                for m in re.finditer(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", sen): hits.append((m.start(), m.end(), v))
            hits = [h for h in hits if not any(o[0] <= h[0] and h[1] <= o[1] and (o[1] - o[0]) > (h[1] - h[0]) for o in hits)]   # drop nested shorter matches
            if hits: return max(hits, key=lambda h: (h[0], h[1] - h[0]))[2]                                                   # latest mention wins
    return None


def allowed_text(d, E, voc):
    return "; ".join(f"{s}: {' | '.join(voc[(d, s)])}" for s in E if (d, s) in voc and s not in ("name", "food"))


def _canon_fields(d, pairs, E):
    q = "domain: " + d + "".join(f"; {k}: {v}" for k, v in pairs if k in E and v not in (None, ""))
    return CN.parse_query_v2(q)[1]


def parse_state(text, d, E):
    t = text.split("}")[0] + "}"
    try: obj = json.loads(t)
    except Exception:
        obj = dict(re.findall(r'"([a-z ]+)"\s*:\s*"([^"]*)"', t))
        if not obj: return None
    pairs = [(str(k).replace(" ", "").lower(), str(v)) for k, v in obj.items() if not isinstance(v, (dict, list))]
    return _canon_fields(d, pairs, E)


def parse_rewrite(text, d, E):
    first = text.split("\n")[0]
    qd, qr = CN.parse_query_v2(first)
    return None if qd != d else {k: v for k, v in qr.items() if k in E}
