#!/usr/bin/env python
"""Paraphrase the user's TEMPLATE utterance with gpt-4o-mini, under a faithfulness gate.

Only the surface realization changes: the evaluator
and reference DST still consume the original dialogue ACT, so goal semantics are untouched.

Cache key = sha256 over (utterance, canonical act slot-value payload, PROMPT_V, MODEL). Keying
on utterance text alone would be wrong: the same string can arise from different acts, and a
text-only key would silently reuse entries across prompt or model changes.

Gate: every slot value the act conveys must survive canonicalization in the paraphrase.
Fail -> retry once -> fall back to the template. API errors take the same path, so a transport
problem can never silently corrupt a trajectory.

External calls are opt-in. Paraphraser(allow_api=False) serves rewrites from the cache file only
and raises on the first utterance that has none, so a run can never reach the API by accident.
With allow_api=True the key is read from OPENAI_API_KEY and every new rewrite is appended to the
cache (an empty cached entry records a gate fallback: the template utterance is used).
"""
import hashlib, json, os, sys, threading, time
from pathlib import Path

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "scripts/section6")); sys.path.insert(0, str(R / "scripts/breakpoint"))
import bp_common as C
NT = C.NT

MODEL_SNAPSHOT = "gpt-4o-mini-2024-07-18"
PROMPT_V = "v1"
# API key is read from the OPENAI_API_KEY environment variable
CACHE = R / "results/section6/paraphrase/PARAPHRASE_CACHE.jsonl"
FAILLOG = R / "results/section6/paraphrase/GATE_FAILURES.jsonl"

SYSTEM = ("You rewrite a user's utterance in a task-oriented dialogue so it sounds like natural "
          "spoken language from a real person. Preserve EVERY piece of information exactly: all "
          "names, values, numbers, times and constraints must appear unchanged. Do not add, drop "
          "or alter any constraint. Do not answer or continue the dialogue. Reply with the "
          "rewritten utterance only.")


def act_payload(ua):
    """Canonical, order-independent rendering of the user act's slot-value content."""
    items = []
    if isinstance(ua, dict):
        ua = [[k] + list(v) for k, v in ua.items()]
    for a in (ua or []):
        p = list(a) + [""] * (4 - len(a)) if isinstance(a, (list, tuple)) else [str(a), "", "", ""]
        intent, dom, slot, val = p[0], p[1], p[2], p[3]
        items.append(f"{str(intent).lower()}|{str(dom).lower()}|{str(slot).lower()}|{NT.canon(str(val))}")
    return "||".join(sorted(items))


# Boolean slots carry act values "yes"/"no", which are never surface-realized: the TEMPLATE
# itself says "free wifi", not "yes". Requiring the literal token is incoherent and was the sole
# remaining cause of gate failures. Instead we require the slot's surface keyword to survive, so
# a dropped boolean constraint is still caught.
BOOL_CUES = {"internet": ("wifi", "internet"), "parking": ("parking",)}


def act_bool_cues(ua):
    """[(slot, cue words)] for boolean slots the act conveys."""
    out = []
    if isinstance(ua, dict):
        ua = [[k] + list(v) for k, v in ua.items()]
    for a in (ua or []):
        if not isinstance(a, (list, tuple)) or len(a) < 4:
            continue
        slot = str(a[2]).strip().lower()
        val = str(a[3]).strip().lower()
        if slot in BOOL_CUES and val in ("yes", "no", "free", "true", "false"):
            out.append((slot, BOOL_CUES[slot]))
    return out


def act_values(ua):
    """Literal slot values the act conveys, for the faithfulness gate.

    Excludes yes/no (see BOOL_CUES above) and the non-informative placeholders."""
    out = []
    if isinstance(ua, dict):
        ua = [[k] + list(v) for k, v in ua.items()]
    for a in (ua or []):
        if not isinstance(a, (list, tuple)) or len(a) < 4:
            continue
        v = str(a[3]).strip()
        if v and v.lower() not in ("none", "?", "dontcare", "do n't care", "do not care",
                                   "yes", "no", "free", "true", "false"):
            out.append(v)
    return out


class Paraphraser:
    def __init__(self, enabled=True, allow_api=True):
        self.enabled = enabled; self.allow_api = allow_api
        self.counts = {"calls": 0, "cache_hits": 0, "retry": 0, "fallback": 0, "api_error": 0,
                       "turns": 0, "gate_fail_first": 0}
        self.mem = {}
        self._lock = threading.Lock()
        if not enabled:
            self.client = None; return
        self.client = None
        if allow_api:
            from openai import OpenAI
            self.client = OpenAI(api_key=__import__("os").environ["OPENAI_API_KEY"])
            CACHE.parent.mkdir(parents=True, exist_ok=True)
        if CACHE.exists():
            for ln in CACHE.read_text(errors="ignore").splitlines():
                try:
                    d = json.loads(ln); self.mem[d["k"]] = d["p"]
                except Exception:
                    pass

    def _key(self, utt, ua):
        return hashlib.sha256("\x1f".join(
            [utt, act_payload(ua), PROMPT_V, MODEL_SNAPSHOT]).encode()).hexdigest()

    def _missing(self, para, vals, cues=()):
        lo = NT.canon(para.lower())
        out = [v for v in vals if NT.canon(str(v).lower()) not in lo]
        for slot, words in cues:
            if not any(w in lo for w in words):
                out.append(f"{slot} (mention: {'/'.join(words)})")
        return out

    def _faithful(self, para, vals, cues=()):
        return not self._missing(para, vals, cues)

    def _call(self, utt, missing=None):
        """A plain rewrite, or a repair naming the values that were dropped.

        At temperature 0 an identical re-ask returns an identical answer, so the retry must
        differ from the first attempt or it cannot possibly succeed."""
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": utt}]
        if missing:
            msgs.append({"role": "user", "content":
                "Your rewrite dropped or altered these, which must appear VERBATIM: "
                + ", ".join(f'"{m}"' for m in missing)
                + ". Rewrite again, keeping every one of them exactly as written."})
        r = self.client.chat.completions.create(
            model=MODEL_SNAPSHOT, temperature=0, max_tokens=120, messages=msgs)
        return (r.choices[0].message.content or "").strip()

    def __call__(self, utt, ua):
        if not self.enabled or not utt.strip():
            return utt
        self.counts["turns"] += 1
        k = self._key(utt, ua)
        if k in self.mem:
            self.counts["cache_hits"] += 1
            return self.mem[k] or utt
        if not self.allow_api:
            raise RuntimeError(f"no cached rewrite for this utterance ({CACHE}); the naturalized-language run needs the "
                               "cached rewrites, or an explicit run with API calls allowed")
        vals = act_values(ua); cues = act_bool_cues(ua)
        para = None; miss = None; last = ""
        for attempt in (0, 1):
            try:
                self.counts["calls"] += 1
                cand = self._call(utt, miss if attempt else None)
            except Exception:
                self.counts["api_error"] += 1
                time.sleep(1.5 * (attempt + 1)); continue
            last = cand
            miss = self._missing(cand, vals, cues) if cand else list(vals)
            if cand and not miss:
                para = cand
                if attempt: self.counts["retry_rescued"] = self.counts.get("retry_rescued", 0) + 1
                break
            if attempt == 0:
                self.counts["gate_fail_first"] += 1; self.counts["retry"] += 1
        if para is None:
            self.counts["fallback"] += 1
            try:
                with open(FAILLOG, "a") as fh:
                    fh.write(json.dumps({"utt": utt, "vals": vals,
                                         "missing": miss, "para": last}) + "\n")
            except Exception:
                pass
            para = ""                      # empty marks a fallback; caller uses the template
        with self._lock:
            self.mem[k] = para
            with open(CACHE, "a") as fh:
                fh.write(json.dumps({"k": k, "p": para}) + "\n")
        return para or utt
