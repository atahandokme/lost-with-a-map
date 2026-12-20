#!/usr/bin/env python
"""Primary cause of each SAC-P query that stays inexact on human-authored text (Appendix E.5, Table 41).

  failure_causes.py MODEL [MODEL ...] [--out FILE]      (default results/section6/text_selectors/FAILURE_CAUSES.json)

Reads the fixed-prefix replay of the 4,490 human-authored turns (results/section6/text_selectors/replay_e11_<model>.json,
step text_replay_e11) and their windows (texts_e11.jsonl, step text_windows); the user evidence of each slot is
recomputed from the window with the controller's resolver. Corrected scorer (dontcare removed, free read as yes).
Every reference slot the SAC-P query gets wrong, and every extra slot it adds, gets one cause; a turn's primary cause
is the first in the fixed order (i) to (vi):
  (i)   the Base LM domain is wrong or unparsable (the controller keeps it)
  (ii)  the reference value has no user-side evidence (not in the resolver's evidence nor in a user line)
  (iii) a user line mentions the value but the resolver did not return it
  (iv)  the draft carries the slot with another value, the user's latest value equals the reference, no update cue
  (v)   the probe decision is wrong although evidence is available
  (vi)  other
Also: inexact SAC-P queries, and how many of them were already inexact for the Base LM. The paper reports Qwen-7B-IT
and Llama-8B-IT. No model call.
"""
import collections, json, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(R / "scripts/breakpoint"), str(R / "scripts")]
import bp_common as C, s6_resolve2 as RS2
import scorer as SC

OUT = R / "results/section6/text_selectors"
NT = C.NT; nd = SC.normalize
NUMW = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "0": "zero"}
ORDER = ["i", "ii", "iii", "iv", "v", "vi"]


def lex(s, v, line):
    """Lexical mention of value v of slot s in one line."""
    lo = line.lower()
    if s == "name": c = C.E7._canon_name(str(v)); return bool(c) and c in C.E7._canon_name(line)
    if s == "parking": return "parking" in lo
    if s == "internet": return any(w in lo for w in ("internet", "wifi", "wi-fi", "wi fi"))
    if s == "stars": return any(re.search(rf"\b{re.escape(w)}\s*-?\s*stars?\b", lo) for w in (str(v), NUMW.get(str(v), "@@")))
    c = NT.canon(str(v)); return bool(c) and re.search(rf"(?<![a-z0-9]){re.escape(c)}(?![a-z0-9])", NT.canon(lo)) is not None


def where(s, v, win):
    u = any(lex(s, v, l[len("User: "):]) for l in win if l.startswith("User:"))
    y = any(lex(s, v, l[len("System: "):]) for l in win if l.startswith("System:"))
    return u, y


def classify(r, win, evidence):
    if r["draft_qdom"] != r["domain"]:
        return "i", [{"cat": "i", "sub": "unparsable" if r["draft_qdom"] not in C.DOMS else "wrong_domain"}]
    g, e, d = nd(r["gold"]), nd(r["SAC-P"]["exec"]), nd(r["draft_qraw"]); p = r["p"]["SAC-P"]; lg = r["log"]["SAC-P"] or {}; errs = []
    for s, gv in g.items():
        if e.get(s) == gv: continue
        ev = evidence.get(s, []); found = any(RS2.same(x["value"], gv) for x in ev); latest = bool(ev) and RS2.same(ev[-1]["value"], gv)
        u, y = where(s, gv, win); base = {"slot": s}
        if s not in p: errs.append({**base, "cat": "vi", "sub": "slot_not_executable"}); continue
        if not found and not u: errs.append({**base, "cat": "ii", "sub": ("empty_evidence" if not ev else "evidence_other_value") + "|" + ("system_introduced" if y else "implicit_other")}); continue
        if not found and u: errs.append({**base, "cat": "iii", "sub": "lexical_user_mention_unmatched"}); continue
        if s in e:   # wrong value, reference value in the evidence
            if latest and not ev[-1]["cue"]: errs.append({**base, "cat": "iv", "sub": "latest_is_reference_no_cue"})
            elif latest: errs.append({**base, "cat": "vi", "sub": "cue_present_not_rebound"})
            else: errs.append({**base, "cat": "vi", "sub": "later_user_value_differs"})
            continue
        # missing, reference value in the evidence
        if s in d and s in lg.get("executed_del", []): errs.append({**base, "cat": "v", "sub": "evidenced_slot_deleted"})
        elif s not in d and p[s] <= .70: errs.append({**base, "cat": "v", "sub": "not_added"})
        elif not latest and s not in d: errs.append({**base, "cat": "vi", "sub": "later_user_value_differs"})
        else: errs.append({**base, "cat": "vi", "sub": "selected_value_illegal_or_dontcare"})
    for s, v in e.items():
        if s in g: continue
        ev = evidence.get(s, []); base = {"slot": s}
        if s in lg.get("executed_add", []): errs.append({**base, "cat": "v", "sub": "added_not_in_reference"})
        elif ev and ev[-1]["value"] != "dontcare": errs.append({**base, "cat": "vi", "sub": "user_evidenced_not_in_reference"})
        elif p.get(s, 1) >= .50: errs.append({**base, "cat": "v", "sub": "unsupported_kept"})
        else: errs.append({**base, "cat": "vi", "sub": "extra_other"})
    if not errs: raise SystemExit(f"{r['key']}: inexact SAC-P query without a classified error")
    return min((x["cat"] for x in errs), key=ORDER.index), errs


def main():
    models = sys.argv[1:]
    out = Path(models.pop(models.index("--out") + 1)) if "--out" in models else OUT / "FAILURE_CAUSES.json"
    if "--out" in models: models.remove("--out")
    if not models: raise SystemExit(__doc__)
    if not all(RS2.DB.get(d) for d in ("hotel", "restaurant", "attraction")):   # the resolver's values come from the database
        raise SystemExit("the MultiWOZ database is not in the work directory (data/raw/multiwoz22/db): run this step through the Section 6 launcher")
    W = {x["key"]: x["text"].split("\n") for x in map(json.loads, open(OUT / "texts_e11.jsonl"))}
    exact = lambda r, a: int(r[a]["qdom"] == r["domain"] and nd(r[a]["exec"]) == nd(r["gold"]))
    res = {}
    for m in models:
        rows = json.load(open(OUT / f"replay_e11_{m}.json"))["rows"]; c = collections.Counter(); sub = collections.Counter(); base_bad = 0
        for r in rows:
            if exact(r, "SAC-P"): continue
            win = W[r["key"]]; evidence = {s: RS2.evidence(r["draft_qdom"], s, win) for s in r["E"]}
            cause, errs = classify(r, win, evidence); c[cause] += 1; base_bad += not exact(r, "Base")
            sub[cause + "|" + next(x["sub"] for x in errs if x["cat"] == cause)] += 1
        n = sum(c.values())
        res[m] = {"turns": len(rows), "inexact": n, "already_inexact_for_base": base_bad, "counts": {k: c[k] for k in ORDER},
                  "shares": {k: c[k] / n if n else None for k in ORDER}, "sub": dict(sorted(sub.items()))}
        print(f"{m}: {len(rows)} turns, {n} inexact SAC-P queries ({base_bad} already inexact for the Base LM); "
              + "  ".join(f"({k}) {c[k] / n:.3f}" for k in ORDER if n))
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1)); print("wrote", out)


if __name__ == "__main__":
    main()
