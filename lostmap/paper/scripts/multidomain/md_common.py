"""Multi-domain extension (Appendix E.6, Table 43): the Base-MD prompt, the multi-line parser and the multi-domain scorer.

The single-domain parser, executor and resolver are imported unchanged. Outputs of the multi-domain steps are under
results/multidomain/ (manifests, drafts, readouts, evaluations) and data/multidomain/ (decision-layer states).
"""
import os, re, sys
from pathlib import Path
os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / "scripts/section6"), str(R / "scripts/breakpoint"), str(R / "scripts")]
import bp_common as C
import s53_run as S

CN, PP, NT = C.CN, C.PP, C.NT
OUT = R / "results/multidomain"
STATES = Path(os.environ.get("LWAM_DATA", str(R / "data"))) / "multidomain"
DOMS = ("hotel", "restaurant", "attraction")
QUERY_STEP_MD = ("\n\n[SEARCH]\nWrite the search constraints for the user's current request, using only what the user has told you. Write one line for each domain the user is currently constraining. "
                 "The domain is chosen from hotel, restaurant, attraction. Use only these slot names: area, pricerange, food, type, stars, parking, internet, name. Write each domain only once. "
                 "Use the user's own words for the values. For example, a user constraining two domains gives:\ndomain: hotel; name: rosa's bed and breakfast\ndomain: restaurant; food: austrian; name: oak bistro\nNow write the lines for this user.\n")
MD_TOKENS = 120   # the single-domain budget is 40 for one line
_BARE = re.compile(r"^[\s\-*.\"']*(hotel|restaurant|attraction)[\s\-*.\"']*$", re.I); _KEY = re.compile(r"^\s*[-*.\s]*(domain|hotel|restaurant|attraction)\s*[:=]", re.I)
nd = lambda d: {k: ("yes" if k in ("parking", "internet") and v == "free" else v) for k, v in (d or {}).items() if v != "dontcare"}   # corrected scorer
ES = lambda d: [s for s in PP.CONSTRAIN.get(d, ()) if s in C.SLOTS]
DQ = [(d, s) for d in DOMS for s in PP.CONSTRAIN[d] if s in C.SLOTS]   # domain-qualified slot heads
window = lambda context_text: context_text.split("\n")[-C.E7.CTX:]


def segments(text):
    """One segment per query: a new segment starts at a newline, or inside a line at `domain:` or a bare domain token between semicolons."""
    out, inline = [], 0
    for ln in text.split("\n"):
        if not ln.strip(): continue
        cur = []
        for part in ln.split(";"):
            if cur and (_KEY.match(part) or _BARE.match(part)):
                out.append(";".join(cur)); cur = []; inline += 1
            cur.append(part)
        out.append(";".join(cur))
    return out, inline


def parse_md(text):
    """-> {dom: {slot: raw value}}, diagnostics. A segment counts only if it names an executable domain explicitly (`domain:` key,
    `hotel:`-style key or a leading bare token). A domain's segments are joined and read by the single-domain parser
    (parse_query_v2), so its merge and overwrite order apply: a later value for a slot overwrites an earlier one."""
    segs, inline = segments(text); by = {}; dup = junk = 0
    for s in segs:
        first = s.split(";", 1)[0]
        if not (_KEY.match(first) or _BARE.match(first)): junk += 1; continue
        d = CN.parse_query_v2(s)[0]
        if d not in DOMS: junk += 1; continue
        if d in by: dup += 1
        by.setdefault(d, []).append(s)
    q = {d: (CN.parse_query_v2("\n".join(L))[1] or {}) for d, L in by.items()}
    return q, {"inline": inline, "dup": dup, "junk": junk, "n_seg": len(segs)}


def serialize(q):
    """One line per domain in DOMS order, slots in CONSTRAIN order; dontcare is omitted."""
    L = []
    for d in DOMS:
        if d in q:
            f = nd(q[d]); L.append("domain: " + d + "".join(f"; {k}: {f[k]}" for k in PP.CONSTRAIN[d] if k in f))
    return "\n".join(L)


def split_gold(golds):
    """required = domains with a constraint other than dontcare; optional = active domains whose only constraints are dontcare
    (a line for these is neither required nor extra, but any slot on it is wrong)."""
    R_ = {d: nd(g) for d, g in golds.items() if nd(g)}; O_ = {d for d, g in golds.items() if g and not nd(g)}
    return R_, O_


def score_md(text, golds, db):
    """Turn exact (every required domain line exact, no extra domain), per-domain exact and database equivalence, domain-set
    and slot counts."""
    q, diag = parse_md(text); R_, O_ = split_gold(golds)
    ex = {d: nd(S.execq(d, r, d)) for d, r in q.items()}
    gnames = {d: {(h.get("name") or "").lower() for h in PP.query(db, d, g)} for d, g in R_.items()}; per_ex, per_db = {}, {}
    for d, g in R_.items():
        per_ex[d] = int(d in ex and ex[d] == g)
        names = C.E7.db_block(db, d, q[d])[1] if d in q else []
        per_db[d] = int(bool(names) and set(names) == gnames[d])
    pred = set(ex) - O_; gold = set(R_); tp_d = len(pred & gold)
    extra = pred - gold; opt_ok = all(not ex.get(d) for d in O_)
    exact = int(all(per_ex.values()) and not extra and opt_ok and (bool(R_) or bool(set(ex) & O_)))   # no required domain: an optional domain must be named with no slots
    tp = fp = fn = 0
    for d, e in ex.items():
        g = R_.get(d, {})
        for s, v in e.items(): tp += g.get(s) == v; fp += g.get(s) != v
    for d, g in R_.items():
        for s, v in g.items(): fn += ex.get(d, {}).get(s) != v
    return {"exact": exact, "per_exact": per_ex, "per_db": per_db, "dom_tp": tp_d, "dom_fp": len(extra), "dom_fn": len(gold - pred),
            "tp": tp, "fp": fp, "fn": fn, "pred_domains": sorted(ex)}


def lines_text(q): return "\n".join("domain: " + d + "".join(f"; {k}: {v}" for k, v in q[d].items()) for d in DOMS if d in q)


def manifest(split):
    import json
    return [json.loads(l) for l in open(OUT / f"md_{split}.jsonl")]


def drafts_and_states(model, split, n_expected=None):
    """Base-MD drafts and decision-layer states of a split, in manifest order (from md_extract.py shards)."""
    import glob, json
    import numpy as np
    fs = sorted(glob.glob(str(STATES / model / f"{split}_shard*of*.json")), key=lambda f: int(f.split("_shard")[1].split("of")[0]))
    if not fs: raise SystemExit(f"no states for {model} {split}: run md_extract.py")
    J = [json.load(open(f)) for f in fs]
    if len({j["nshard"] for j in J}) != 1 or len(J) != J[0]["nshard"]: raise SystemExit(f"{model} {split}: incomplete shards")
    man = manifest(split); idx = {r["step_id"]: i for i, r in enumerate(man)}
    ids = [r["step_id"] for j in J for r in j["rows"]]
    if len(ids) != len(set(ids)) or set(ids) != set(idx): raise SystemExit(f"{model} {split}: shards are not a disjoint union of the manifest")
    X = np.concatenate([np.asarray(np.load(f.replace(".json", ".npy"), mmap_mode="r"), np.float32) for f in fs])
    order = np.array([idx[i] for i in ids]); H = np.zeros_like(X); H[order] = X
    drafts = {r["step_id"]: r.get("draft") for j in J for r in j["rows"]}
    return man, [drafts[r["step_id"]] for r in man], H, J[0]["layer"]
