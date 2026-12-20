"""Multi-domain extension: the controller SAC-MD (no model call).

Each drafted domain line is edited by the single-domain controller at (.70, .50) with evidence protection, cue-based
value updates and the legality filter (line_sac). Then a drafted domain whose domain posterior is below tau_dom_del is
removed unless the user has stated a value for one of its slots, and an undrafted domain whose posterior is above tau_dom
is added with the slots above .70 that have legal user evidence. A result that does not parse back to itself falls back to
the draft. SAC-MD reads the posteriors from the readout heads (md_fit.py); SAC-MD-Text from the text heads (md_text_fit.py).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import md_common as MD
import s6_run as X, s6_resolve2 as RS2
C, PP, CN = MD.C, MD.PP, MD.CN
ATH, DTH = .70, .50
ES = MD.ES


def evid(d, win): return {s: RS2.evidence(d, s, win) for s in ES(d)}


def line_sac(d, qraw, ev_by_slot, p, VOC, db):
    """-> (fields, compiled text, log); fields is None when the line stays as drafted."""
    E = ES(d); qs = {k: v for k, v in qraw.items() if k in E and X.legal(d, k, v, VOC, db)}
    K = [s for s in E if s in qs]; dele = [s for s in K if p[s] < DTH]; add = [s for s in E if s not in qs and p[s] > ATH]; vetoed = []
    for s in list(dele):
        ev = ev_by_slot[s]
        if ev and ev[-1]["value"] != "dontcare": dele.remove(s); vetoed.append(s)
    keys = [s for s in E if (s in K and s not in dele) or s in add]; fields = {}
    for s in keys:
        ev = ev_by_slot[s]; lt = ev[-1] if ev else None; nat = qs.get(s)
        if nat is None: v = lt["value"] if lt else None
        else:
            ns = RS2.native_source(ev, nat)
            newer = lt is not None and not RS2.same(lt["value"], nat) and (ns is None or (lt["line"], lt["sent"]) > (ns["line"], ns["sent"]))
            v = lt["value"] if (newer and lt is not None and lt["cue"]) else nat
        if v == "dontcare": continue
        if v is not None and X.legal(d, s, v, VOC, db): fields[s] = v
        elif nat is not None: fields[s] = nat
    text = "domain: " + d + "".join(f"; {k}: {fields[k]}" for k in E if k in fields)
    ok = CN.parse_query_v2(text) == (d, fields); changed = ok and CN.parse_query_v2(text) != (d, qraw)
    return (fields if changed else None), text, {"del": dele, "add": [s for s in add if s in fields], "ok": int(ok), "vetoed": vetoed}


def legality_only(d, qraw, VOC, db):
    E = ES(d); return {s: qraw[s] for s in E if s in qraw and X.legal(d, s, qraw[s], VOC, db)}


def add_line(d, ev_by_slot, p, tau_add, VOC, db):
    F = {}
    for s in ES(d):
        if p[s] > tau_add:
            ev = ev_by_slot[s]; lt = ev[-1] if ev else None
            if lt and lt["value"] != "dontcare" and X.legal(d, s, lt["value"], VOC, db): F[s] = lt["value"]
    return F


def sac_md(draft, ev, pdom, pslot, tau_dom, tau_del, VOC, db, tau_add=.70):
    """pdom {domain: p}; pslot(d) -> {slot: p}; ev(d) -> evidence by slot. -> (text, log); the draft on any validation failure."""
    q, _ = MD.parse_md(draft); log = {"add_dom": [], "del_dom": [], "del_veto": [], "fallback": 0, "line_edit": 0}
    out = {}
    for d, qr in q.items():
        f, _t, _l = line_sac(d, qr, ev(d), pslot(d), VOC, db)
        if f is not None: log["line_edit"] += 1
        out[d] = f if f is not None else qr
    for d in list(out):
        if pdom[d] < tau_del:
            if any(e and e[-1]["value"] != "dontcare" for e in ev(d).values()): log["del_veto"].append(d)
            else: del out[d]; log["del_dom"].append(d)
    for d in MD.DOMS:
        if d not in q and pdom[d] > tau_dom:
            F = add_line(d, ev(d), pslot(d), tau_add, VOC, db)
            if F: out[d] = F; log["add_dom"].append(d)
    if not out and q: log["fallback"] = 1; return draft, log
    text = MD.lines_text(out)
    if not out: return draft, log
    if MD.parse_md(text)[0] != out: log["fallback"] = 1; return draft, log
    return text, log


def legal_draft(draft, VOC, db):
    """Base-MD with the legality filter only (the single-domain floor of the threshold choice)."""
    q = MD.parse_md(draft)[0]; o = {d: legality_only(d, r, VOC, db) for d, r in q.items()}; t = MD.lines_text(o)
    return t if MD.parse_md(t)[0] == o and o else draft


def posteriors(Pdom, Pdq, i):
    """(pdom, pslot) of turn i from posterior arrays over DOMS and DQ."""
    dqi = {p: j for j, p in enumerate(MD.DQ)}
    return {d: float(Pdom[i, j]) for j, d in enumerate(MD.DOMS)}, (lambda d: {s: float(Pdq[i, dqi[(d, s)]]) for s in ES(d)})


class Evidence:
    """Resolver evidence per turn and domain, computed once."""
    def __init__(self, rows): self.win = [MD.window(r["context_text"]) for r in rows]; self.cache = {}

    def __call__(self, i):
        def f(d):
            if (i, d) not in self.cache: self.cache[(i, d)] = evid(d, self.win[i])
            return self.cache[(i, d)]
        return f
