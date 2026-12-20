#!/usr/bin/env python
"""Slot-aware CURRENT / CONFLICTING source spans for the source-binding experiment (protocol v2).

Built on the frozen oracle rule in scripts/phase11/oracle_labels.py (latest in-window USER line whose text
supports the value, rendering-normalized word match), with two differences, both stated:

1. COORDINATE FIX. oracle_labels.locate returns spans relative to the line text AFTER the "User: " prefix,
   but VA._cols_for adds them to the start of the FULL line. Every P11/P12/P13 source bias therefore landed
   6 characters left of the value ("cheap" -> "ant a"). Here spans are shifted into full-line coordinates and
   ASSERTED to cover the value text before any column is produced.
2. SLOT SCOPE. A slot is BINDING-ELIGIBLE at turn t iff it has a current gold value v_t(s) (CONSTRAIN slot) and
   at least one earlier value v != v_t(s) for the same slot (a genuine supersession). CURRENT spans are taken
   only for binding-eligible slots (P11 promoted every current slot; that would reintroduce slot-admission
   pressure, which this experiment must avoid). CONFLICTING spans are every localizable superseded value of a
   binding-eligible slot, all receiving the same -beta (P11 convention: all superseded values).

No future information: gold_now is the tracker state at t (derived from the dialogue so far) and prior_vals
accumulates gold values of turns < t only. Nothing about the model's query is consulted.
"""
import sys
from pathlib import Path

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "scripts" / "phase11")); sys.path.insert(0, str(R / "scripts"))
import oracle_labels as OL

VA, NT, PP = OL.VA, OL.NT, OL.PP
C = OL.C


def _full_line(lines, li, sp):
    """Shift a stripped-text span into full-line coordinates and verify it covers the value."""
    line = lines[li]
    body = line.split(": ", 1)[-1] if ": " in line else line
    pl = len(line) - len(body)
    assert line[pl:] == body
    return (sp[0] + pl, sp[1] + pl)


def locate_full(value, lines, win_start, upto_line):
    got = OL.locate(value, lines, win_start, upto_line)
    if not got:
        return None
    li, sp = got
    fs = _full_line(lines, li, sp)
    # the addressed text must itself support the value (same normalized word match as locate)
    assert VA.norm_span_in(lines[li][fs[0]:fs[1]], str(value)) is not None, \
        f"span check failed: {lines[li][fs[0]:fs[1]]!r} vs {value!r}"
    return li, fs


def label(gold_now, prior_vals, dom, lines, win_start, t):
    """-> {slot: {"current": value, "cur_span": (li, span)|None, "old": [(value, (li, span)|None), ...]}}
    for binding-eligible slots only, plus stats."""
    con = set(PP.CONSTRAIN.get(dom, ()))
    upto = 2 * t
    out, st = {}, {"eligible_slots": 0, "cur_unlocalized": 0, "old_unlocalized": 0, "old_total": 0}
    for k, v in gold_now.items():
        if k not in con:
            continue
        olds = sorted(x for x in prior_vals.get(k, set()) if x != v)
        if not olds:
            continue
        st["eligible_slots"] += 1
        cs = locate_full(v, lines, win_start, upto)
        st["cur_unlocalized"] += int(cs is None)
        ol = []
        for ov in olds:
            s = locate_full(ov, lines, win_start, upto)
            st["old_total"] += 1; st["old_unlocalized"] += int(s is None)
            if s and cs and s == cs:
                s = None                                   # identical span cannot be both; current wins
            ol.append((ov, s))
        out[k] = {"current": v, "cur_span": cs, "old": ol}
    return out, st


def spans(lab, which):
    """which in {"current", "old"} -> list of (li, span) over all binding-eligible slots."""
    if which == "current":
        return [x["cur_span"] for x in lab.values() if x["cur_span"]]
    return [s for x in lab.values() for _v, s in x["old"] if s]


def cols(span_list, ls, MK, off, c_off, H, pre_len):
    ptrs = [{"turn": li // 2, "span": list(sp)} for li, sp in span_list]
    return sorted(VA._cols_for(ptrs, ls, MK, off, c_off, H, pre_len)) if ptrs else []
