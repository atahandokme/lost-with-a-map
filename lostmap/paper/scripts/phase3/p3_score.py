#!/usr/bin/env python
"""Phase-III scoring layer: the deterministic UPDATE and the Stage-2 metrics.

Fixed by PREREG_PHASE3_DEV sections 3 and 4, before any writer exists. Gold transitions come from
stage0_audit.transitions, so the labels the audit reports and the labels the writers are scored against are
the same function, not two copies of a rule.

Deterministic UPDATE (identical for every writer):
  accepted SET   overwrites the slot's current value
  accepted CLEAR removes the slot
  KEEP, and absence of the slot from the operation list, both leave the slot unchanged
Absence of a slot from the current user turn never implies CLEAR. One authoritative value per slot; superseded
values go to a provenance log and are never current constraints.
"""
import sys, collections
from pathlib import Path
import importlib.util as iu
import numpy as np

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]


def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m


S0 = _L("stage0", R / "scripts" / "phase3" / "stage0_audit.py")
transitions, verbatim = S0.transitions, S0.verbatim
E7, NT, CN, PP = S0.E7, S0.NT, S0.CN, S0.PP


def apply_ops(state, ops, t):
    """The deterministic UPDATE. Returns (new state, provenance entries). Only accepted ops mutate."""
    new = dict(state); prov = []
    for o in ops:
        if o.get("verdict") != "accepted":
            continue
        if o["op"] == "SET":
            if new.get(o["slot"]) != o["value"]:
                prov.append({"t": t, "op": "SET", "slot": o["slot"], "from": new.get(o["slot"]),
                             "to": o["value"], "evidence_turn": o.get("evidence_turn"),
                             "evidence_span": o.get("evidence_span")})
            new[o["slot"]] = o["value"]
        elif o["op"] == "CLEAR":
            if o["slot"] in new:
                prov.append({"t": t, "op": "CLEAR", "slot": o["slot"], "from": new[o["slot"]], "to": None,
                             "evidence_turn": o.get("evidence_turn"), "evidence_span": o.get("evidence_span")})
                new.pop(o["slot"], None)
        # KEEP and absence are both no-ops
    return new, prov


def state_metrics(pred, gold):
    """Turn-level state precision, recall, slot-value F1, exact joint accuracy."""
    p, g = set(pred.items()), set(gold.items())
    hit = len(p & g)
    return {"state_precision": (hit / len(p)) if p else None,
            "state_recall": (hit / len(g)) if g else None,
            "state_f1": (2 * hit / (len(p) + len(g))) if (p or g) else None,
            "exact_joint": int(pred == gold),
            "n_pred": len(p), "n_gold": len(g), "n_hit": hit}


def transition_metrics(pred_ops, gold_ops, prev, gold_cur):
    """SET / CLEAR / KEEP scored as sets of operations, plus the overwrite subset."""
    def sset(ops, op):
        if op == "SET":
            return {(o["slot"], o["value"]) for o in ops if o["op"] == "SET" and o.get("verdict", "accepted") == "accepted"}
        return {o["slot"] for o in ops if o["op"] == op and o.get("verdict", "accepted") == "accepted"}

    ps, gs = sset(pred_ops, "SET"), sset(gold_ops, "SET")
    pc, gc = sset(pred_ops, "CLEAR"), sset(gold_ops, "CLEAR")
    gold_overwrite = {(o["slot"], o["value"]) for o in gold_ops if o["op"] == "SET" and o["kind"] == "correction"}
    gold_keep = {o["slot"] for o in gold_ops if o["op"] == "KEEP"}
    # a slot is "kept" by a writer when it neither SETs it to a different value nor CLEARs it
    pred_mutated = {s for s, _ in ps} | pc
    keep_ok = len([s for s in gold_keep if s not in pred_mutated or (s, prev.get(s)) in ps])

    def prf(p, g):
        hit = len(p & g)
        return ((hit / len(p)) if p else None, (hit / len(g)) if g else None,
                (2 * hit / (len(p) + len(g))) if (p or g) else None)

    sp, sr, sf = prf(ps, gs)
    cp, cr, cf = prf(pc, gc)
    return {"set_precision": sp, "set_recall": sr, "set_f1": sf, "n_set_pred": len(ps), "n_set_gold": len(gs),
            "clear_precision": cp, "clear_recall": cr, "clear_f1": cf, "n_clear_pred": len(pc), "n_clear_gold": len(gc),
            "keep_accuracy": (keep_ok / len(gold_keep)) if gold_keep else None, "n_keep_gold": len(gold_keep),
            "overwrite_hit": len(ps & gold_overwrite), "n_overwrite_gold": len(gold_overwrite)}


def error_types(pred, gold, prev, pred_ops, gold_ops, dom, user=""):
    """The Stage-2 error taxonomy, counted per turn."""
    e = collections.Counter()
    gold_set = {o["slot"]: o["value"] for o in gold_ops if o["op"] == "SET"}
    gold_clear = {o["slot"] for o in gold_ops if o["op"] == "CLEAR"}
    for slot, v in gold.items():
        if slot not in pred:
            e["required_value_omitted"] += 1
        elif pred[slot] != v:
            # a stale value is one the writer kept from the previous state when gold moved on
            if prev.get(slot) == pred[slot] and slot in gold_set:
                e["stale_value_retained"] += 1
                if gold_set[slot] != prev.get(slot):
                    e["missed_overwrite"] += 1
            else:
                e["wrong_value"] += 1
    for slot, v in pred.items():
        if slot not in gold:
            e["unsupported_value_added"] += 1
            if slot not in PP.CONSTRAIN.get(dom, ()):
                e["domain_schema_error"] += 1
    for o in pred_ops:
        if o.get("verdict") != "accepted":
            continue
        if o["op"] == "SET" and o["slot"] not in PP.CONSTRAIN.get(dom, ()):
            e["wrong_slot"] += 1
        if o["op"] == "CLEAR" and o["slot"] not in gold_clear:
            e["false_clear"] += 1
    for slot in gold_clear:
        if not any(o["op"] == "CLEAR" and o["slot"] == slot and o.get("verdict") == "accepted" for o in pred_ops):
            e["missed_clear"] += 1
    # a normalization error: the right slot and the right evidence, but the surface form was not canonicalized,
    # so the value the writer stored is not the canonical value the database and the gold state use
    for slot, v in gold.items():
        if slot in pred and pred[slot] != v and NT.says(user, v) and verbatim(user, pred[slot]):
            e["normalization_error"] += 1
    return dict(e)


def provenance_metrics(pred_ops, users):
    """Evidence quality for writers that emit it. Value-level support is reported separately from
    binding-level support, because the Phase-I gate conflated them."""
    m = collections.Counter()
    for o in pred_ops:
        if o["op"] not in ("SET", "CLEAR"):
            continue
        m["n_mutating"] += 1
        span, et = o.get("evidence_span"), o.get("evidence_turn")
        if not span:
            m["no_evidence"] += 1
            continue
        src = users[et] if isinstance(et, int) and 0 <= et < len(users) else ""
        if str(span).lower().strip() not in str(src).lower():
            m["evidence_not_a_span"] += 1
            continue
        m["evidence_valid_span"] += 1
        if o["op"] == "SET":
            if NT.says(span, o["value"]):
                m["evidence_supports_value"] += 1
            if _binding_supported(span, o["slot"], o["value"]):
                m["evidence_supports_binding"] += 1
        if o.get("verdict") == "accepted" and not (o["op"] == "SET" and _binding_supported(span, o["slot"], o["value"])):
            m["unsupported_accepted_update"] += 1
    return dict(m)


def _binding_supported(span, slot, value):
    """Does the span support slot = value as a CURRENT binding, not merely contain the value token?

    The frozen Phase-I gate asked only whether the value string appeared anywhere in any user turn. This adds
    two requirements that gate did not make: the value must be expressed in THIS span, and the span must also
    name the slot, either by one of the frozen slot synonyms or by a value that is unambiguous for the slot.
    """
    if not NT.says(span, value):
        return False
    low = str(span).lower()
    names = [k for k, v in CN.SLOTKEYS.items() if v == slot]
    if any(n in low for n in names):
        return True
    # a value that belongs to exactly one slot in the schema identifies its slot without naming it
    owners = {s for k, s in CN.SLOTKEYS.items()}
    return _value_is_unambiguous(value, slot, owners)


_VALUE_OWNER = None


def _value_is_unambiguous(value, slot, owners):
    global _VALUE_OWNER
    if _VALUE_OWNER is None:
        _VALUE_OWNER = collections.defaultdict(set)
        space = S0.db_value_space()
        for (dom, s), vals in space.items():
            for v in vals:
                _VALUE_OWNER[v].add(s)
    return _VALUE_OWNER.get(NT.canon(value), set()) == {slot}


def boot_ci(pairs, stat, n=2000, seed=954100):
    """Paired goal-level bootstrap, 2000 draws, fresh default_rng per statistic, percentile CI."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(pairs, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    idx = rng.integers(0, arr.size, size=(n, arr.size))
    draws = np.sort(arr[idx].mean(axis=1))
    return {"mean": float(arr.mean()), "lo": float(draws[int(.025 * n)]), "hi": float(draws[int(.975 * n)]),
            "n": int(arr.size), "stat": stat}
