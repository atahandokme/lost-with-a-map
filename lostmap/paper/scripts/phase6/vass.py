#!/usr/bin/env python
"""VASS: Validity-Aware Source Suppression.

A PERSISTENT controller, not a one-shot intervention. It maintains, per slot, a list of SOURCE POINTERS
into the dialogue text, each marked ACTIVE or SUPERSEDED, and at every state-dependent generation it
blinds attention to every currently SUPERSEDED span while leaving every ACTIVE span and the rest of the
history untouched.

    at every user turn        (previous maintained state, current user turn) -> SET / KEEP / CLEAR
                              -> ACTIVE / SUPERSEDED pointer update
    at every state-dependent  suppress every currently SUPERSEDED source span
    generation                preserve every ACTIVE source and the remainder of the history

Repeated rebinding updates validity again, so validity is a function of the whole transition sequence:

    T2  cheap      -> cheap@T2 ACTIVE
    T6  expensive  -> cheap@T2 SUPERSEDED, expensive@T6 ACTIVE
    T14 cheap      -> expensive@T6 SUPERSEDED, cheap@T14 ACTIVE, cheap@T2 stays SUPERSEDED

Two variants share ONE controller and ONE masking path; only the op source differs.

    ORACLE_VASS  ops from the gold dialogue-state transition (which slot/value changed)
    AUTO_VASS    ops from the same frozen evaluated LM, given ONLY the previous maintained state and the
                 current user turn, in the frozen Phase-III B3 grammar (SET|evidence, CLEAR|evidence,
                 KEEP, NONE), parsed and gated by the frozen Phase-III parser.

Nothing here edits p4_mask.py, p5_discover.py, p5_replay.py, p5e2e_run.py or p3_writers.py; all four are
imported read-only and their sha256 is recorded by the callers.
"""
import collections, hashlib, inspect, re, sys
from pathlib import Path
import importlib.util as iu

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]


def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m
    s.loader.exec_module(m); return m


SI = _L("storeI", R / "scripts" / "v2_store_e2e.py")
PW = _L("p3writers", R / "scripts" / "phase3" / "p3_writers.py")
SC = _L("p3score", R / "scripts" / "phase3" / "p3_score.py")
S0 = _L("stage0", R / "scripts" / "phase3" / "stage0_audit.py")
E7, NT, PP, CN = SI.E7, SI.NT, SI.PP, SI.CN
PRE = SI.PRE

ACTIVE, SUPERSEDED = "ACTIVE", "SUPERSEDED"

# ---- 2A: the updater runs in its OWN chat context.  Nothing from the closed loop leaks in: not the
# dialogue-assistant system prompt, not E7.FORMAT / E7.ANSWER, not [SEARCH], not the response step.
UPDATER_SYS = ("You maintain a structured belief state for a task-oriented dialogue. You are given the "
               "previous belief state and one new user turn. You reply with state-update operations only, "
               "in the exact format requested, and with nothing else.")

_WORD = re.compile(r"[a-z0-9]+")


def _wtok(s):
    return [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(s.lower())]


def norm_span_in(text, quote):
    """Rendering-normalized span match: is `quote` a word subsequence of `text`?

    Returns the span in the ORIGINAL, UNNORMALIZED coordinates of `text`, or None. Normalization is
    whitespace and punctuation only, so TemplateNLG's "I ' d like a cheap priced one" and the model's
    "I'd like a cheap priced one" are the same evidence. Nothing about semantic support, turn scope,
    slot/value validity or provenance is relaxed, and because the returned span is in the original
    coordinates every downstream localization and mask column is computed on the real text."""
    L, E = _wtok(text), _wtok(quote)
    if not E or len(E) > len(L):
        return None
    lw = [t[0] for t in L]; ew = [t[0] for t in E]
    for i in range(len(lw) - len(ew) + 1):
        if lw[i:i + len(ew)] == ew:
            return (L[i][1], L[i + len(ew) - 1][2])
    return None
# masked steps: the query decision and the response decision are both state-dependent generations
MASK_STEPS = ("query", "response")


# ----------------------------------------------------------------------------------------------------
# source localization
# ----------------------------------------------------------------------------------------------------
def find_mention(line, value):
    """Last word-bounded occurrence of any FROZEN NT.VALMATCH surface variant of `value` in `line`.

    Byte-identical to p5_discover.find_mention, so a VASS pointer on a Stage-5A stale value resolves to
    exactly the span Stage-5B's STALE_MASK blinds."""
    low = line.lower()
    best = None
    for w in NT.VALMATCH.get(str(value).lower(), (str(value).lower(),)):
        for m in re.finditer(r"\b" + re.escape(w) + r"\b", low):
            if best is None or m.start() > best[0]:
                best = (m.start(), m.end(), w)
    return best


def locate_source(line, value, evidence=None):
    """Char span of `value`'s mention inside the dialogue LINE ("User: ..."), in line coordinates.

    When the updater supplied an evidence span, the value mention is sought inside that window first, so
    the pointer is the binding the updater actually cited. Falls back to a scan of the whole line, which
    is what the oracle variant always uses. Returns (start, end, surface, how) or None."""
    if evidence:
        w = norm_span_in(line, str(evidence))
        if w:
            m = find_mention(line[w[0]:w[1]], value)      # search the ORIGINAL substring, not a normal form
            if m:
                return (w[0] + m[0], w[0] + m[1], m[2], "evidence_window")
    m = find_mention(line, value)
    if m:
        return (m[0], m[1], m[2], "line_scan")
    return None


# ----------------------------------------------------------------------------------------------------
# the controller
# ----------------------------------------------------------------------------------------------------
class VassController:
    """Maintained state + source-validity pointers. Identical for ORACLE_VASS and AUTO_VASS."""

    def __init__(self, dom):
        self.dom = dom
        self.state = {}
        self.pointers = []
        self.events = []
        self.n_localize_fail = 0

    def _active(self, slot):
        return [p for p in self.pointers if p["slot"] == slot and p["status"] == ACTIVE]

    def step(self, t, line, ops):
        """Apply one turn's accepted ops. `line` is the dialogue line "User: ..." for turn t."""
        out = []
        for o in ops:
            if o.get("verdict") != "accepted" or o.get("slot") is None:
                continue
            slot = o["slot"]
            if o["op"] == "SET":
                v = NT.canon(str(o["value"]))
                cur = self.state.get(slot)
                rebind = cur is not None and NT.canon(str(cur)) != v
                if rebind:
                    for p in self._active(slot):
                        p["status"] = SUPERSEDED; p["superseded_at"] = t
                        out.append({"t": t, "kind": "supersede_by_set", "slot": slot,
                                    "value": p["value"], "src_turn": p["turn"]})
                loc = locate_source(line, v, o.get("evidence_span"))
                if loc:
                    self._add(slot, v, t, loc, "op")
                else:
                    self.n_localize_fail += 1
                    out.append({"t": t, "kind": "localize_fail", "slot": slot, "value": v})
                self.state[slot] = v
            elif o["op"] == "CLEAR":
                for p in self._active(slot):
                    p["status"] = SUPERSEDED; p["superseded_at"] = t
                    out.append({"t": t, "kind": "supersede_by_clear", "slot": slot,
                                "value": p["value"], "src_turn": p["turn"]})
                self.state.pop(slot, None)
            # KEEP and NONE are no-ops by construction
        out += self.register_mentions(t, line)
        self.events += out
        return out

    def _add(self, slot, value, t, loc, origin):
        """Append an ACTIVE pointer, deduplicated on (slot, turn, span)."""
        span = [loc[0], loc[1]]
        for p in self.pointers:
            if p["slot"] == slot and p["turn"] == t and p["span"] == span:
                return False
        self.pointers.append({"slot": slot, "value": value, "turn": t, "span": span,
                              "surface": loc[2], "how": loc[3], "status": ACTIVE,
                              "set_at": t, "origin": origin})
        return True

    def register_mentions(self, t, line):
        """Every literal mention of a currently-held value is a live source for that binding.

        Without this the controller would only ever point at the turn that CHANGED a slot, and a user who
        restates a value ("cheap" at T1, "cheap again" at T2) would leave the T2 source unregistered and
        therefore unsuppressable when the slot is later rebound at T3. Stage 5A localizes the superseded
        value at max(turns mentioning it), so that second mention is exactly the span STALE_MASK blinds.
        Registration is deterministic, uses the same frozen find_mention, and is identical for both
        variants, so it does not make ORACLE and AUTO differ in anything but their ops."""
        out = []
        for slot, v in sorted(self.state.items()):
            m = find_mention(line, v)
            if not m:
                continue
            if self._add(slot, v, t, (m[0], m[1], m[2], "mention_scan"), "mention"):
                out.append({"t": t, "kind": "register_mention", "slot": slot, "value": v})
        return out

    def superseded(self):
        return [p for p in self.pointers if p["status"] == SUPERSEDED]

    def active(self):
        return [p for p in self.pointers if p["status"] == ACTIVE]

    def snapshot(self):
        return {"state": dict(self.state), "n_active": len(self.active()),
                "n_superseded": len(self.superseded()),
                "pointers": [dict(p) for p in self.pointers]}


# ----------------------------------------------------------------------------------------------------
# mask columns
# ----------------------------------------------------------------------------------------------------
def line_starts(ctx, win_start, n_lines):
    """Char offset of each visible dialogue line inside the joined window, as p5_discover computes it."""
    ls, ch = {}, 0
    for wi in range(n_lines):
        ls[win_start + wi] = ch
        ch += len(ctx[win_start + wi]) + 1
    return ls


def _cols_for(ptrs, ls, MK, off, c_off, H, pre_len):
    out = []
    for p in ptrs:
        li = 2 * p["turn"]
        if li not in ls:
            continue                                   # the source has scrolled out of the window
        s = pre_len + ls[li] + p["span"][0]
        e = pre_len + ls[li] + p["span"][1]
        out += [c for c in MK.span_of(off, c_off, (s, e)) if c < H]
    return set(out)


def mask_columns(ctrl, ctx, win_start, n_lines, MK, off, c_off, H, pre_len=len(PRE)):
    """Token columns to blind: every SUPERSEDED span still visible, minus anything an ACTIVE span covers.

    The subtraction is the safety property. If a rebinding reuses a token that also carries a live
    binding, suppressing it would destroy current information, so the column is kept. Stage-5A applied
    the same disjointness rule at eligibility time; here it is enforced at mask-construction time because
    the pointer set is open-ended."""
    ls = line_starts(ctx, win_start, n_lines)
    sup = _cols_for(ctrl.superseded(), ls, MK, off, c_off, H, pre_len)
    act = _cols_for(ctrl.active(), ls, MK, off, c_off, H, pre_len)
    keep = sup & act
    return sorted(sup - act), {"n_superseded_cols": len(sup), "n_active_cols": len(act),
                               "n_withheld_overlap": len(keep),
                               "n_superseded_ptr": len(ctrl.superseded()),
                               "n_visible_ptr": sum(1 for p in ctrl.superseded() if 2 * p["turn"] in ls)}


# ----------------------------------------------------------------------------------------------------
# updaters
# ----------------------------------------------------------------------------------------------------
class B3Normalized(PW.B3SchemaProvenance):
    """Frozen Phase-III B3, with ONE change: the evidence span is matched under whitespace/punctuation
    normalization instead of byte-literally. Semantic support (_binding_supported), turn scope (the cited
    turn only), schema slot validation, enumerated value validation and provenance are inherited
    unchanged. The accepted span is recorded in the original coordinates of the cited turn."""
    name = "B3N"
    budget = 160
    TEMPLATE = PW.B3SchemaProvenance.TEMPLATE

    def build(self, prev, user, dom, t, users):
        """Isolated updater body: NO [DIALOGUE] header, no closed-loop suffixes."""
        return (SI.store_block(prev).lstrip("\n") + SI.NEW_TURN + user
                + self.TEMPLATE.format(schema=PW.schema_block(dom)))

    def verify_evidence(self, op, users, t):
        span, et = op.get("evidence_span"), op.get("evidence_turn")
        if not span:
            op["verdict"], op["reason"] = "rejected", "no_evidence"
            return op
        src = users[et] if isinstance(et, int) and 0 <= et < len(users) else ""
        w = norm_span_in(src, span)
        if w is None:
            op["verdict"], op["reason"] = "rejected", "evidence_not_a_span_of_cited_turn"
            return op
        op["evidence_char_span"] = list(w)
        op["evidence_literal"] = src[w[0]:w[1]]
        if op["op"] == "SET" and not PW._binding_supported(span, op["slot"], op["value"]):
            op["verdict"], op["reason"] = "rejected", "evidence_does_not_support_binding"
        return op


def selective_trigger(qraw, ctrl):
    """SELECTIVE VASS trigger, shared verbatim by the oracle and automatic variants.

    Fires only when the generated query carries, for a TRACKED slot, a value that is NOT the maintained
    active value and that DOES correspond to a source currently marked SUPERSEDED. Returns the offending
    pointers; an empty list means the query is returned unchanged and no second generation happens."""
    hits, why = [], []
    for s, v in qraw.items():
        if s not in ctrl.state:
            continue                                            # slot is not tracked
        if NT.canon(str(v)) == NT.canon(str(ctrl.state[s])):
            continue                                            # already the active value
        for p in ctrl.superseded():
            if p["slot"] == s and (NT.canon(str(p["value"])) == NT.canon(str(v))
                                   or NT.says(str(v), p["value"])):
                hits.append(p)
                why.append({"slot": s, "query_value": v, "active_value": ctrl.state[s],
                            "superseded_value": p["value"], "src_turn": p["turn"]})
    return hits, why


class OracleUpdater:
    """Ops from the gold dialogue-state transition. No model call."""
    name = "ORACLE"

    def ops(self, t, prev_gold, cur_gold, **kw):
        out = []
        for slot in sorted(set(prev_gold) | set(cur_gold)):
            if slot in cur_gold and prev_gold.get(slot) != cur_gold[slot]:
                out.append({"op": "SET", "slot": slot, "value": cur_gold[slot], "verdict": "accepted",
                            "reason": None, "evidence_turn": t, "evidence_span": None})
            elif slot in prev_gold and slot not in cur_gold:
                out.append({"op": "CLEAR", "slot": slot, "value": None, "verdict": "accepted",
                            "reason": None, "evidence_turn": t, "evidence_span": None})
            else:
                out.append({"op": "KEEP", "slot": slot, "value": cur_gold.get(slot),
                            "verdict": "accepted", "reason": None})
        return out, "", {}


class AutoUpdater:
    """Ops from the frozen evaluated LM under the Phase-III B3 grammar, read-only.

    Input is ONLY (previous maintained state, current user turn), rendered with the frozen Phase-I
    store_block template. Output vocabulary is exactly
        SET slot=value | evidence="<literal span of the current user turn>"
        CLEAR slot | evidence="<literal span of the current user turn>"
        KEEP slot
        NONE
    Parsing, schema validation, value-space enforcement and evidence verification are the frozen
    Phase-III parser, unmodified. Deterministic ontology normalization (CN.SLOTKEYS for slots, the
    canon-v2 parser plus NT.canon for values) happens after prediction, inside that parser and again in
    VassController.step."""
    name = "AUTO"

    def __init__(self, writer="B3N"):
        self.W = B3Normalized() if writer == "B3N" else PW.get(writer)
        self.writer = writer

    def prompt(self, prev_state, user, dom, t, users):
        head = SI.store_block(prev_state).lstrip("\n") + SI.NEW_TURN + user
        full = self.W.build(prev_state, user, dom, t, users)
        assert full.startswith(head), "updater prompt head drifted"
        return full, len(head)

    def ops(self, t, prev_state=None, user=None, dom=None, users=None, MK=None, **kw):
        """Generated in an ISOLATED chat context: the backend's system prompt is swapped to UPDATER_SYS
        for the duration of this call, so no closed-loop instruction is visible to the updater."""
        full, boundary = self.prompt(prev_state, user, dom, t, users)
        saved = MK.B.sys_prompt
        try:
            MK.B.sys_prompt = UPDATER_SYS
            ids, off, c_off, H = MK.prepare(full, boundary)
            txt, cap, _lg, _l = MK.generate(ids, H, [], max_new=self.W.budget)
        finally:
            MK.B.sys_prompt = saved
        ops, log = self.W.parse(txt, prev_state, dom, users, t)
        log = dict(log); log["trunc"] = int(cap)
        return ops, txt, log


def get_updater(kind, writer="B3N"):
    if kind == "ORACLE":
        return OracleUpdater()
    if kind == "AUTO":
        return AutoUpdater(writer)
    raise SystemExit(f"unknown updater {kind}")


def spec(writer="B3N"):
    W = B3Normalized() if writer == "B3N" else PW.get(writer)
    return {"controller": "VASS", "mask_steps": ["query"],
            "updater_sys_sha256": hashlib.sha256(UPDATER_SYS.encode()).hexdigest(),
            "updater_build_sha256": hashlib.sha256(inspect.getsource(B3Normalized).encode()).hexdigest(),
            "norm_span_sha256": hashlib.sha256(inspect.getsource(norm_span_in).encode()).hexdigest(),
            "selective_trigger_sha256": hashlib.sha256(inspect.getsource(selective_trigger).encode()).hexdigest(),
            "updater_writer": writer, "updater_spec": W.spec(),
            "controller_sha256": hashlib.sha256(inspect.getsource(VassController).encode()).hexdigest(),
            "mask_columns_sha256": hashlib.sha256(inspect.getsource(mask_columns).encode()).hexdigest(),
            "locate_source_sha256": hashlib.sha256(inspect.getsource(locate_source).encode()).hexdigest(),
            "vass_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "p4_mask_sha256": hashlib.sha256((R / "scripts/phase4/p4_mask.py").read_bytes()).hexdigest(),
            "p3_writers_sha256": hashlib.sha256((R / "scripts/phase3/p3_writers.py").read_bytes()).hexdigest()}


# ----------------------------------------------------------------------------------------------------
def _selfcheck():
    """The worked example from the spec, driven through the real controller."""
    c = VassController("restaurant")
    lines = {2: "User: I want a cheap place .", 6: "User: Actually make it expensive .",
             14: "User: No , cheap again please ."}
    S = lambda v: [{"op": "SET", "slot": "pricerange", "value": v, "verdict": "accepted",
                    "reason": None, "evidence_turn": None, "evidence_span": None}]
    c.step(2, lines[2], S("cheap"))
    assert [(p["value"], p["status"]) for p in c.pointers] == [("cheap", ACTIVE)], c.pointers
    c.step(6, lines[6], S("expensive"))
    assert [(p["value"], p["status"]) for p in c.pointers] == [("cheap", SUPERSEDED), ("expensive", ACTIVE)]
    c.step(14, lines[14], S("cheap"))
    assert [(p["turn"], p["value"], p["status"]) for p in c.pointers] == [
        (2, "cheap", SUPERSEDED), (6, "expensive", SUPERSEDED), (14, "cheap", ACTIVE)], c.pointers
    assert c.state == {"pricerange": "cheap"}
    # re-assertion of the SAME value must not supersede the earlier live source
    d = VassController("restaurant")
    d.step(1, "User: somewhere in the north .", [{"op": "SET", "slot": "area", "value": "north",
                                                  "verdict": "accepted", "reason": None}])
    d.step(3, "User: yes , north .", [{"op": "SET", "slot": "area", "value": "north",
                                       "verdict": "accepted", "reason": None}])
    assert all(p["status"] == ACTIVE for p in d.pointers) and len(d.pointers) == 2, d.pointers
    # CLEAR retires the live source
    d.step(5, "User: any area is fine .", [{"op": "CLEAR", "slot": "area", "value": None,
                                            "verdict": "accepted", "reason": None}])
    assert all(p["status"] == SUPERSEDED for p in d.pointers) and d.state == {}
    # restatement then rebind: BOTH earlier sources must retire
    r = VassController("restaurant")
    r.step(1, "User: a cheap place please .", [{"op": "SET", "slot": "pricerange", "value": "cheap",
                                                "verdict": "accepted", "reason": None}])
    r.step(2, "User: yes cheap is right .", [{"op": "KEEP", "slot": "pricerange", "value": "cheap",
                                              "verdict": "accepted", "reason": None}])
    assert [(p["turn"], p["status"], p["origin"]) for p in r.pointers] == [
        (1, ACTIVE, "op"), (2, ACTIVE, "mention")], r.pointers
    r.step(3, "User: actually expensive .", [{"op": "SET", "slot": "pricerange", "value": "expensive",
                                              "verdict": "accepted", "reason": None}])
    assert [(p["turn"], p["value"], p["status"]) for p in r.pointers] == [
        (1, "cheap", SUPERSEDED), (2, "cheap", SUPERSEDED), (3, "expensive", ACTIVE)], r.pointers
    # localization: the span must be the value surface inside the line, line coordinates
    loc = locate_source("User: Actually make it expensive .", "expensive")
    assert loc and "User: Actually make it expensive .".__getitem__(slice(loc[0], loc[1])) == "expensive", loc
    # rendering normalization, and the returned span must be in ORIGINAL coordinates
    line = "User: I ' d like a cheap priced one ."
    w = norm_span_in(line, "I'd like a cheap priced one")
    assert w and line[w[0]:w[1]] == "I ' d like a cheap priced one", (w, line[w[0]:w[1]] if w else None)
    assert norm_span_in(line, "expensive") is None
    loc = locate_source(line, "cheap", "I'd like a cheap priced one")
    assert loc and line[loc[0]:loc[1]] == "cheap" and loc[3] == "evidence_window", loc
    # selective trigger fires only on a superseded value for a tracked slot
    c2 = VassController("restaurant")
    c2.step(0, "User: a cheap place .", [{"op": "SET", "slot": "pricerange", "value": "cheap",
                                          "verdict": "accepted", "reason": None}])
    c2.step(1, "User: make it expensive .", [{"op": "SET", "slot": "pricerange", "value": "expensive",
                                              "verdict": "accepted", "reason": None}])
    assert selective_trigger({"pricerange": "cheap"}, c2)[0], "must fire on the superseded value"
    assert not selective_trigger({"pricerange": "expensive"}, c2)[0], "must not fire on the active value"
    assert not selective_trigger({"area": "north"}, c2)[0], "must not fire on an untracked slot"
    assert not selective_trigger({"pricerange": "moderate"}, c2)[0], \
        "must not fire on a wrong value with no superseded source"
    print("VASS_SELFCHECK_OK")


if __name__ == "__main__":
    _selfcheck()
