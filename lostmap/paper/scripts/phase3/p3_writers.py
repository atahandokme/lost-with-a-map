#!/usr/bin/env python
"""Phase-III baseline writers B0 to B3, as fixed by PREREG_PHASE3_DEV section 3.

Designed after the Stage-0 audit on corrected labels, which
established four things that shape every writer here:

  1. gold CLEAR is exactly 0, so the transition algebra is KEEP or SET/OVERWRITE. CLEAR stays in the output
     vocabulary so a writer CAN emit one and false_clear remains measurable, but nothing is built around it.
  2. 39.8% of mutating turns change two or more slots, so writers emit a SET of operations, not one.
  3. C_variant = 0.954, so (M_{t-1}, u_t) is very nearly sufficient. No writer is given dialogue history
     beyond the previous state and the current turn; that input signature is the thing under test.
  4. the residual difficulty is narrow: hotel.parking and hotel.internet carry almost all non-exact cases,
     both boolean slots. B2 and B3 enumerate legal values for every slot whose database value space has at
     most ENUM_MAX entries, which covers exactly those two plus area, pricerange, stars and type.

The previous state is rendered with the frozen Phase-I `store_block` template, byte for byte, so Phase-III
writers see state in the same format the Phase-I writer saw.

Each writer exposes: build(prev, user, dom, t, users) -> prompt, parse(txt, prev, dom, users, t) -> (ops, log),
`budget`, and spec(). Ops are dicts with op / slot / value / verdict / reason, and for B3 evidence_turn and
evidence_span. Only verdict == "accepted" ops mutate the state, in p3_score.apply_ops.
"""
import sys, re, hashlib, inspect, collections
from pathlib import Path
import importlib.util as iu

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]


def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m


SI = _L("storeI", R / "scripts" / "v2_store_e2e.py")          # frozen Phase-I module, imported read-only
S0 = _L("stage0", R / "scripts" / "phase3" / "stage0_audit.py")
E7, NT, CN, PP = SI.E7, SI.NT, SI.CN, SI.PP

PRE = SI.PRE
NEW_TURN = SI.NEW_TURN
ENUM_MAX = 12
_SPACE = S0.db_value_space()


def legal_values(dom, slot):
    """The database value space for a slot, when it is small enough to enumerate in a prompt."""
    v = _SPACE.get((dom, slot), set())
    return sorted(v) if 0 < len(v) <= ENUM_MAX else None


def schema_block(dom):
    lines = []
    for slot in PP.CONSTRAIN[dom]:
        lv = legal_values(dom, slot)
        lines.append(f"  {slot}: {', '.join(lv)}" if lv else f"  {slot}: <any value the user states>")
    return "\n".join(lines)


def _canon_pairs(remainder):
    """Slot/value extraction through the frozen canon-v2 parser, as the Phase-I op parser does."""
    _, pc = CN.parse_query_v2(remainder)
    return pc or {}


def _slot_of(text):
    return CN.SLOTKEYS.get(text.strip().lower().strip(" -*.\t:"))


class Writer:
    name = "base"
    budget = 64

    def build(self, prev, user, dom, t, users):
        raise NotImplementedError

    def parse(self, txt, prev, dom, users, t):
        raise NotImplementedError

    def spec(self):
        src = inspect.getsource(type(self))
        return {"writer": self.name, "budget": self.budget, "enum_max": ENUM_MAX,
                "class_sha256": hashlib.sha256(src.encode()).hexdigest(),
                "prompt_template_sha256": hashlib.sha256(self.TEMPLATE.encode()).hexdigest(),
                "prompt_template": self.TEMPLATE}


class B0Regenerate(Writer):
    """Regenerate the full current state each turn. Baseline only."""
    name = "B0"
    budget = 96
    TEMPLATE = ("\n\n[STATE]\nWrite the complete current search constraints after this turn, one per line as "
                "\"slot: value\". Use only these slot names: {slots}. Include every constraint that still "
                "applies, not only the new ones. If there are none, write \"none\".\n")

    def build(self, prev, user, dom, t, users):
        return (PRE + SI.store_block(prev) + NEW_TURN + user
                + self.TEMPLATE.format(slots=", ".join(PP.CONSTRAIN[dom])))

    def parse(self, txt, prev, dom, users, t):
        """The regenerated state is read as a whole, then expressed as the ops that produce it from prev."""
        state, log = {}, collections.Counter()
        for line in txt.split("\n"):
            line = line.strip()
            if not line or line.lower() == "none":
                log["blank_or_none"] += 1
                continue
            if ":" not in line and "=" not in line:
                log["unparsable_line"] += 1
                continue
            pc = _canon_pairs(line)
            if not pc:
                log["unparsable_line"] += 1
                continue
            for s, v in pc.items():
                state[s] = v
                log["pairs"] += 1
        ops = []
        for s, v in sorted(state.items()):
            if prev.get(s) != v:
                ops.append({"op": "SET", "slot": s, "value": v, "verdict": "accepted", "reason": None})
        for s in sorted(prev):
            if s not in state:
                # regeneration dropped a slot it previously held: an implied removal, recorded as such
                ops.append({"op": "CLEAR", "slot": s, "value": None, "verdict": "accepted",
                            "reason": "implied_by_regeneration"})
        return ops, dict(log)


class B1FreeDelta(Writer):
    """SET / CLEAR / KEEP with minimal constraints: the operation grammar only, no schema, no provenance."""
    name = "B1"
    budget = 96
    TEMPLATE = ("\n\n[STATE UPDATE]\nUpdate the search constraints using only the new user turn. Write one "
                "operation per line:\n  SET slot=value   to record or replace a value the user stated\n"
                "  CLEAR slot       to remove a constraint the user no longer wants\n"
                "  KEEP slot        to leave a constraint unchanged\n"
                "Write as many operations as the turn requires. If nothing changes, write NONE.\n")

    def build(self, prev, user, dom, t, users):
        return PRE + SI.store_block(prev) + NEW_TURN + user + self.TEMPLATE

    def parse(self, txt, prev, dom, users, t):
        ops, log = [], collections.Counter()
        for line in txt.split("\n"):
            m = re.match(r"^\s*SET\s+(.+)$", line)
            if m:
                log["set_lines"] += 1
                pc = _canon_pairs(m.group(1))
                if not pc:
                    ops.append({"op": "SET", "slot": None, "value": None, "verdict": "rejected",
                                "reason": "unparsable_op"})
                    continue
                for s, v in pc.items():
                    ops.append({"op": "SET", "slot": s, "value": v, "verdict": "accepted", "reason": None})
                continue
            m = re.match(r"^\s*CLEAR\s+(.+)$", line)
            if m:
                log["clear_lines"] += 1
                s = _slot_of(m.group(1))
                ops.append({"op": "CLEAR", "slot": s, "value": None,
                            "verdict": "accepted" if s else "rejected",
                            "reason": None if s else "unknown_slot"})
                continue
            m = re.match(r"^\s*KEEP\s+(.+)$", line)
            if m:
                log["keep_lines"] += 1
                s = _slot_of(m.group(1))
                ops.append({"op": "KEEP", "slot": s, "value": prev.get(s) if s else None,
                            "verdict": "accepted" if s else "rejected",
                            "reason": None if s else "unknown_slot"})
                continue
            if line.strip().upper() == "NONE":
                log["none_lines"] += 1
            elif line.strip():
                log["other_lines"] += 1
        return ops, dict(log)


class B2SchemaDelta(B1FreeDelta):
    """Same transition task, but the domain schema and the enumerable value space are shown and enforced."""
    name = "B2"
    budget = 96
    TEMPLATE = ("\n\n[SCHEMA]\nThe only valid slots for this request, and their valid values:\n{schema}\n"
                "\n[STATE UPDATE]\nUpdate the search constraints using only the new user turn. Write one "
                "operation per line:\n  SET slot=value   to record or replace a value the user stated\n"
                "  CLEAR slot       to remove a constraint the user no longer wants\n"
                "  KEEP slot        to leave a constraint unchanged\n"
                "Use only the slot names and values listed above, exactly as written there. Write as many "
                "operations as the turn requires. If nothing changes, write NONE.\n")

    def build(self, prev, user, dom, t, users):
        return PRE + SI.store_block(prev) + NEW_TURN + user + self.TEMPLATE.format(schema=schema_block(dom))

    def validate(self, op, dom, users, t):
        """Schema enforcement: legal slot, and legal value where the value space is enumerable."""
        if op["slot"] is None:
            return op
        if op["slot"] not in PP.CONSTRAIN.get(dom, ()):
            op["verdict"], op["reason"] = "rejected", "slot_not_in_domain_schema"
            return op
        if op["op"] == "SET":
            lv = legal_values(dom, op["slot"])
            if lv is not None and op["value"] not in lv:
                op["verdict"], op["reason"] = "rejected", "value_not_in_schema"
        return op

    def parse(self, txt, prev, dom, users, t):
        ops, log = super().parse(txt, prev, dom, users, t)
        return [self.validate(o, dom, users, t) for o in ops], log


class B3SchemaProvenance(B2SchemaDelta):
    """B2 plus binding-level provenance: every mutating operation carries evidence, and it is verified."""
    name = "B3"
    budget = 160
    TEMPLATE = ("\n\n[SCHEMA]\nThe only valid slots for this request, and their valid values:\n{schema}\n"
                "\n[STATE UPDATE]\nUpdate the search constraints using only the new user turn. Write one "
                "operation per line, in exactly this form:\n"
                "  SET slot=value | evidence=\"the exact words from the user turn that establish it\"\n"
                "  CLEAR slot | evidence=\"the exact words from the user turn that cancel it\"\n"
                "  KEEP slot\n"
                "Use only the slot names and values listed above, exactly as written there. The evidence must "
                "be copied word for word from the new user turn and must show that the user wants that slot "
                "to have that value now. Write as many operations as the turn requires. If nothing changes, "
                "write NONE.\n")

    EV = re.compile(r"evidence\s*=\s*\"([^\"]*)\"|evidence\s*=\s*'([^']*)'", re.I)

    def parse(self, txt, prev, dom, users, t):
        ops, log = [], collections.Counter()
        for line in txt.split("\n"):
            ev = None
            m = self.EV.search(line)
            if m:
                ev = m.group(1) if m.group(1) is not None else m.group(2)
                line = line[:m.start()].rstrip().rstrip("|").rstrip()
            sub, slog = B1FreeDelta.parse(self, line, prev, dom, users, t)
            for o in sub:
                o["evidence_turn"] = t
                o["evidence_span"] = ev
                ops.append(o)
            log.update(slog)
        out = []
        for o in ops:
            o = self.validate(o, dom, users, t)
            if o["verdict"] == "accepted" and o["op"] in ("SET", "CLEAR"):
                o = self.verify_evidence(o, users, t)
            out.append(o)
        return out, dict(log)

    def verify_evidence(self, op, users, t):
        """The evidence must be a real span of the cited turn, and must support the BINDING, not just contain
        the value token. This is the gate PREREG_PHASE3_DEV calls out as missing from Phase I."""
        span, et = op.get("evidence_span"), op.get("evidence_turn")
        if not span:
            op["verdict"], op["reason"] = "rejected", "no_evidence"
            return op
        src = users[et] if isinstance(et, int) and 0 <= et < len(users) else ""
        if span.lower().strip() not in src.lower():
            op["verdict"], op["reason"] = "rejected", "evidence_not_a_span_of_cited_turn"
            return op
        if op["op"] == "SET":
            from importlib import import_module  # p3_score imports this module's siblings, not this module
            if not _binding_supported(span, op["slot"], op["value"]):
                op["verdict"], op["reason"] = "rejected", "evidence_does_not_support_binding"
        return op


def _binding_supported(span, slot, value):
    """Does the span support slot = value as a current binding?

    Two ways: the span expresses the value AND names the slot by one of the frozen slot synonyms, or the
    value belongs to exactly one slot in the schema and so identifies its slot without naming it.
    """
    if not NT.says(span, value):
        return False
    low = span.lower()
    if any(n in low for n in [k for k, v in CN.SLOTKEYS.items() if v == slot]):
        return True
    owners = collections.defaultdict(set)
    for (d, s), vals in _SPACE.items():
        for v in vals:
            owners[v].add(s)
    return owners.get(NT.canon(value), set()) == {slot}


class C1SchemaNoClear(B2SchemaDelta):
    """B2 with CLEAR removed from the operation vocabulary.

    Stage-1 intervention 1. Gold CLEAR is 0, and the baselines emit 133 to 241 false CLEARs each, many on
    farewell turns ("Thank you very much, goodbye" producing CLEAR type / CLEAR stars / CLEAR parking). false
    CLEAR is the largest single error term for every delta writer. The operation is removed from the prompt,
    and any CLEAR the model emits anyway is rejected rather than applied, so the rejection count measures how
    strongly the model still wants it.
    """
    name = "C1"
    budget = 96
    TEMPLATE = ("\n\n[SCHEMA]\nThe only valid slots for this request, and their valid values:\n{schema}\n"
                "\n[STATE UPDATE]\nUpdate the search constraints using only the new user turn. Write one "
                "operation per line:\n  SET slot=value   to record or replace a value the user stated\n"
                "  KEEP slot        to leave a constraint unchanged\n"
                "Never remove a constraint. A constraint the user does not mention again still applies. "
                "Use only the slot names and values listed above, exactly as written there. Write as many "
                "operations as the turn requires. If nothing changes, write NONE.\n")

    def validate(self, op, dom, users, t):
        if op["op"] == "CLEAR":
            op["verdict"], op["reason"] = "rejected", "clear_disabled"
            return op
        return super().validate(op, dom, users, t)


class C2ProvenanceNoClear(B3SchemaProvenance):
    """B3 with CLEAR removed. The second cell of the CLEAR x evidence 2x2."""
    name = "C2"
    budget = 160
    TEMPLATE = ("\n\n[SCHEMA]\nThe only valid slots for this request, and their valid values:\n{schema}\n"
                "\n[STATE UPDATE]\nUpdate the search constraints using only the new user turn. Write one "
                "operation per line, in exactly this form:\n"
                "  SET slot=value | evidence=\"the exact words from the user turn that establish it\"\n"
                "  KEEP slot\n"
                "Never remove a constraint. A constraint the user does not mention again still applies. "
                "Use only the slot names and values listed above, exactly as written there. The evidence must "
                "be copied word for word from the new user turn and must show that the user wants that slot "
                "to have that value now. Write as many operations as the turn requires. If nothing changes, "
                "write NONE.\n")

    def validate(self, op, dom, users, t):
        if op["op"] == "CLEAR":
            op["verdict"], op["reason"] = "rejected", "clear_disabled"
            return op
        return super().validate(op, dom, users, t)


class P1FrozenPhaseI(Writer):
    """The frozen Phase-I writer, as the PM comparator on the development pool.

    This is not a reimplementation. The prompt is `SI.UPDATE_STEP`, the rendering is `SI.store_block` and the
    parser is `SI.apply_update`, all imported from the frozen module, so PM-on-DEV is produced by the same
    code that produced PM on the frozen pool. Running it through this harness makes P3-M and PM comparable on
    DEV: identical goals, identical loop, identical corrected-gold scoring, only the writer differs.

    Its provenance gate is the frozen one, `any(NT.says(u, v) for u in user_turns)` over EVERY user turn so
    far. Stage 1 identified that scope, rather than the value-versus-binding distinction, as the actual
    weakness, so this arm is also the measurement of what that scope costs.
    """
    name = "P1"
    budget = SI.UPDATE_TOKENS
    TEMPLATE = SI.UPDATE_STEP

    def build(self, prev, user, dom, t, users):
        return PRE + SI.store_block(prev) + SI.NEW_TURN + user + SI.UPDATE_STEP

    def parse(self, txt, prev, dom, users, t):
        _new, ops, counts = SI.apply_update(txt, prev, users, t)
        return ops, counts

    def spec(self):
        s = super().spec()
        s.update({"source": "frozen scripts/v2_store_e2e.py, imported not copied",
                  "frozen_hashes": SI.frozen_hashes(),
                  "provenance_gate": "SI.apply_update: NT.says(u, v) over EVERY user turn so far"})
        return s


WRITERS = {"B0": B0Regenerate, "B1": B1FreeDelta, "B2": B2SchemaDelta, "B3": B3SchemaProvenance,
           "C1": C1SchemaNoClear, "C2": C2ProvenanceNoClear, "P1": P1FrozenPhaseI}


def get(name):
    if name not in WRITERS:
        raise SystemExit(f"unknown writer {name}; have {sorted(WRITERS)}")
    return WRITERS[name]()
