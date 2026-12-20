#!/usr/bin/env python
"""Build deterministic train/validation JSONL for the SUPERVISED_DST_T5 baseline.

Source: local MultiWOZ 2.2 raw (Google format), FULL official splits, unfiltered.
  train      -> $LWAM_DATA/raw/multiwoz22/train
  validation -> .../dev

FROZEN SERIALIZATION
  INPUT   chronological history through the current user turn, one line per turn:
              user: <utt>\nsystem: <utt>\nuser: <utt>
          lowercase speaker labels, no task prefix, no special tokens.
  TARGET  the complete current executable state over our three domains, one
          segment per active domain joined by ' | ', each segment in EXACTLY the
          format our frozen query compiler parses:
              domain: hotel; area: north; pricerange: cheap
          Domains in fixed order (attraction, hotel, restaurant). Slots in the
          frozen canonical per-domain order. Empty state -> 'none'.
          dontcare is OMITTED, matching our executable-query semantics.

MW2.2 already uses 'pricerange'; the MW2.1 'price range' rename does NOT apply.
Multi-valued annotations take the FIRST variant, as ConvLab's own create_data.py does.

No evaluation trajectory, closed-loop outcome, or goal-signature filter is used.
"""
import json, glob, os, sys, hashlib, argparse

RAW = (__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data")) + "/raw/multiwoz22")
OUT = (__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data")) + "/t5dst_sft")
# frozen canonical slot order per domain == [s for s in PP.CONSTRAIN[d] if s in C.SLOTS]
CANON = {"restaurant": ["food", "pricerange", "area", "name"],
         "hotel": ["type", "pricerange", "area", "parking", "internet", "stars", "name"],
         "attraction": ["type", "area", "name"]}
DOMS = ["attraction", "hotel", "restaurant"]          # fixed target order
DC = {"dontcare", "do nt care", "don't care", "dont care", "any"}
EMPTY = "none"


def canon(v): return str(v).strip().lower()


_PARSE = None
def _parser():
    """the FROZEN query parser, so targets live in exactly the compiler's output space"""
    global _PARSE
    if _PARSE is None:
        import sys
        sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
        sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "breakpoint"))
        sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]
        import bp_common as C
        _PARSE = C.CN.parse_query_v2
    return _PARSE


def target_from_state(acc):
    """acc: {domain: {slot: value}} -> frozen target string.

    Each segment is emitted, reparsed with the frozen compiler, and re-emitted from the parse,
    so the target is a fixed point of the parser. Without this the parser's own normalisation
    (free -> yes, unknown -> dropped) left 5/56776 targets that would not round-trip."""
    P = _parser(); segs = []
    for d in DOMS:
        st = acc.get(d) or {}
        kv = [(s, st[s]) for s in CANON[d] if s in st]
        if not kv: continue
        raw = "domain: " + d + "".join(f"; {s}: {v}" for s, v in kv)
        pd, pkv = P(raw)
        if pd is None: continue
        seg = "domain: " + pd + "".join(f"; {s}: {pkv[s]}" for s in CANON[pd] if s in pkv)
        if seg != "domain: " + pd: segs.append(seg)
    return " | ".join(segs) if segs else EMPTY


def build(split_dir):
    rows = []
    n_dial = n_user = n_empty = n_dc = 0
    for f in sorted(glob.glob(os.path.join(RAW, split_dir, "dialogues_*.json"))):
        for dial in json.load(open(f)):
            n_dial += 1
            hist, acc = [], {}
            for t in dial["turns"]:
                spk = t.get("speaker")
                utt = t.get("utterance", "")
                if spk == "USER":
                    hist.append(f"user: {utt}")
                    # cumulative state for our domains, from this turn's frames
                    cur = {}
                    for fr in (t.get("frames") or []):
                        svc = fr.get("service")
                        if svc not in CANON: continue
                        sv = (fr.get("state") or {}).get("slot_values") or {}
                        dd = {}
                        for k, vals in sv.items():
                            dom, _, slot = k.partition("-")
                            if dom != svc or slot not in CANON[svc]: continue
                            v = canon(vals[0]) if vals else ""
                            if not v: continue
                            if v in DC: n_dc += 1; continue          # omit dontcare
                            dd[slot] = v
                        if dd: cur[svc] = dd
                    acc = cur                                         # MW2.2 state is cumulative
                    tgt = target_from_state(acc)
                    if tgt == EMPTY: n_empty += 1
                    rows.append({"input": "\n".join(hist), "target": tgt,
                                 "dialogue_id": dial["dialogue_id"], "turn_id": t["turn_id"]})
                    n_user += 1
                else:
                    hist.append(f"system: {utt}")
    return rows, dict(dialogues=n_dial, user_turns=n_user, empty_targets=n_empty, dontcare_omitted=n_dc)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    stats = {}
    for name, sub in [("train", "train"), ("validation", "dev")]:
        rows, st = build(sub)
        p = os.path.join(OUT, f"{name}.jsonl")
        with open(p, "w") as fh:
            for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        st["examples"] = len(rows); st["sha256"] = h; st["path"] = p
        stats[name] = st
        print(f"  {name:11s} dialogues={st['dialogues']:5d} examples={len(rows):6d} "
              f"empty_targets={st['empty_targets']:6d} dontcare_omitted={st['dontcare_omitted']:5d} sha={h[:12]}")
    json.dump({"source": RAW, "serialization": {"input": "user:/system: lowercase, chronological, no prefix",
               "target": "' | '-joined 'domain: D; slot: v' segments in frozen canonical order; 'none' if empty",
               "dontcare": "omitted", "multivalue": "first variant", "pricerange_rename": "not applicable (MW2.2)"},
               "splits": stats}, open(os.path.join(OUT, "DATA_MANIFEST.json"), "w"), indent=1)
    print("  wrote", os.path.join(OUT, "DATA_MANIFEST.json"))
