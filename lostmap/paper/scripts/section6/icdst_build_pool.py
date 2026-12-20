#!/usr/bin/env python
"""IC-DST baseline, step 1: build the exemplar selection pool from MultiWOZ TRAIN.

Shared by both the faithful IC-DST arm and the lighter few-shot Prompted DST arm, so this
step is branch-independent.

Each pool item carries what IC-DST's prompt builder needs (prompting.get_prompt):
    last_slot_values   the accumulated state BEFORE this turn
    sys_utt            the previous system utterance
    usr_utt            this turn's user utterance
    turn_slot_values   the state CHANGE at this turn   <- the prediction target

States are restricted to our executable interface (hotel/restaurant/attraction x the eight
constrainable slots), matching every other arm in the table. Booking, train and taxi slots are
dropped, which is favourable to the baseline: it is never asked to predict slots we discard.

CPU-only, touches no model.
"""
import json, os, sys, collections
from pathlib import Path

os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "scripts/section6")); sys.path.insert(0, str(R / "scripts/breakpoint"))
import bp_common as C
from realtext_build import gold_for, EXEC_DOMS, STEPS

PP, NT = C.PP, C.NT
OUT = R / "results/section6/icdst"


def user_utt(r):
    """The current user utterance: the last `User:` line of context_text.

    NOT r["user_turn"], which is an int turn index. The previous SYSTEM utterance is the
    previous step's system_text, since system_text is the reply TO that step's user turn.
    """
    lines = [l for l in r["context_text"].split("\n") if l.startswith("User: ")]
    return lines[-1][6:].strip() if lines else ""


def exec_state(sv):
    """Full executable state across all three domains, as domain-slot -> value."""
    out = {}
    for d in EXEC_DOMS:
        for s, v in gold_for(sv, d).items():
            out[f"{d}-{s}"] = v
    return out


def main(split="train"):
    OUT.mkdir(parents=True, exist_ok=True)
    by_dial = collections.defaultdict(list)
    stats = collections.Counter()
    for line in open(STEPS):
        r = json.loads(line)
        if r["split"] != split:
            continue
        by_dial[r["dialogue"]].append(r)
        stats["turns_scanned"] += 1

    items = []
    for dial, seq in by_dial.items():
        seq.sort(key=lambda x: x["k"])
        prev = {}
        prev_sys = ""
        for r in seq:
            cur = exec_state(r["slot_values"])
            change = {k: v for k, v in cur.items() if prev.get(k) != v}
            # a slot dropping out of the state is a deletion; IC-DST encodes that as dontcare
            for k in prev:
                if k not in cur:
                    change[k] = "dontcare"; stats["deletions"] += 1
            items.append({"ID": dial, "turn_id": r["k"], "step_id": r["step_id"],
                          "last_slot_values": prev, "turn_slot_values": change,
                          "sys_utt": prev_sys, "usr_utt": user_utt(r),
                          "slot_values": cur})
            stats["items"] += 1
            if not items[-1]["usr_utt"]: stats["empty_user_utt"] += 1
            if not r["context_text"].split("\n")[-1].startswith("User: "):
                stats["ctx_last_line_not_user"] += 1
            if change: stats["items_with_change"] += 1
            prev = cur
            prev_sys = r.get("system_text") or ""

    json.dump({"meta": {"split": split, "n_dialogues": len(by_dial), "n_items": len(items),
                        "stats": dict(stats),
                        "note": "executable interface only: hotel/restaurant/attraction x "
                                "area,pricerange,food,type,stars,parking,internet,name"},
               "items": items}, open(OUT / f"ICDST_POOL_{split}.json", "w"))

    print(f"  split {split}")
    print(f"    dialogues            {len(by_dial)}")
    print(f"    turns scanned        {stats['turns_scanned']}")
    print(f"    pool items           {stats['items']}")
    print(f"    items with a change  {stats['items_with_change']} "
          f"({stats['items_with_change']/max(1,stats['items']):.3f})")
    print(f"    deletion events      {stats['deletions']}")
    print(f"    empty user utterance {stats['empty_user_utt']}   (must be 0)")
    print(f"    ctx last line != User {stats['ctx_last_line_not_user']}   (must be 0)")
    n = collections.Counter(len(i["turn_slot_values"]) for i in items)
    print(f"    change size dist     {dict(sorted(n.items())[:6])}")
    ex = next(i for i in items if len(i["turn_slot_values"]) >= 2 and i["last_slot_values"])
    print(f"\n  example item:")
    for k in ("ID","turn_id","last_slot_values","sys_utt","usr_utt","turn_slot_values"):
        print(f"    {k:18s} {str(ex[k])[:95]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "train")
