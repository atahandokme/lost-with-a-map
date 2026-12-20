"""Offline demo: the hotel example of Figure 1 and one preference update.

No model is loaded. Model outputs come from the fixtures shipped with the package and are
labelled *recorded*; parsing, scoring, the profile rule and the controller run now, on CPU.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import binding, profiles
from .controller import Controller, says
from .query import Database, parse_query
from .scoring import omitted_slots, score_query

FIXTURES = Path(__file__).parent / "fixtures"


def hotel_example(fixture=None):
    """Score the recorded draft, the recorded slot-forcing output and a live SAC-P edit.

    ``fixture`` replaces the shipped example (used by the tests)."""
    fx = fixture or json.loads((FIXTURES / "hotel_example.json").read_text())
    rec, ref, domain = fx["recorded"], fx["reference"], fx["domain"]
    db = Database()
    draft = score_query(rec["draft_query"], domain, ref, db)
    missing = omitted_slots(draft["constraints"], ref)
    forced = score_query(rec["slot_forcing"]["query"], domain, ref, db)
    slot = rec["slot_forcing"]["slot"]
    forced_value = parse_query(rec["slot_forcing"]["query"])[1].get(slot)
    p = rec["slot_probabilities"]
    margin = rec["value_margin"]["margin"]
    edit = Controller.named("SAC-P", db=db).edit(rec["draft_query"], fx["dialogue"], p)
    executed = score_query(edit.executed, domain, ref, db)
    return {
        "fixture": fx,
        "draft": draft,
        "missing": missing,
        "profile": profiles.assign(p[slot], margin),
        "forcing": {"query": rec["slot_forcing"]["query"], "exact": forced["exact"],
                    "slot_repaired": forced_value is not None and (forced_value == ref[slot] or says(forced_value, ref[slot])),
                    "still_missing": omitted_slots(forced["constraints"], ref)},
        "sac": {"executed": edit.executed, "added": edit.added, "deleted": edit.deleted,
                "exact": executed["exact"], "db_equivalent": executed["db_equivalent"],
                "entities": len(executed["entities"])},
    }


PREDICTIONS = (("binding_predictions_qwen7b.jsonl", "[recorded] Qwen-7B-IT"),
               ("binding_predictions_example.jsonl", "[example]  written by hand"))


def preference_update():
    """Score the recorded Qwen-7B-IT queries and a hand-written example on the one-pair fixture."""
    items = binding.load_items(fixture=True)
    out = {"items": items, "models": {}}
    for filename, name in PREDICTIONS:
        predictions = binding.read_predictions(FIXTURES / filename)
        records, summary = binding.score(items, predictions)
        out["models"][name] = {"records": records, "summary": summary}
    return out


def main(offline=True):
    h = hotel_example()
    fx, rec = h["fixture"], h["fixture"]["recorded"]
    p = rec["slot_probabilities"]
    print("Lost with a Map: offline demo")
    print(f"Model outputs are recorded from {fx['model']}; scoring and the controller run now.\n")
    print("1. The hotel example (Figure 1, Appendix F.3)")
    for line in fx["dialogue"]:
        print("   " + (line if len(line) <= 120 else line[:117] + "..."))
    print("   reference constraints: " + ", ".join(f"{k}={v}" for k, v in fx["reference"].items()))
    print(f"\n   [recorded] draft query      {rec['draft_query']}")
    print(f"              exact {h['draft']['exact']}   missing: {', '.join(h['missing'])}")
    print("   [recorded] slot probabilities at the decision site: "
          + ", ".join(f"{s} {p[s]:.3f}" for s in h["missing"]))
    m = rec["value_margin"]
    print(f"   [recorded] value margin for {m['slot']} given its key: {m['margin']:+.2f}"
          f"   -> profile: {h['profile']}")
    f = h["forcing"]
    print(f"   [recorded] slot forcing     {rec['draft_query']}{rec['slot_forcing']['appended']}  ->  {f['query']}")
    print(f"              {rec['slot_forcing']['slot']} repaired: {'yes' if f['slot_repaired'] else 'no'}"
          f"   exact {f['exact']}   still missing: {', '.join(f['still_missing']) or 'nothing'}")
    s = h["sac"]
    print(f"   [computed]  SAC-P edit      adds {', '.join(s['added']) or 'nothing'}; deletes {', '.join(s['deleted']) or 'nothing'}")
    print(f"              executed        {s['executed']}")
    print(f"              exact {s['exact']}   database equivalent {s['db_equivalent']} ({s['entities']} hotels)\n")

    b = preference_update()
    a_item, b_item = b["items"]
    print("2. A preference update (one pair of the binding test, Section 3.3)")
    for line in a_item["history"].split("\n"):
        print("   " + line)
    print(f"   closing cue A: \"{a_item['closing_cue']}\"   expected {a_item['slot']}: {a_item['correct_value']}")
    print(f"   closing cue B: \"{b_item['closing_cue']}\"   expected {b_item['slot']}: {b_item['correct_value']}")
    for name, r in b["models"].items():
        print(f"   {name}")
        for rec_ in r["records"]:
            print(f"              {rec_['item_id'][-1].upper()}: {rec_['query']:<48} {'correct' if rec_['correct'] else 'wrong (' + rec_['outcome'].replace('_', ' ') + ')'}")
        sm = r["summary"]
        print(f"              items {sum(x['correct'] for x in r['records'])}/2   pair {int(sm['pair_accuracy'])}/1")
    print("   Fixture scoring: one pair, not the 480-pair test. A pair counts only if both dialogues")
    print("   are right, and a query that lists both candidates is wrong.")
    return 0
