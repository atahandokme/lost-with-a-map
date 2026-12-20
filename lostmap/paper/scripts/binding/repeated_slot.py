#!/usr/bin/env python
"""Pair accuracy under different rules for a repeated target slot (Appendix B.4, Table 15).

  repeated_slot.py --items results/binding/binding_items_test.jsonl --behavior binding/{name}/items_scored.jsonl --out FILE

--items     the 960 test items in pair order (A then B), as Section 3 places them from the dataset
--behavior  items_scored.jsonl of `python -m lostmap binding` on the same items (keys item_id, query, outcome)

A query may write the target slot more than once. The binding test reads every occurrence: an item is
correct only if the current value appears and the other candidate does not (lostmap.binding.classify).
Rows of Table 15:
  both listed   items whose query lists both candidates for the slot (outcome "both")
  reported      pair accuracy as reported (Table 14)
  removed       pair accuracy without the pairs in which either query lists both candidates (pairs kept)
  first, last   pair accuracy when only the first or only the last occurrence of the slot decides
No model call.
"""
import argparse, json
from pathlib import Path

from lostmap.binding import classify, slot_occurrences, value_in


def one_occurrence(value, current, other):
    return value_in(current, value) and not value_in(other, value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = [json.loads(line) for line in open(a.items) if line.strip()]
    if len(items) % 2 or any(items[i]["member"] != "A" or items[i + 1]["member"] != "B" for i in range(0, len(items), 2)):
        raise SystemExit("items are not in pair order (A, B)")
    split = items[0]["split"]
    beh = {r["item_id"]: r for r in map(json.loads, open(a.behavior)) if r}
    rec = []
    for i, it in enumerate(items):
        item_id = f"bind-{split}-{i // 2:04d}-{it['member'].lower()}"
        if item_id not in beh:
            raise SystemExit(f"{item_id} missing from {a.behavior}: score the full {split} split with `lostmap binding`")
        q = beh[item_id]["query"]
        cls = classify(q, it["slot"], it["current"], it["stale"])
        if cls != beh[item_id]["outcome"]:
            raise SystemExit(f"{item_id}: outcome {beh[item_id]['outcome']!r} in {a.behavior}, recomputed {cls!r}")
        occ = slot_occurrences(q, it["slot"])
        rec.append({"outcome": cls, "occurrences": len(occ),
                    "first": bool(occ) and one_occurrence(occ[0], it["current"], it["stale"]),
                    "last": bool(occ) and one_occurrence(occ[-1], it["current"], it["stale"])})
    pairs = [(rec[i], rec[i + 1]) for i in range(0, len(rec), 2)]
    ok = lambda r: r["outcome"] == "current_only"
    kept = [p for p in pairs if p[0]["outcome"] != "both" and p[1]["outcome"] != "both"]
    out = {"items": len(rec), "pairs": len(pairs),
           "outcomes": {k: sum(r["outcome"] == k for r in rec) for k in ("current_only", "other_only", "both", "neither")},
           "items_slot_absent": sum(r["occurrences"] == 0 for r in rec),
           "items_slot_repeated": sum(r["occurrences"] > 1 for r in rec),
           "both_listed": sum(r["outcome"] == "both" for r in rec),
           "pair_accuracy_reported": sum(ok(x) and ok(y) for x, y in pairs) / len(pairs),
           "pair_accuracy_conflicts_removed": sum(ok(x) and ok(y) for x, y in kept) / len(kept) if kept else None,
           "pairs_kept": len(kept),
           "pair_accuracy_first_occurrence": sum(x["first"] and y["first"] for x, y in pairs) / len(pairs),
           "pair_accuracy_last_occurrence": sum(x["last"] and y["last"] for x, y in pairs) / len(pairs)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    print(f"both listed {out['both_listed']} | reported {f(out['pair_accuracy_reported'])} | removed {f(out['pair_accuracy_conflicts_removed'])} "
          f"({out['pairs_kept']}) | first {f(out['pair_accuracy_first_occurrence'])} | last {f(out['pair_accuracy_last_occurrence'])}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
