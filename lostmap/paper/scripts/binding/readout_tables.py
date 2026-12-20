#!/usr/bin/env python
"""Current-binding readout by item stratum (Table 12) and readout versus model behavior (Table 14).

  readout_tables.py --readout results/binding/readout_items_{model}.jsonl --out FILE [--behavior items_scored.jsonl]

--readout   per-item correctness of the frozen linear readout on the 960 test items, written by
            diag/mlp_readout.py --per-item (keys item_id, cue_family, recency_congruent, readout_correct)
--behavior  per-item behavior from `python -m lostmap binding` (items_scored.jsonl, keys item_id and
            correct: the model's query names the current value and not the other candidate)

Without --behavior: readout accuracy overall, on recency-incongruent and recency-congruent items, on the
held-out correction cue family and on its recency-incongruent half, each with a Wilson 95% interval
(Table 12). With --behavior: in addition, the four readout x behavior counts, P(behavior correct |
readout wrong) and behavior item accuracy for the same strata (Table 14), on the items present in both.
"""
import argparse, json, math, re, sys
from pathlib import Path

STRATA = {"overall": lambda r: True,
          "recency_incongruent": lambda r: not r["recency_congruent"],
          "recency_congruent": lambda r: r["recency_congruent"],
          "correction": lambda r: r["cue_family"] == "correction",
          "correction_incongruent": lambda r: r["cue_family"] == "correction" and not r["recency_congruent"]}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, (c - h, c + h)


def read(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", required=True); ap.add_argument("--behavior", default=None); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = read(a.readout)
    ids = [r["item_id"] for r in rd]
    assert len(ids) == len(set(ids)), "duplicate item ids in the readout file"
    out = {"readout_file": Path(a.readout).name, "n_readout_items": len(rd), "readout": {}}
    for name, keep in STRATA.items():
        sel = [r for r in rd if keep(r)]; k = sum(r["readout_correct"] for r in sel); p, ci = wilson(k, len(sel))
        out["readout"][name] = {"n": len(sel), "k": k, "acc": p, "wilson95": list(ci)}
    if a.behavior:
        if not Path(a.behavior).exists():
            raise SystemExit(f"behavior file {a.behavior} not found: run `python -m lostmap binding` for this model first "
                             "and write its output there (--output)")
        mb = {}
        for r in read(a.behavior):
            assert r["item_id"] not in mb, f"duplicate item id {r['item_id']} in the behavior file"
            mb[r["item_id"]] = bool(r["correct"])
        bad = sorted(i for i in mb if not re.fullmatch(r"bind-test-\d{4}-[ab]", i))
        if bad:
            raise SystemExit(f"{len(bad)} behavior ids are not test item ids of binding_pairs, first {bad[:3]}")
        both = [r for r in rd if r["item_id"] in mb]
        if not both:
            raise SystemExit("the behavior and readout files share no item")
        out.update(behavior_file=Path(a.behavior).name, n_joined=len(both), n_behavior_only=len(set(mb) - set(ids)),
                   n_readout_only=len(rd) - len(both),
                   scope="complete" if len(both) == len(rd) == len(mb) else "partial: only items present in both files are counted", joint={})
        for name, keep in STRATA.items():
            sel = [r for r in both if keep(r)]
            c = {"n": len(sel),
                 "rd_ok_mb_ok": sum(r["readout_correct"] and mb[r["item_id"]] for r in sel),
                 "rd_ok_mb_wrong": sum(r["readout_correct"] and not mb[r["item_id"]] for r in sel),
                 "rd_wrong_mb_ok": sum((not r["readout_correct"]) and mb[r["item_id"]] for r in sel),
                 "rd_wrong_mb_wrong": sum((not r["readout_correct"]) and not mb[r["item_id"]] for r in sel)}
            wrong = c["rd_wrong_mb_ok"] + c["rd_wrong_mb_wrong"]
            c["P_mb_ok_given_rd_wrong"] = c["rd_wrong_mb_ok"] / wrong if wrong else None
            c["behavior_item_acc"] = (c["rd_ok_mb_ok"] + c["rd_wrong_mb_ok"]) / len(sel) if sel else None
            out["joint"][name] = c
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1))
    r = out["readout"]
    print(f"readout: overall {r['overall']['acc']:.3f}  correction {r['correction']['acc']:.3f}  correction x incongruent "
          f"{r['correction_incongruent']['acc']:.3f}" + (f"  | joint n={out['n_joined']} P(MB ok | RD wrong) "
          f"{out['joint']['overall']['P_mb_ok_given_rd_wrong']:.3f}" if a.behavior else ""), flush=True)
    print("READOUT_TABLES_DONE", a.out)


if __name__ == "__main__":
    main()
