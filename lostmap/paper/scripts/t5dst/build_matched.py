#!/usr/bin/env python
"""Supervision-matched corpus for T5-DST (Section 6.2, Appendix A.4).

T5-DST is trained on exactly the decision sites that fit the slot-presence probe, so the two
methods see the same training decisions with different objectives.

  train       the rows of t5dst_sft/train.jsonl (build_data.py) whose (dialogue, turn) is one of
              the probe's training sites: MultiWOZ 2.2 training turns whose annotated state names
              exactly one of hotel, restaurant, attraction and has at least one constraint for it
              (the filter of breakpoint/bp_extract_recorded.py). Site k of a dialogue is user turn
              k, which is turn 2k in the MultiWOZ numbering used by build_data.py.
              Expected: 22,083 rows from 5,932 dialogues.
  validation  the rows of t5dst_sft/validation.jsonl whose target is empty or names one domain.
              Expected: 5,605 rows. Used only to select the epoch.

Reads  $LWAM_DATA/bs1_belief_state/steps.jsonl, $LWAM_DATA/t5dst_sft/{train,validation}.jsonl
Writes $LWAM_DATA/t5dst_sft_turnmatched/{train,validation}.jsonl and DATA_MANIFEST.json
usage: build_matched.py
"""
import hashlib, json, os, sys
from pathlib import Path

DATA = Path(os.environ.get("LWAM_DATA", str(Path(__file__).resolve().parents[2] / "data")))
SRC, OUT = DATA / "t5dst_sft", DATA / "t5dst_sft_turnmatched"
LEGAL = {"restaurant": ("food", "pricerange", "area", "name"),
         "hotel": ("type", "pricerange", "area", "parking", "internet", "stars", "name"),
         "attraction": ("type", "area", "name")}
EXPECTED = {"train": (22083, "7fb4ec0f2aca21f81bf6b9c1375535f2151cc1eb2c6f57251e71a0392adf5203"),
            "validation": (5605, "117c95f386f130e621c5149632e24eaf0f0aaef4bbc483e846a6c850b870e0ae")}


def training_sites():
    """(dialogue, MultiWOZ turn id) of every probe-training site."""
    keys = set()
    for line in open(DATA / "bs1_belief_state" / "steps.jsonl"):
        r = json.loads(line)
        if r["split"] != "train": continue
        slots = set((r["slot_values"] or {}).keys()); domains = {k.split("-", 1)[0] for k in slots}
        if len(domains) != 1: continue
        dom = domains.pop()
        if dom not in LEGAL or not {k.split("-", 1)[1] for k in slots} & set(LEGAL[dom]): continue
        keys.add((r["dialogue"], str(2 * int(r["k"]))))
    return keys


def main():
    if (OUT / "train.jsonl").exists(): raise SystemExit(f"REFUSING_OVERWRITE {OUT}")
    sites = training_sites()
    train = [l for l in open(SRC / "train.jsonl") if (lambda r: (r["dialogue_id"], r["turn_id"]) in sites)(json.loads(l))]
    assert len(train) == len(sites), f"{len(sites)} training sites but {len(train)} matching rows"
    val = [json.dumps(r) + "\n" for r in map(json.loads, open(SRC / "validation.jsonl")) if " | " not in r["target"]]
    OUT.mkdir(parents=True, exist_ok=True); man = {"train_dialogues": len({json.loads(l)["dialogue_id"] for l in train})}
    for name, rows in (("train", train), ("validation", val)):
        text = "".join(rows); (OUT / f"{name}.jsonl").write_text(text); h = hashlib.sha256(text.encode()).hexdigest()
        n, want = EXPECTED[name]; man[name] = {"rows": len(rows), "sha256": h, "matches_paper_corpus": (len(rows), h) == (n, want)}
        print(f"{name}: {len(rows)} rows, sha256 {h[:16]}, same as the paper's corpus: {man[name]['matches_paper_corpus']}")
    (OUT / "DATA_MANIFEST.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
