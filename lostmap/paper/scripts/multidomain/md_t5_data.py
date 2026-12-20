#!/usr/bin/env python
"""Multi-domain extension, T5-DST-MD step 1: training data for t5dst/train_t5dst_matched.py.

  md_t5_data.py

Input: the dialogue through the current user turn (user:/system: lines, as the single-domain T5-DST). Target: the full
multi-domain state, domains in the order attraction, hotel, restaurant joined by ' | ', slots in the tracker's order,
dontcare omitted, 'none' when empty. Train and dev turns of the multi-domain populations; the few whose reference query
does not round-trip are left out and counted (paper: 46,805 training examples). Writes data/t5dst_md/{train,validation}.jsonl.
"""
import hashlib, json, os, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import md_common as M
DOMS = ["attraction", "hotel", "restaurant"]
CANON = {"restaurant": ["food", "pricerange", "area", "name"], "hotel": ["type", "pricerange", "area", "parking", "internet", "stars", "name"], "attraction": ["type", "area", "name"]}
OUT = Path(os.environ.get("LWAM_DATA", str(M.R / "data"))) / "t5dst_md"


def t5_input(context_text):
    return re.sub(r"^User: ", "user: ", re.sub(r"^System: ", "system: ", context_text, flags=re.M), flags=re.M)


def main():
    OUT.mkdir(parents=True, exist_ok=True); stats = {}
    for name, sp in (("train", "train"), ("validation", "dev")):
        rows, nf, none = [], 0, 0
        for x in M.manifest(sp):
            if not x["roundtrip"]: nf += 1; continue
            R_, _O = M.split_gold(x["golds"])
            for d, g in R_.items(): assert set(g) <= set(CANON[d]), (x["step_id"], d, g)
            tgt = " | ".join("domain: " + d + "".join(f"; {s}: {R_[d][s]}" for s in CANON[d] if s in R_[d]) for d in DOMS if d in R_) or "none"; none += tgt == "none"
            rows.append({"input": t5_input(x["context_text"]), "target": tgt, "dialogue_id": x["dialogue"], "k": x["k"], "step_id": x["step_id"], "flag": x["flag"]})
        p = OUT / f"{name}.jsonl"; p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        stats[name] = {"examples": len(rows), "excluded_roundtrip_false": nf, "none_targets": none, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    json.dump({"source": "results/multidomain/md_{train,dev}.jsonl", "splits": stats}, open(OUT / "DATA_MANIFEST.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
