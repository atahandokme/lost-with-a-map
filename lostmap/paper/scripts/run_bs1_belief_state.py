#!/usr/bin/env python
"""BS1 — latent belief-state decoding.

READOUT ONLY. No weight is updated, no activation is written to, no basis
is refitted. The frozen phase-8B STATE bases are consumed as given.

Stages
  build    step records for train/dev/test with canonical belief state
  extract  TEST activations only, phase-8B code path verbatim
  ontology eligible slots and classes from TRAIN counts only
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from latent_geometry import paths as lg  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent


def _load(n):
    s = importlib.util.spec_from_file_location(n, SCRIPTS / f"{n}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


P8 = _load("run_phase8b_dynamics")

OUT = lg.PROJECT_ROOT / "results" / "bs1_belief_state"
DAT = lg.local_data_root() / "bs1_belief_state"
RAW = P8.RAW
STEPS_SHA256 = "dc7463404d6e1e4195b87fad0f37056763772f28873e810e7ac48524ad854e09"
LAYERS = (10, 15, 20)
SPLITS = ("train", "dev", "test")
DOMAINS = ("attraction", "hotel", "restaurant", "taxi", "train")

# frozen eligibility minimums (PREREG section 6)
MIN_OCC, MIN_REQ, MIN_CAT, MIN_CLASS, MIN_UPD = 200, 200, 200, 50, 200


def _w(name, obj):
    p = lg.assert_output_path(OUT / name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=float) + "\n")
    print(f"  wrote {name}", flush=True)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_arr(a):
    return hashlib.sha256(
        np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


# ----------------------------------------------------------------- build

def _splits_all():
    """Dialogue-level split map over ALL three splits (BS1 needs TEST)."""
    sp = json.loads((RAW / "emowoz" / "data-split.json").read_text())
    out = {}
    for s in SPLITS:
        for did in sp[s]["multiwoz"]:
            out[did] = s
    return out


def belief_full(turn):
    """Canonical per-turn state: alias lists kept, nothing discarded."""
    sv, req, intents = {}, set(), set()
    for fr in turn["frames"]:
        st = fr.get("state") or {}
        for k, v in (st.get("slot_values") or {}).items():
            if v:
                sv[k] = list(v)
        for r in st.get("requested_slots") or []:
            req.add(r)
        ai = st.get("active_intent", "NONE")
        if ai and ai != "NONE":
            intents.add(ai)
    return sv, sorted(req), sorted(intents)


def build_steps():
    mw, ew, da = P8._load_corpus()
    smap = _splits_all()
    steps, excluded = [], 0
    for did, d in mw.items():
        if did not in smap:
            continue
        if did in P8.EXCLUDE_DIALOGUES:
            excluded += 1
            continue
        turns = d["turns"]
        log = ew[did]["log"]
        uidx = [i for i, t in enumerate(turns) if t["speaker"] == "USER"]
        for k, i in enumerate(uidx):
            if i + 1 >= len(turns) or turns[i + 1]["speaker"] != "SYSTEM":
                continue
            sv, req, intents = belief_full(turns[i])
            g = [x for x in log[i].get("emotion", []) if "emotion" in x]
            emo = g[0]["emotion"] if g else None
            steps.append({
                "step_id": f"{did}#{k}", "dialogue": did,
                "split": smap[did], "k": k, "user_turn": i,
                "context_text": P8.render(turns, i),
                "system_text": turns[i + 1]["utterance"],
                "slot_values": sv, "requested": req, "intents": intents,
                "n_constraints": len(sv), "emotion": emo,
                "n_prior_turns": i,
                "n_user_words": len(turns[i]["utterance"].split())})

    DAT.mkdir(parents=True, exist_ok=True)
    lg.assert_output_path(DAT)
    with open(DAT / "steps.jsonl", "w") as f:
        for s in steps:
            f.write(json.dumps(s) + "\n")

    # ---- HARD STOP: train/dev step_id set must reproduce phase 8B ----
    ref_file = P8.DAT / "steps.jsonl"
    if ref_file.exists():
        ref = set()
        for line in open(ref_file):
            ref.add(json.loads(line)["step_id"])
        mine = {s["step_id"] for s in steps if s["split"] in ("train", "dev")}
        if mine != ref:
            raise SystemExit(
                f"HARD STOP: step_id mismatch vs phase 8B. "
                f"only_bs1={len(mine - ref)} only_p8b={len(ref - mine)}")
    else:
        # Without the earlier reference file, the build is checked against the SHA-256 of the
        # turn records used for the paper (71,462 turns from MultiWOZ 2.2 with the EmoWOZ split).
        got = sha_file(DAT / "steps.jsonl")
        if got != STEPS_SHA256 and not os.environ.get("LOSTMAP_ALLOW_STEPS_MISMATCH"):
            raise SystemExit(
                f"HARD STOP: steps.jsonl sha256 {got} differs from the paper's {STEPS_SHA256}. "
                "Check the MultiWOZ 2.2 and EmoWOZ copies, or set LOSTMAP_ALLOW_STEPS_MISMATCH=1 "
                "to continue with your own data (results will not be the paper's).")
    # dialogue disjointness
    bysplit = {}
    for s in steps:
        bysplit.setdefault(s["split"], set()).add(s["dialogue"])
    for a in SPLITS:
        for b in SPLITS:
            if a < b and bysplit[a] & bysplit[b]:
                raise SystemExit(f"HARD STOP: dialogue overlap {a}/{b}")

    per = Counter(s["split"] for s in steps)
    ndlg = {s: len(v) for s, v in bysplit.items()}
    trans = {s: 0 for s in SPLITS}
    byd = {}
    for s in steps:
        byd.setdefault((s["dialogue"], s["split"]), []).append(s["k"])
    for (dd, sp), ks in byd.items():
        ks = sorted(ks)
        trans[sp] += sum(1 for a, b in zip(ks, ks[1:]) if b == a + 1)

    _w("dataset_manifest.json", {
        "dataset": "MultiWOZ 2.2 dialogues, EmoWOZ dialogue-level split",
        "raw_root": str(RAW),
        "multiwoz_files_sha256": {
            Path(f).name: sha_file(f) for f in sorted(
                glob.glob(str(RAW / "multiwoz22" / "*" / "dialogues_*.json")))
        },
        "schema_sha256": sha_file(RAW / "multiwoz22" / "schema.json"),
        "emowoz_split_sha256": sha_file(RAW / "emowoz" / "data-split.json"),
        "excluded_dialogues": list(P8.EXCLUDE_DIALOGUES),
        "n_dialogues_excluded": excluded,
        "steps_file": str(DAT / "steps.jsonl"),
        "steps_file_sha256": sha_file(DAT / "steps.jsonl"),
        "phase8b_train_dev_step_ids_reproduced": True,
        "convlab_multiwoz21_used": False})
    _w("split_manifest.json", {
        "split_level": "dialogue",
        "dialogue_disjoint": True,
        "turn_random_split": False,
        "n_dialogues": ndlg, "n_steps": dict(per),
        "n_consecutive_transitions": trans,
        "geometry_saw_test": False,
        "geometry_fit_splits": ["train"],
        "geometry_validation_split": ["dev"]})
    print(f"steps {len(steps)} dialogues {ndlg} per-split {dict(per)} "
          f"transitions {trans}", flush=True)


# --------------------------------------------------------------- extract

def stage_extract(gpus):
    """TEST activations only. Phase-8B forward pass verbatim."""
    import torch
    sys.path.insert(0, str(lg.aux_code_root()))
    import extract_acts as ea
    rows = [json.loads(l) for l in open(DAT / "steps.jsonl")]
    rows = [r for r in rows if r["split"] == "test"]
    shard = int(os.environ.get("BS1_SHARD", "0"))
    rows = [r for i, r in enumerate(rows) if i % gpus == shard]
    out = DAT / "acts_test"
    out.mkdir(parents=True, exist_ok=True)
    lg.assert_output_path(out)
    if (out / f"shard{shard}_h.npz").exists():
        print(f"shard{shard} already complete, skipping", flush=True)
        return
    mdl = ea.load_thinker(attn_implementation="sdpa")
    proc = ea.load_processor()
    ids, pre = [], {li: [] for li in LAYERS}
    flog = open(out / f"shard{shard}.jsonl", "a")
    t0 = time.time()
    for n, r in enumerate(rows):
        try:
            msgs = [{"role": "system",
                     "content": [{"type": "text", "text": P8.SYS_PROMPT}]},
                    {"role": "user",
                     "content": [{"type": "text",
                                  "text": r["context_text"]}]}]
            base = proc.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True)
            L_b = proc(text=base, return_tensors="pt")["input_ids"].shape[1]
            enc = proc(text=base + r["system_text"], return_tensors="pt")
            enc = {k: v.to("cuda") for k, v in enc.items()
                   if isinstance(v, torch.Tensor)}
            if enc["input_ids"].shape[1] <= L_b:
                raise ValueError("empty system target")
            with torch.no_grad():
                o = mdl(**enc, output_hidden_states=True)
            for li in LAYERS:
                h = o.hidden_states[li + 1][0].float()
                pre[li].append(h[L_b - 1].cpu().numpy().astype(np.float32))
            ids.append(r["step_id"])
            flog.write(json.dumps({"step_id": r["step_id"],
                                   "status": "ok"}) + "\n")
        except Exception as e:
            flog.write(json.dumps({"step_id": r["step_id"], "status": "fail",
                                   "error": str(e)[:200]}) + "\n")
        if (n + 1) % 500 == 0:
            print(f"  shard{shard}: {n+1}/{len(rows)} "
                  f"({(n+1)/(time.time()-t0):.2f}/s)", flush=True)
    flog.close()
    np.savez_compressed(
        out / f"shard{shard}_h.npz", ids=np.array(ids),
        **{f"pre_L{li}": np.stack(pre[li]) for li in LAYERS})
    print(f"shard{shard} DONE {len(ids)}/{len(rows)} rows "
          f"{(time.time()-t0)/60:.1f} min", flush=True)


# -------------------------------------------------------------- ontology

def canon_value(aliases, pv):
    """Frozen canonicalizer (PREREG section 5). Returns value or None."""
    for a in aliases:
        s = " ".join(str(a).lower().split())
        if s == "dontcare":
            return "dontcare"
        if s in pv:
            return s
    return None


def schema_tables():
    sch = json.loads((RAW / "multiwoz22" / "schema.json").read_text())
    cat, allslots = {}, set()
    for sv in sch:
        if sv["service_name"] not in DOMAINS:
            continue
        for sl in sv["slots"]:
            allslots.add(sl["name"])
            if sl.get("is_categorical"):
                cat[sl["name"]] = {
                    " ".join(str(x).lower().split())
                    for x in sl.get("possible_values", [])}
    return cat, allslots


def stage_ontology():
    rows = [json.loads(l) for l in open(DAT / "steps.jsonl")]
    tr = [r for r in rows if r["split"] == "train"]
    cat, allslots = schema_tables()

    occ = Counter()
    req = Counter()
    valc = {s: Counter() for s in cat}
    unmap = {s: 0 for s in cat}
    for r in tr:
        for k in r["slot_values"]:
            if k in allslots:
                occ[k] += 1
        for q in r["requested"]:
            if q.split("-")[0] in DOMAINS:
                req[q] += 1
        for s, pv in cat.items():
            a = r["slot_values"].get(s)
            if not a:
                valc[s]["NONE"] += 1
                continue
            c = canon_value(a, pv)
            if c is None:
                unmap[s] += 1
            else:
                valc[s][c] += 1

    occ_slots = sorted(k for k, v in occ.items() if v >= MIN_OCC)
    req_slots = sorted(k for k, v in req.items() if v >= MIN_REQ)

    cat_slots, classes = [], {}
    for s, pv in sorted(cat.items()):
        nn = sum(v for c, v in valc[s].items() if c != "NONE")
        keep = sorted(c for c, v in valc[s].items()
                      if c != "NONE" and v >= MIN_CLASS)
        if nn >= MIN_CAT and len(keep) >= 2:
            cat_slots.append(s)
            classes[s] = ["NONE"] + keep

    _w("ontology.json", {
        "source": "official MultiWOZ 2.2 schema.json + TRAIN counts only",
        "domains": list(DOMAINS),
        "domains_excluded": ["hospital", "police", "bus"],
        "minimums": {"occupancy": MIN_OCC, "requested": MIN_REQ,
                     "categorical_slot": MIN_CAT, "categorical_class":
                     MIN_CLASS, "update_class": MIN_UPD},
        "schema_categorical_slots": sorted(cat),
        "occupancy_slots": occ_slots,
        "requested_slots": req_slots,
        "categorical_slots": cat_slots,
        "categorical_classes": classes,
        "canonicalizer": "first alias resolving to dontcare or to a "
                         "schema possible_value, lowercased and "
                         "whitespace collapsed; otherwise UNMAPPABLE"})
    _w("target_statistics.json", {
        "n_train_steps": len(tr),
        "occupancy_train_counts": dict(occ.most_common()),
        "requested_train_counts": dict(req.most_common()),
        "categorical_value_train_counts": {s: dict(valc[s].most_common())
                                           for s in sorted(cat)},
        "categorical_unmappable_train_counts": unmap,
        "n_occupancy_slots": len(occ_slots),
        "n_requested_slots": len(req_slots),
        "n_categorical_slots": len(cat_slots)})
    print(f"occupancy {len(occ_slots)}  requested {len(req_slots)}  "
          f"categorical {len(cat_slots)}", flush=True)
    print("categorical:", cat_slots, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--gpus", type=int, default=8)
    a = ap.parse_args()
    {"build": build_steps,
     "extract": lambda: stage_extract(a.gpus),
     "ontology": stage_ontology}[a.stage]()


if __name__ == "__main__":
    main()
