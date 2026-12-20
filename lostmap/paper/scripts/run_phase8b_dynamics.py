#!/usr/bin/env python
"""Phase 8B build + extraction.

Substrate: MultiWOZ 2.2 + EmoWOZ, TRAIN and DEV only. The held-out split
is never loaded by any code path here.

Interaction step k:  U_k (user)  ->  S_k (system)  ->  U_{k+1} (user)
    h_k       hidden state at the final user-context position of U_k,
              strictly before any S_k token
    dh_k      h[L_b] - h[L_b - 1] with S_k as target (response-onset
              decision boundary; no artificial EOT cue)
"""

from __future__ import annotations

import argparse
import difflib
import glob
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

RES = lg.PROJECT_ROOT / "results"
ART = lg.PROJECT_ROOT / "artifacts" / "phase8b"
RAW = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + "/raw"))
DAT = lg.local_data_root() / "phase8b"

LAYERS = (10, 15, 20)
# splits used in this phase; the held-out split is deliberately absent
SPLITS = ("train", "dev")
# frozen train-support thresholds
MIN_INTENT, MIN_SLOT, MIN_REQ, MIN_ACT, MIN_INFORM = 200, 500, 200, 500, 500
AFFECT_PRIMARY = ("neutral", "satisfied", "dissatisfied")
EMO_NAMES = {0: "neutral", 1: "fearful", 2: "dissatisfied", 3: "apologetic",
             4: "abusive", 5: "excited", 6: "satisfied"}

# frozen alignment resolution: user-turn text divergence invalidates the
# EmoWOZ label, system-turn divergence does not touch any label we use
EXCLUDE_DIALOGUES = ("MUL2401.json", "PMUL2155.json", "PMUL3759.json",
                     "MUL0097.json", "PMUL4204.json", "SNG0068.json",
                     "MUL0813.json")
SAFE_SYSTEM_ONLY = ("PMUL0382.json", "PMUL0492.json", "MUL0120.json",
                    "MUL0125.json")

SYS_PROMPT = ("You are a helpful assistant for a task-oriented "
              "conversation about travel, dining and accommodation.")


def _splits():
    """Dialogue-level split map. The held-out split is never read."""
    sp = json.loads((RAW / "emowoz" / "data-split.json").read_text())
    out = {}
    for s in SPLITS:                      # excludes the held-out split
        for did in sp[s]["multiwoz"]:
            out[did] = s
    return out


def _load_corpus():
    mw = {}
    for f in glob.glob(str(RAW / "multiwoz22" / "*" / "dialogues_*.json")):
        for d in json.loads(Path(f).read_text()):
            mw[d["dialogue_id"]] = d
    ew = json.loads((RAW / "emowoz" / "emowoz-multiwoz.json").read_text())
    da = json.loads((RAW / "multiwoz22" / "dialog_acts.json").read_text())
    return mw, ew, da


def belief_of(turn):
    bs, req, intents = {}, set(), set()
    for fr in turn["frames"]:
        st = fr.get("state") or {}
        for k, v in (st.get("slot_values") or {}).items():
            if v:
                bs[k] = v[0]
        for r in st.get("requested_slots") or []:
            req.add(f"{fr['service']}-{r}")
        ai = st.get("active_intent", "NONE")
        if ai and ai != "NONE":
            intents.add(ai)
    return bs, sorted(req), sorted(intents)


def acts_of(da, did, tid):
    rec = da.get(did, {}).get(str(tid), {})
    dact = rec.get("dialog_act") or {}
    funcs = sorted({a.split("-")[-1] for a in dact})
    informed = sorted({sl[0] for pairs in dact.values() for sl in pairs
                       if sl[0] != "none"})
    return sorted(dact), funcs, informed


def op_class(dact_keys):
    tail = [a.split("-")[-1] for a in dact_keys]
    if any(a.startswith("Booking-Book") for a in dact_keys) or \
            "OfferBooked" in tail:
        return "book"
    if "NoOffer" in tail:
        return "no_entity"
    if any(x in tail for x in ("Recommend", "Select", "OfferBook")):
        return "offer"
    if "Inform" in tail:
        return "inform_entity"
    return "none"


def render(turns, upto):
    """Dialogue transcript through turn index `upto` (a USER turn)."""
    out = []
    for j in range(upto + 1):
        who = "User" if turns[j]["speaker"] == "USER" else "System"
        out.append(f"{who}: {turns[j]['utterance']}")
    return "\n".join(out)


def build_steps():
    """Emit one record per interaction step k. No S_k text enters the
    context field; it is carried separately as the delta-h target."""
    mw, ew, da = _load_corpus()
    smap = _splits()
    hard = []
    for did, d in mw.items():
        log = ew[did]["log"]
        for i in range(min(len(log), len(d["turns"]))):
            a = " ".join(d["turns"][i]["utterance"].lower().split())
            b = " ".join(log[i]["text"].lower().split())
            if a != b:
                r = difflib.SequenceMatcher(None, a, b).ratio()
                if r < 0.90:
                    hard.append({"dialogue": did, "turn": i,
                                 "speaker": d["turns"][i]["speaker"],
                                 "ratio": round(r, 3)})

    steps, excluded = [], 0
    for did, d in mw.items():
        if did not in smap:
            continue
        if did in EXCLUDE_DIALOGUES:
            excluded += 1
            continue
        turns, log = d["turns"], ew[did]["log"]
        uidx = [i for i, t in enumerate(turns) if t["speaker"] == "USER"]
        for k, i in enumerate(uidx):
            if i + 1 >= len(turns) or turns[i + 1]["speaker"] != "SYSTEM":
                continue
            bs, req, intents = belief_of(turns[i])
            g = [x for x in log[i].get("emotion", []) if "emotion" in x]
            emo = g[0]["emotion"] if g else None
            dact, funcs, informed = acts_of(da, did, i + 1)
            steps.append({
                "step_id": f"{did}#{k}", "dialogue": did,
                "split": smap[did], "k": k, "user_turn": i,
                "context_text": render(turns, i),
                "system_text": turns[i + 1]["utterance"],
                "slot_types": sorted(bs), "n_constraints": len(bs),
                "intents": intents, "requested": req,
                "emotion": emo,
                "sys_act_keys": dact, "sys_act_funcs": funcs,
                "informed_slots": informed,
                "op_class": op_class(dact),
                "n_prior_turns": i, "n_user_words":
                    len(turns[i]["utterance"].split())})

    # ---- vocabularies from TRAIN counts only ----
    tr = [s for s in steps if s["split"] == "train"]
    ci = Counter(x for s in tr for x in s["intents"])
    cs = Counter(x for s in tr for x in s["slot_types"])
    cr = Counter(x for s in tr for x in s["requested"])
    ca = Counter(x for s in tr for x in s["sys_act_funcs"])
    cf = Counter(x for s in tr for x in s["informed_slots"])
    ce = Counter(EMO_NAMES[s["emotion"]] for s in tr
                 if s["emotion"] is not None)
    vocab = {
        "intents": sorted(k for k, v in ci.items() if v >= MIN_INTENT),
        "slot_types": sorted(k for k, v in cs.items() if v >= MIN_SLOT),
        "requested_types": sorted(k for k, v in cr.items() if v >= MIN_REQ),
        "act_functions": sorted(k for k, v in ca.items() if v >= MIN_ACT),
        "informed_slots": sorted(k for k, v in cf.items() if v >= MIN_INFORM),
        "affect_primary": list(AFFECT_PRIMARY),
        "thresholds": {"intent": MIN_INTENT, "slot": MIN_SLOT,
                       "requested": MIN_REQ, "act": MIN_ACT,
                       "informed": MIN_INFORM},
    }

    DAT.mkdir(parents=True, exist_ok=True)
    lg.assert_output_path(DAT)
    with open(DAT / "steps.jsonl", "w") as f:
        for s in steps:
            f.write(json.dumps(s) + "\n")

    per = Counter(s["split"] for s in steps)
    ndlg = len({s["dialogue"] for s in steps})
    n_trans = 0
    by_d = {}
    for s in steps:
        by_d.setdefault(s["dialogue"], []).append(s["k"])
    for v in by_d.values():
        ks = sorted(v)
        n_trans += sum(1 for a, b in zip(ks, ks[1:]) if b == a + 1)
    doc = {
        "substrate": "MultiWOZ 2.2 + EmoWOZ (human dialogues only; "
                     "DialMAGE excluded)",
        "split_level": "dialogue",
        "test_split_loaded": False,
        "splits_used": list(SPLITS),
        "vocabularies_derived_from": "train",
        "low_similarity_resolution": {
            "n_cases": len(hard),
            "cases": hard,
            "exclude_dialogue": list(EXCLUDE_DIALOGUES),
            "exclude_reason": "the divergent turn is a USER turn, so the "
                              "EmoWOZ emotion label was assigned to "
                              "materially different text",
            "safe_index_alignment": list(SAFE_SYSTEM_ONLY),
            "safe_reason": "the divergent turn is a SYSTEM turn; EmoWOZ "
                           "assigns no emotion to system turns and the "
                           "act annotation is aligned to 2.2 text",
            "repairable_normalization": [],
            "labels_moved_between_turns": False},
        "n_dialogues_excluded": excluded,
        "n_dialogues": ndlg,
        "n_steps": len(steps),
        "steps_per_split": dict(per),
        "n_consecutive_transitions": n_trans,
        "vocabularies": vocab,
        "train_label_counts": {
            "intents": dict(ci.most_common()),
            "act_functions": dict(ca.most_common()),
            "affect": dict(ce.most_common()),
            "n_slot_types_total": len(cs),
            "n_requested_types_total": len(cr)},
    }
    lg.assert_output_path(RES / "phase8b_alignment.json").write_text(
        json.dumps(doc, indent=2, default=float) + "\n")
    print(f"steps {len(steps)} over {ndlg} dialogues "
          f"({dict(per)}), transitions {n_trans}")
    print("vocab:", {k: len(v) for k, v in vocab.items()
                     if isinstance(v, list)})


# --------------------------------------------------------------- extract

def stage_extract(gpus):
    import torch
    sys.path.insert(0, str(lg.aux_code_root()))
    import extract_acts as ea
    rows = [json.loads(l) for l in open(DAT / "steps.jsonl")]
    shard = int(os.environ.get("P8B_SHARD", "0"))
    rows = [r for i, r in enumerate(rows) if i % gpus == shard]
    out = DAT / "acts"
    out.mkdir(parents=True, exist_ok=True)
    lg.assert_output_path(out)
    mdl = ea.load_thinker(attn_implementation="sdpa")
    proc = ea.load_processor()
    ids = []
    pre = {li: [] for li in LAYERS}
    dl = {li: [] for li in LAYERS}
    flog = open(out / f"shard{shard}.jsonl", "a")
    t0 = time.time()
    for n, r in enumerate(rows):
        try:
            msgs = [{"role": "system",
                     "content": [{"type": "text", "text": SYS_PROMPT}]},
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
                # h_k: strictly before any S_k token
                pre[li].append(h[L_b - 1].cpu().numpy().astype(np.float32))
                dl[li].append((h[L_b] - h[L_b - 1]).cpu().numpy()
                              .astype(np.float32))
            ids.append(r["step_id"])
            flog.write(json.dumps({"step_id": r["step_id"],
                                   "status": "ok"}) + "\n")
        except Exception as e:
            flog.write(json.dumps({"step_id": r["step_id"], "status": "fail",
                                   "error": str(e)[:100]}) + "\n")
        if (n + 1) % 1000 == 0:
            print(f"  shard{shard}: {n+1}/{len(rows)} "
                  f"({(n+1)/(time.time()-t0):.2f}/s)", flush=True)
    flog.close()
    np.savez_compressed(
        out / f"shard{shard}_h.npz", ids=np.array(ids),
        **{f"pre_L{li}": np.stack(pre[li]) for li in LAYERS},
        **{f"dl_L{li}": np.stack(dl[li]) for li in LAYERS})
    print(f"shard{shard} DONE {len(ids)} rows {(time.time()-t0)/60:.1f} min")


def load_acts():
    """All extracted steps, joined to their records."""
    E = {json.loads(l)["step_id"]: json.loads(l)
         for l in open(DAT / "steps.jsonl")}
    ids, pre, dl = [], {li: [] for li in LAYERS}, {li: [] for li in LAYERS}
    for f in sorted(glob.glob(str(DAT / "acts" / "shard*_h.npz"))):
        z = np.load(f)
        ids.extend(list(z["ids"]))
        for li in LAYERS:
            pre[li].append(z[f"pre_L{li}"])
            dl[li].append(z[f"dl_L{li}"])
    rows = [E[str(i)] for i in ids]
    return {"rows": rows,
            "h": {li: np.concatenate(pre[li]) for li in LAYERS},
            "dh": {li: np.concatenate(dl[li]) for li in LAYERS}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--gpus", type=int, default=7)
    a = ap.parse_args()
    if a.stage == "build":
        build_steps()
    elif a.stage == "extract":
        stage_extract(a.gpus)
    else:
        import importlib.util
        p = Path(__file__).resolve().parent / "run_phase8b_analysis.py"
        s = importlib.util.spec_from_file_location("p8b_an", p)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        m.main(a)


if __name__ == "__main__":
    main()
