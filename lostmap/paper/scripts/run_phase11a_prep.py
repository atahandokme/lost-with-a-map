#!/usr/bin/env python
"""Phase 11A prep: environment input schema, DB audit, length audit.

Everything is derived from TRAIN only and frozen before training. The
prompt contains no gold action label, no EmoWOZ emotion label, and no
turn at or after S_k.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import sys
from collections import Counter, defaultdict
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
RES = P8.RES
RAW = Path(__import__("os").environ.get("LWAM_DATA", str(Path(__file__).resolve().parents[1] / "data"))) / "raw" / "multiwoz22"
DBD = RAW / "db"
DOMAINS = ("restaurant", "hotel", "attraction", "train")
CONSTRAIN = {
    "restaurant": ("food", "pricerange", "area", "name"),
    "hotel": ("type", "pricerange", "area", "parking", "internet", "stars",
              "name"),
    "attraction": ("type", "area", "name"),
    "train": ("departure", "destination", "day"),
}
SHOW = {"restaurant": ("name", "food", "pricerange", "area", "phone",
                       "address", "postcode"),
        "hotel": ("name", "type", "pricerange", "area", "stars", "phone",
                  "address", "postcode"),
        "attraction": ("name", "type", "area", "phone", "address",
                       "postcode", "entrance fee"),
        "train": ("trainID", "departure", "destination", "day", "leaveAt",
                  "arriveBy", "price", "duration")}
MAX_SHOW = 2
SYS_PROMPT = ("You are the system in a Cambridge tourist-information "
              "dialogue. Reply with the next system turn only.")


def load_db():
    return {d: json.loads((DBD / f"{d}_db.json").read_text())
            for d in DOMAINS if (DBD / f"{d}_db.json").exists()}


def belief_map():
    """(dialogue_id, user_turn_index) -> {service-slot: value}, requested."""
    out = {}
    for f in glob.glob(str(RAW / "*" / "dialogues_*.json")):
        for d in json.loads(Path(f).read_text()):
            for i, t in enumerate(d["turns"]):
                if t["speaker"] != "USER":
                    continue
                bs, req, ints = {}, [], []
                for fr in t["frames"]:
                    st = fr.get("state") or {}
                    for k, v in (st.get("slot_values") or {}).items():
                        if v:
                            bs[k] = v[0]
                    for r in st.get("requested_slots") or []:
                        req.append(f"{fr['service']}-{r}")
                    ai = st.get("active_intent", "NONE")
                    if ai and ai != "NONE":
                        ints.append(ai)
                out[(d["dialogue_id"], i)] = (bs, sorted(set(req)),
                                              sorted(set(ints)))
    return out


def _n(x):
    return str(x).strip().lower()


def query(db, dom, cons):
    hits = []
    for r in db.get(dom, []):
        ok = True
        for k, v in cons.items():
            if _n(v) in ("", "dontcare", "not mentioned", "none"):
                continue
            rv = r.get(k, r.get(k.lower()))
            if rv is None or _n(rv) != _n(v):
                ok = False
                break
        if ok:
            hits.append(r)
    return hits


def observation(bs, req, db):
    """ENVIRONMENT OBSERVATION — pre-response, deterministic, no labels."""
    by = defaultdict(dict)
    for k, v in bs.items():
        if "-" not in k:
            continue
        dom, slot = k.split("-", 1)
        if dom in DOMAINS:
            by[dom][slot] = v
    lines, counts = [], {}
    for dom in sorted(by):
        cons = {k: v for k, v in by[dom].items()
                if k in CONSTRAIN.get(dom, ())}
        hits = query(db, dom, cons)
        counts[dom] = len(hits)
        cs = ", ".join(f"{k}={v}" for k, v in sorted(by[dom].items()))
        head = f"{dom}: constraints [{cs}]; matches {len(hits)}"
        cands = []
        for h in hits[:MAX_SHOW]:
            cands.append("; ".join(
                f"{k}={h.get(k, h.get(k.lower()))}" for k in SHOW[dom]
                if h.get(k, h.get(k.lower())) not in (None, "")))
        lines.append(head + ("\n  candidate: " + "\n  candidate: ".join(cands)
                             if cands else ""))
    rq = ", ".join(q.split("-", 1)[1] for q in req) if req else "none"
    return ("\n".join(lines) if lines else "no active database query"), \
        rq, counts


def build_prompt(row, bmap, db):
    """The frozen input template. Identical for TRAIN and DEV."""
    key = (row["dialogue"], row["user_turn"])
    bs, req, ints = bmap.get(key, ({}, [], []))
    dbtxt, rq, _ = observation(bs, req, db)
    cons = "\n".join(f"    {k} = {v}" for k, v in sorted(bs.items())) \
        or "    (none)"
    return (
        "[DIALOGUE]\n" + row["context_text"] + "\n\n"
        "[CURRENT STATE]\n"
        f"  intents: {', '.join(ints) if ints else 'none'}\n"
        "  constraints:\n" + cons + "\n"
        f"  requested: {rq}\n\n"
        "[DATABASE]\n" + dbtxt + "\n\n"
        "[SYSTEM RESPONSE]")


def _w(n, o):
    lg.assert_output_path(RES / f"phase11a_{n}.json").write_text(
        json.dumps(o, indent=2, default=float) + "\n")
    print(f"  wrote phase11a_{n}.json", flush=True)


def main():
    rows = [json.loads(l) for l in open(P8.DAT / "steps.jsonl")]
    tr = [r for r in rows if r["split"] == "train"]
    db, bmap = load_db(), belief_map()

    _w("input_audit", {
        "template_blocks": ["[DIALOGUE]", "[CURRENT STATE]", "[DATABASE]",
                            "[SYSTEM RESPONSE]"],
        "system_prompt": SYS_PROMPT,
        "allowed_and_used": [
            "dialogue transcript through U_k inclusive",
            "dataset-native belief slot values at U_k",
            "dataset-native active intents at U_k",
            "dataset-native requested slots at U_k",
            "deterministic DB query result computed from the belief state "
            "at U_k"],
        "explicitly_excluded": [
            "the system response S_k or any later turn",
            "any later user turn",
            "the gold semantic action label",
            "the EmoWOZ emotion label",
            "any future belief state or future DB result"],
        "action_label_in_prompt": False,
        "affect_label_in_prompt": False,
        "future_turn_in_prompt": False,
        "identical_for_train_and_dev": True,
        "example_prompt": build_prompt(tr[3], bmap, db)})

    # ---------------- DB audit ----------------
    counts, empty, zero = Counter(), 0, 0
    sizes = []
    N = min(20000, len(tr))
    for r in tr[:N]:
        key = (r["dialogue"], r["user_turn"])
        bs, req, _ = bmap.get(key, ({}, [], []))
        txt, _, c = observation(bs, req, db)
        if txt == "no active database query":
            empty += 1
        for d, n in c.items():
            counts[d] += 1
            sizes.append(n)
            if n == 0:
                zero += 1
    act_table = [
        {"act": "NoOffer",
         "required_environment_info": "the DB query returns zero matches",
         "available": True,
         "how_constructed": "deterministic query from the belief state at "
                            "U_k; the observation reports 'matches 0'",
         "leakage_risk": "none — uses no post-response information"},
        {"act": "Book",
         "required_environment_info": "that a booking was attempted and "
                                      "succeeded, plus a reference number",
         "available": False,
         "how_constructed": "MultiWOZ 2.2 ships no per-turn booking "
                            "outcome or reference number before S_k; only "
                            "the gold response contains it",
         "leakage_risk": "HIGH if supplied — the reference number exists "
                         "only in S_k",
         "status": "ENVIRONMENT-LIMITED (act partly inferable from a "
                   "complete booking constraint set; the reference "
                   "number is not)"},
        {"act": "OfferBooked",
         "required_environment_info": "completed booking plus reference",
         "available": False, "how_constructed": "same as Book",
         "leakage_risk": "HIGH", "status": "ENVIRONMENT-LIMITED"},
        {"act": "NoBook",
         "required_environment_info": "a booking simulator result "
                                      "indicating failure",
         "available": False,
         "how_constructed": "no booking simulator result is distributed "
                            "with MultiWOZ 2.2",
         "leakage_risk": "HIGH", "status": "ENVIRONMENT-LIMITED"},
        {"act": "Inform / Request / Recommend / Select / OfferBook",
         "required_environment_info": "entity attributes and match counts",
         "available": True,
         "how_constructed": "DB query result in the observation",
         "leakage_risk": "none"},
    ]
    _w("db_audit", {
        "domains": list(DOMAINS),
        "constraining_slots": {k: list(v) for k, v in CONSTRAIN.items()},
        "max_candidates_shown": MAX_SHOW,
        "n_train_audited": N,
        "fraction_with_active_query": 1 - empty / N,
        "queries_by_domain": dict(counts),
        "match_count_median": float(np.median(sizes)) if sizes else None,
        "fraction_of_queries_with_zero_matches":
            float(zero / len(sizes)) if sizes else None,
        "act_requirements": act_table,
        "environment_limited_acts": ["Book", "OfferBooked", "NoBook"],
        "environment_available_acts": ["NoOffer", "Inform", "Request",
                                       "Recommend", "Select", "OfferBook"],
        "note": "missing information is NOT fabricated; the three booking "
                "acts stay ENVIRONMENT-LIMITED and are reported separately"})

    # ---------------- length audit ----------------
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Omni-7B")
    L = np.array([len(tok(r["system_text"])["input_ids"]) for r in tr])
    p99 = float(np.percentile(L, 99))
    budget = int(min(128, np.ceil(1.10 * p99)))
    _w("length_audit", {
        "tokenizer": "Qwen/Qwen2.5-Omni-7B",
        "derived_from": "train gold system responses only",
        "mean": float(L.mean()), "median": float(np.median(L)),
        "p90": float(np.percentile(L, 90)),
        "p95": float(np.percentile(L, 95)), "p99": p99, "max": int(L.max()),
        "rule": "ceil(1.10 * TRAIN p99), capped at 128",
        "max_new_tokens": budget,
        "phase10_budget_for_contrast": 48,
        "target_dev_truncation": 0.05})
    print(f"  active DB query on {1-empty/N:.1%} of train turns; "
          f"median matches {np.median(sizes):.0f}; "
          f"{zero/len(sizes):.1%} of queries return zero")
    print(f"  gold response tokens: median {np.median(L):.0f} "
          f"p95 {np.percentile(L,95):.0f} p99 {p99:.0f} -> "
          f"max_new_tokens {budget}")


if __name__ == "__main__":
    main()
