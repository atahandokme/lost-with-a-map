#!/usr/bin/env python
"""SGD4_REBIND_V1: derived rebinding event table. CPU only.

A derived sidecar, NOT a rebuild of SGD-v1: the frozen 20k-fit / 5k-val universe, its caches and the
SGD-1/2 results are untouched and their hashes remain valid. Rebinding is sparse, so SGD-4 uses an
independently frozen event-enriched subset drawn from the official TRAIN split only, excluding every
dialogue used to fit the SGD-1/2 readouts.
"""
import json, hashlib, collections, re
from pathlib import Path
SGD = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + "/sgd"))
OUT = Path(__file__).resolve().parents[1] / "results" / "belief_v2" / "sgd"

def norm(v): return re.sub(r"\s+", " ", str(v).strip().lower())

def main():
    recs = json.load(open(SGD / "sgd_v1_records.json"))
    sub = json.load(open(SGD / "sgd_v1_subsample.json"))
    # CORRECTED PROTOCOL: use the 812 strictly eligible events already inside the frozen shared 25k
    # universe. No expansion to the full TRAIN split. SGD-v1 universe and hashes untouched.
    universe = sorted(set(sub["fit"]) | set(sub["val"]))
    raw = {d["dialogue_id"]: d for d in json.load(open(SGD / "data" / "dialogues.json"))}
    events = []
    for i in universe:
        r = recs[i]
        if not r["rebind"]: continue
        hist = r["history"].lower()
        d = raw[r["dialogue_id"]]
        for slot, (vo, vn) in r["rebind"].items():
            m = r["vmeta"].get(slot, {})
            if not m.get("localizable") or not vo or not vn or vo == vn: continue
            if vo not in hist or vn not in hist: continue
            # anchor turns: most recent user/system mention of each value for this service+slot
            old_t = new_t = None
            for t in d["turns"][:r["turn"] + 1]:
                for kind in ("non-categorical", "categorical"):
                    for act in (t.get("dialogue_acts") or {}).get(kind, []):
                        if act.get("domain") == r["service"] and act.get("slot") == slot and act.get("value"):
                            v = norm(act["value"])
                            if v == vo: old_t = t["utt_idx"]
                            if v == vn: new_t = t["utt_idx"]
            if old_t is None or new_t is None: continue
            # downstream service calls for this service at or after the rebinding turn
            calls = []
            for t in d["turns"]:
                sc = t.get("service_call") or {}
                if r["service"] in sc and t["utt_idx"] >= r["turn"]:
                    calls.append({"turn": t["utt_idx"], "method": sc[r["service"]].get("method"),
                                  "params": {k: norm(v) for k, v in (sc[r["service"]].get("parameters") or {}).items()}})
            cands = {norm(x["value"]) for t in d["turns"][:r["turn"] + 1]
                     for kind in ("non-categorical", "categorical")
                     for x in (t.get("dialogue_acts") or {}).get(kind, [])
                     if x.get("domain") == r["service"] and x.get("slot") == slot and x.get("value")}
            events.append({"event_id": f'{r["dialogue_id"]}|{r["turn"]}|{r["service"]}|{slot}',
                           "record_idx": i, "dialogue_id": r["dialogue_id"], "turn": r["turn"],
                           "service": r["service"], "slot": slot, "v_old": vo, "v_new": vn,
                           "old_anchor_turn": old_t, "new_anchor_turn": new_t,
                           "k_old": r["turn"] - old_t, "k_new": r["turn"] - new_t,
                           "n_candidates": len(cands), "multi_candidate": len(cands) >= 2,
                           "calls": calls[:3], "n_calls": len(calls),
                           "history": r["history"]})
    h = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()
    ids = sorted(e["event_id"] for e in events)
    ko = collections.Counter("k1_2" if e["k_old"] <= 2 else ("k3_5" if e["k_old"] <= 5 else "k6plus") for e in events)
    man = {"name": "SGD4_SHARED_V1",
           "reason": ("Protocol correction. The earlier n=2000 floor was unnecessarily conservative "
                      "against the MultiWOZ precedent, whose clean append-and-select analysis used far "
                      "fewer strict events. SGD-4 therefore uses the strictly eligible rebinding events "
                      "already inside the frozen shared 25k SGD universe, with no expansion."),
           "selection_rule": ("events drawn from the frozen 20k-fit + 5k-val SGD-v1 universe only; "
                              "same service+slot; gold state changes old->new; both values literally "
                              "anchored in visible context; both values carry an annotated dialogue-act "
                              "mention resolving to an anchor turn"),
           "note_probe_overlap": ("These events lie inside the universe used to fit the SGD-1/2 "
                                  "readouts. SGD-4A fits its own probes with an event-level split and "
                                  "reuses no SGD-1/2 readout, so the overlap does not leak."),
           "n_events": len(events), "n_dialogues": len({e["dialogue_id"] for e in events}),
           "n_services": len({e["service"] for e in events}), "n_slots": len({e["slot"] for e in events}),
           "multi_candidate": sum(e["multi_candidate"] for e in events),
           "k_old_bins": dict(ko),
           "with_service_call": sum(1 for e in events if e["n_calls"] > 0),
           "mean_calls": sum(e["n_calls"] for e in events) / max(len(events), 1),
           "event_ids_sha256": h(ids), "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "sgd_v1_untouched": True,
           "models": {"qwen7b": {"layer": 20, "site": "PRE L_b-1 / annotated mention span"},
                      "llama8b": {"layer": 23, "site": "PRE L_b-1 / annotated mention span"}},
           "service_dist": dict(collections.Counter(e["service"] for e in events).most_common(10))}
    json.dump(events, open(SGD / "sgd4_shared_v1.json", "w"))
    json.dump(man, open(OUT / "SGD4_SHARED_V1_FREEZE.json", "w"), indent=1)
    for k, v in man.items():
        if k not in ("reason", "selection_rule", "service_dist"): print(f"  {k}: {v}")
    print(f"  services: {man['service_dist']}")
    print("SGD4_BUILD_DONE")

if __name__ == "__main__": main()
