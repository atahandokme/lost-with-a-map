#!/usr/bin/env python
"""SGD-v1 canonical dataset. CPU only, no model.

B_t^SGD = (D_t service, I_t active_intent, S_t active slot keys, V_t exact bindings, R_t requested).
active_intent is kept as its own variable and is never folded into S.

Historical mention metadata comes from SGD's own non-categorical dialogue-act character spans, plus
conservative literal normalized matching for categorical values. Nothing is inferred by a model; a
value with no reliable textual anchor is marked unavailable for localization rather than guessed.
"""
import json, sys, hashlib, collections, re
from pathlib import Path
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
SGD = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + "/sgd"))
OUT = R / "results" / "belief_v2" / "sgd"

def norm(v): return re.sub(r"\s+", " ", str(v).strip().lower())

def build():
    dials = json.load(open(SGD / "data" / "dialogues.json"))
    onto = json.load(open(SGD / "data" / "ontology.json"))
    recs = []
    for d in dials:
        split = d["data_split"]; did = d["dialogue_id"]
        # per-service history of (turn_idx, slot, value, span_available)
        hist = collections.defaultdict(list)
        prev_state = {}
        for t in d["turns"]:
            if t["speaker"] != "user":
                # system acts can also introduce values; record them as history mentions
                for kind in ("non-categorical", "categorical"):
                    for a in (t.get("dialogue_acts") or {}).get(kind, []):
                        if a.get("value"):
                            hist[(a["domain"], a["slot"])].append(
                                {"turn": t["utt_idx"], "value": norm(a["value"]), "speaker": "system",
                                 "span": (a.get("start"), a.get("end")) if a.get("start") is not None else None})
                continue
            # user turn: record its own act mentions first
            for kind in ("non-categorical", "categorical"):
                for a in (t.get("dialogue_acts") or {}).get(kind, []):
                    if a.get("value"):
                        hist[(a["domain"], a["slot"])].append(
                            {"turn": t["utt_idx"], "value": norm(a["value"]), "speaker": "user",
                             "span": (a.get("start"), a.get("end")) if a.get("start") is not None else None})
            state = t.get("state") or {}
            for service, slots in state.items():
                V = {k: norm(v) for k, v in slots.items() if v not in ("", None)}
                if not V: continue
                S = sorted(V)
                Rq = sorted(t.get("requested_slots", {}).get(service, []) if isinstance(t.get("requested_slots"), dict)
                            else (t.get("requested_slots") or []))
                I = t.get("active_intent") or ""
                if isinstance(I, dict): I = I.get(service, "")
                prev = prev_state.get(service, {})
                rebinds = {k: (prev[k], V[k]) for k in V if k in prev and prev[k] != V[k]}
                vmeta = {}
                for k, v in V.items():
                    cands = [h for h in hist[(service, k)] if h["turn"] <= t["utt_idx"]]
                    match = [h for h in cands if h["value"] == v]
                    vmeta[k] = {"n_candidates": len({h["value"] for h in cands}),
                                "n_mentions": len(match),
                                "first_mention": match[0]["turn"] if match else None,
                                "last_mention": match[-1]["turn"] if match else None,
                                "has_span": bool(match and match[-1]["span"]),
                                "distance": (t["utt_idx"] - match[-1]["turn"]) if match else None,
                                "localizable": bool(match)}
                recs.append({"dialogue_id": did, "split": split, "turn": t["utt_idx"], "service": service,
                             "intent": I, "S": S, "V": V, "R": Rq, "rebind": rebinds, "vmeta": vmeta,
                             "utterance": t["utterance"],
                             "history": "\n".join(f"{x['speaker'].capitalize()}: {x['utterance']}"
                                                  for x in d["turns"][:t["utt_idx"] + 1])})
                prev_state[service] = dict(V)
    return recs, onto

if __name__ == "__main__":
    recs, onto = build()
    h = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()
    by = collections.Counter(r["split"] for r in recs)
    services = sorted({r["service"] for r in recs})
    intents = sorted({r["intent"] for r in recs if r["intent"]})
    slots = sorted({f'{r["service"]}-{k}' for r in recs for k in r["V"]})
    reqs = sorted({f'{r["service"]}-{x}' for r in recs for x in r["R"]})
    reb = [r for r in recs if r["rebind"]]
    loc = [r for r in recs if any(m["localizable"] for m in r["vmeta"].values())]
    span = [r for r in recs if any(m["has_span"] for m in r["vmeta"].values())]
    multi = [r for r in recs if any(m["n_candidates"] >= 2 for m in r["vmeta"].values())]
    withR = [r for r in recs if r["R"]]
    man = {"n_records": len(recs), "by_split": dict(by),
           "n_dialogues": len({r["dialogue_id"] for r in recs}),
           "n_services": len(services), "n_intents": len(intents),
           "n_slot_keys": len(slots), "n_request_keys": len(reqs),
           "n_rebinding_turns": len(reb),
           "n_rebinding_events": sum(len(r["rebind"]) for r in reb),
           "n_localizable_turns": len(loc), "n_span_anchored_turns": len(span),
           "n_multi_candidate_turns": len(multi), "n_requested_turns": len(withR),
           "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "universe_sha256": h([(r["dialogue_id"], r["turn"], r["service"]) for r in recs]),
           "split_sha256": {s: h([(r["dialogue_id"], r["turn"], r["service"]) for r in recs if r["split"] == s]) for s in by},
           "rebind_sha256": h([(r["dialogue_id"], r["turn"], r["service"]) for r in reb]),
           "mention_sha256": h([(r["dialogue_id"], r["turn"], r["service"]) for r in span]),
           "services": services[:30], "n_services_total": len(services)}
    json.dump(recs, open(SGD / "sgd_v1_records.json", "w"))
    json.dump(man, open(OUT / "SGD_V1_FREEZE.json", "w"), indent=1)
    for k, v in man.items():
        if k not in ("services", "split_sha256"): print(f"  {k}: {v}")
    print("  split hashes:", {k: v[:12] for k, v in man["split_sha256"].items()})
    print("SGD_BUILD_DONE")
