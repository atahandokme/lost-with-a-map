#!/usr/bin/env python
"""Stage 5B: replay the FROZEN natural prefixes through five mask arms.

No dialogue is regenerated. Every arm acts on the exact natural history that actually occurred in Stage 5A,
so the twin-style confound of arms drifting into different trajectories cannot arise.

The intervention primitive is Phase 4's `p4_mask.MaskedLM`, imported unchanged; its sha256 is asserted against
the value Stage 5A recorded, so the replay provably uses the same kernel path as the BASE it is compared to.

ARMS
  BASE            empty column set, same code path  (must reproduce the Stage 5A query exactly)
  STALE_MASK      blind the superseded value's source span
  CURRENT_MASK    blind the actively binding value's source span
  UNRELATED_MASK  blind a different-slot value mention, matched on role
  RANDOM_MASK     blind a non-value word, matched on token length then historical distance

PRIMARY population  strict stale substitution: BASE emitted the superseded value AND was not correct.
SECONDARY population (prespecified, held separate) conjunction: BASE emitted BOTH old and new.

usage: p5_replay.py --model llama8b --arm STALE_MASK --shard 0 --nshard 2
"""
import argparse, collections, hashlib, json, glob, sys, time
from pathlib import Path
import importlib.util as iu

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]


def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m
    s.loader.exec_module(m); return m


SI = _L("storeI", R / "scripts" / "v2_store_e2e.py")
MM = _L("p4mask", R / "scripts" / "phase4" / "p4_mask.py")
E7, NT, PP, CN = SI.E7, SI.NT, SI.PP, SI.CN
DISC = R / "results" / "phase5" / "discovery"
OUT = R / "results" / "phase5" / "replay"
ARMS = ["BASE", "STALE_MASK", "CURRENT_MASK", "UNRELATED_MASK", "RANDOM_MASK"]


def load_events(model):
    """The frozen eligible set: both rungs, sorted by event_id so the ordering is reproducible."""
    ev = []
    for pat in (f"p5disc_{model}_n3000_shard*of*.json", f"p5disc_{model}_n6000_s3000_shard*of*.json"):
        for f in sorted(glob.glob(str(DISC / pat))):
            for g in json.load(open(f))["goals"]:
                ev += g["events"]
    ev.sort(key=lambda e: e["event_id"])
    h = hashlib.sha256(json.dumps([e["event_id"] for e in ev]).encode()).hexdigest()
    return ev, h


def resolve(arm, e):
    if arm == "BASE":
        return [], "none"
    if arm == "STALE_MASK":
        return e["stale_tok"], "stale"
    if arm == "CURRENT_MASK":
        return e["current_tok"], "current"
    if arm == "UNRELATED_MASK":
        u = e.get("unrelated")
        return (u["tok"], "unrelated") if u else (None, "unresolved")
    if arm == "RANDOM_MASK":
        r = e.get("random")
        return (r["tok"], "random") if r else (None, "unresolved")
    raise SystemExit(f"unknown arm {arm}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    out_f = OUT / f"p5rep_{a.model}_{a.arm}_shard{a.shard}of{a.nshard}.json"
    if out_f.exists() and not a.overwrite:
        raise SystemExit(f"REFUSING_OVERWRITE {out_f}")

    events, ehash = load_events(a.model)
    mine = events[a.shard::a.nshard]
    print(f"  frozen event set {len(events)} hash {ehash[:16]}, shard {a.shard}/{a.nshard} -> {len(mine)}",
          flush=True)

    # the intervention primitive must be byte-identical to the one Stage 5A ran BASE under
    mask_sha = hashlib.sha256((R / "scripts" / "phase4" / "p4_mask.py").read_bytes()).hexdigest()
    d0 = json.load(open(sorted(glob.glob(str(DISC / f"p5disc_{a.model}_n3000_shard*of*.json")))[0]))
    assert mask_sha == d0["meta"]["mask_sha256"], "p4_mask.py changed since discovery; refusing to replay"
    print(f"  mask primitive sha256 {mask_sha[:16]} matches discovery", flush=True)

    import belief_models as BM
    B = BM.load(a.model)
    B.sys_prompt = B.sys_prompt + E7.FORMAT + E7.ANSWER
    MK = MM.MaskedLM(B)
    db = PP.load_db()
    print(f"  model {a.model} loaded, arm {a.arm}", flush=True)

    rows, t0 = [], time.time()
    span_ok = base_match = base_n = 0
    for n, e in enumerate(mine):
        dom, slot = e["domain"], e["slot"]
        vold, vnew, gold = e["v_old"], e["v_new"], e["gold"]
        ids, off, c_off, H = MK.prepare(e["ctx_text"], e["query_step_char"])

        # integrity: the token spans must reproduce exactly what discovery localized
        st = MK.span_of(off, c_off, tuple(e["stale_span"]))
        cu = MK.span_of(off, c_off, tuple(e["current_span"]))
        ok = (st == e["stale_tok"] and cu == e["current_tok"] and H == e["H"])
        span_ok += int(ok)

        cols, kind = resolve(a.arm, e)
        if cols is None:
            rows.append({"event_id": e["event_id"], "eligible": 0, "reason": "control span unresolved"})
            continue

        qtxt, cap, _lg, lens = MK.generate(ids, H, cols, max_new=E7.QUERY_TOKENS)
        qdom, qraw = CN.parse_query_v2(qtxt)
        got = qraw.get(slot)
        use = {k: v for k, v in qraw.items() if k in PP.CONSTRAIN.get(dom, ())}
        names = {(h.get("name") or "").lower() for h in PP.query(db, dom, use)} if qdom == dom else set()
        gnames = {(h.get("name") or "").lower() for h in PP.query(db, dom, gold)}
        others = {k: v for k, v in gold.items() if k != slot}
        preserved = (all(use.get(k) and NT.says(use[k], v) for k, v in others.items())
                     if others else None)

        # current-vs-stale log-probability margin, same blinding in force
        forced = f"\ndomain: {dom}; {slot}:"
        base_ids = B.encode(e["ctx_text"], forced)[0]
        lp = {}
        for lab, val in (("current", vnew), ("stale", vold)):
            full = B.encode(e["ctx_text"], forced + " " + val)[0]
            nb = base_ids.shape[1]
            if full[0, :nb].tolist() != base_ids[0].tolist():
                lp[lab] = None; continue
            cont = full[0, nb:].tolist()
            lp[lab] = MK.score_continuation(base_ids, H, cols, cont) if cont else None

        tc = int(bool(got) and NT.says(got, vnew))
        se = int(bool(got) and NT.says(got, vold))
        if a.arm == "BASE":
            base_n += 1
            base_match += int(qtxt == e["base_query_text"])
        rows.append({
            "event_id": e["event_id"], "eligible": 1, "domain": dom, "slot": slot,
            "v_old": vold, "v_new": vnew, "gold": gold,
            "mask_kind": kind, "n_mask_cols": len(cols), "span_reproduced": int(ok),
            "query_text": qtxt, "qdom": qdom, "qraw": dict(qraw), "emitted": got,
            "target_correct": tc, "stale_emitted": se,
            "strict_stale": int(se and not tc), "conjunction": int(se and tc),
            "slot_omitted": int(slot not in qraw),
            "other_preserved": (int(preserved) if preserved is not None else None),
            "parse_ok": int(bool(qraw) and qdom is not None), "domain_ok": int(qdom == dom),
            "db_equiv": int(bool(names) and names == gnames),
            "lp_current": lp.get("current"), "lp_stale": lp.get("stale"),
            "lp_margin": (lp["current"] - lp["stale"]) if (lp.get("current") is not None
                                                           and lp.get("stale") is not None) else None,
            # BASE stratum labels carried through so the analysis never re-derives them
            "base_strict_stale": int(e["base_stale_emitted"] and not e["base_target_correct"]),
            "base_conjunction": int(e["base_stale_emitted"] and e["base_target_correct"]),
            "base_target_correct": e["base_target_correct"],
            "base_slot_omitted": e["base_slot_omitted"],
            "base_emitted": e["base_emitted"],
        })
        if (n + 1) % 50 == 0:
            print(f"  {n+1}/{len(mine)} events, {(time.time()-t0)/60:.1f} min", flush=True)

    meta = {"experiment": "P5 Stage 5B frozen-prefix mask replay",
            "model": a.model, "arm": a.arm, "shard": a.shard, "nshard": a.nshard,
            "n_events": len(rows), "frozen_event_hash": ehash,
            "span_reproduced": span_ok, "span_reproduced_rate": span_ok / max(1, len(mine)),
            "base_query_identical_to_5A": (base_match, base_n),
            "mask_sha256": mask_sha,
            "replay_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "canonicalizer_sha256": hashlib.sha256((R / "scripts" / "v2_canon.py").read_bytes()).hexdigest(),
            "primary_population": "strict stale substitution (base_strict_stale)",
            "secondary_population": "conjunction (base_conjunction)",
            "wall_minutes": (time.time() - t0) / 60}
    tmp = out_f.with_suffix(".tmp")
    json.dump({"meta": meta, "events": rows}, open(tmp, "w"), indent=1)
    tmp.rename(out_f)
    print(f"P5REP_WROTE {out_f}")
    print(f"P5REP_DONE {a.model} {a.arm} shard{a.shard}of{a.nshard} n={len(rows)} "
          f"spans_ok={span_ok}/{len(mine)} base_identical={base_match}/{base_n}")


if __name__ == "__main__":
    main()
