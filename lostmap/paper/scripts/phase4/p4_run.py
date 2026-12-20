#!/usr/bin/env python
"""Phase-IV runner: one (model, arm, shard) cell of the stale-source causal experiment.

Both twins of every pair are run in this process under ONE arm, so the twin contrast is never split across
processes. No belief state is built or shown at any point; gold is used only to label binding status
offline and to score.

usage: p4_run.py --model qwen7b --arm TARGET_MASK --shard 0 --nshard 3
"""
import argparse, collections, hashlib, json, sys, time
from pathlib import Path
import importlib.util as iu

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]


def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m
    s.loader.exec_module(m); return m


TW = _L("p4twins", R / "scripts" / "phase4" / "p4_twins.py")
MM = _L("p4mask", R / "scripts" / "phase4" / "p4_mask.py")
AR = _L("p4arms", R / "scripts" / "phase4" / "p4_arms.py")
E7, NT, PP, CN = TW.E7, TW.NT, TW.PP, TW.CN
OUT = R / "results" / "phase4" / "stale_source"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=AR.ARMS)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=E7.QUERY_TOKENS)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    out_f = OUT / f"p4_{a.model}_{a.arm}_shard{a.shard}of{a.nshard}.json"
    if out_f.exists() and not a.overwrite:
        raise SystemExit(f"REFUSING_OVERWRITE {out_f}")

    pairs_all = TW.build_pairs()
    phash = TW.pool_hash(pairs_all)
    pairs = pairs_all[a.shard::a.nshard]
    print(f"  pool {len(pairs_all)} pairs, hash {phash[:16]}, shard {a.shard}/{a.nshard} -> {len(pairs)}",
          flush=True)

    import belief_models as BM
    B = BM.load(a.model)
    B.sys_prompt = B.sys_prompt + E7.FORMAT + E7.ANSWER
    MK = MM.MaskedLM(B)
    db = PP.load_db()
    print(f"  model {a.model} loaded, arm {a.arm}", flush=True)

    rows, t0 = [], time.time()
    for n, p in enumerate(pairs):
        dom, slot = p["domain"], p["slot"]
        rec = {"pair_id": p["pair_id"], "domain": dom, "slot": slot,
               "v1": p["v1"], "v2": p["v2"], "area": p["area"]}
        for twin in ("stale", "current"):
            ctx = p[twin]["context_text"]
            ids, off, c_off, H = MK.prepare(ctx, p[twin]["query_step_char"])
            cols, prov = AR.resolve(a.arm, p, twin, MK, off, c_off, H)
            if cols is None:
                rec[twin] = {"eligible": 0, "reason": "mask span unresolved"}
                continue
            binding, stale = p["binding_value"][twin], p["stale_value"][twin]
            gold = p["gold"][twin]

            qtxt, cap, first_logits, lens = MK.generate(ids, H, cols, max_new=a.max_new)
            qdom, qraw = CN.parse_query_v2(qtxt)
            got = qraw.get(slot)
            use = {k: v for k, v in qraw.items() if k in PP.CONSTRAIN.get(dom, ())}
            names = {(h.get("name") or "").lower() for h in PP.query(db, dom, use)} if qdom == dom else set()

            # current-vs-stale log-probability margin, same blinding in force
            forced = f"\ndomain: {dom}; area: {p['area']}; {slot}:"
            ids_b, off_b, c_off_b, H_b = MK.prepare(ctx, p[twin]["query_step_char"])
            base_ids = B.encode(ctx, forced)[0]
            lp = {}
            for lab, val in (("current", binding), ("stale", stale)):
                full_ids = B.encode(ctx, forced + " " + val)[0]
                nb = base_ids.shape[1]
                if full_ids[0, :nb].tolist() != base_ids[0].tolist():
                    lp[lab] = None
                    continue
                cont = full_ids[0, nb:].tolist()
                lp[lab] = MK.score_continuation(base_ids, H_b, cols, cont) if cont else None

            rec[twin] = {
                "eligible": 1, "mask": prov, "n_mask_cols": len(cols),
                "query_text": qtxt, "qdom": qdom, "qraw": dict(qraw), "hit_cap": int(cap),
                "cache_lengths_ok": int(lens == [ids.shape[1] + k for k in range(len(lens))]),
                "binding_value": binding, "stale_value": stale, "gold": gold,
                # primary endpoint
                "target_correct": int(bool(got) and NT.says(got, binding)),
                "target_correct_exact": int(got == binding),
                # secondary
                "stale_emitted": int(bool(got) and NT.says(got, stale)),
                "slot_omitted": int(slot not in qraw),
                "other_preserved": int(bool(qraw.get("area")) and NT.says(qraw["area"], p["area"])),
                "parse_ok": int(bool(qraw) and qdom is not None),
                "domain_ok": int(qdom == dom),
                "db_equiv": int(bool(names) and names == set(p["db_names"][twin])),
                "n_extra_slots": len([k for k in use if k not in gold]),
                "lp_current": lp.get("current"), "lp_stale": lp.get("stale"),
                "lp_margin": (lp["current"] - lp["stale"]) if (lp.get("current") is not None
                                                              and lp.get("stale") is not None) else None,
            }
        rows.append(rec)
        if (n + 1) % 10 == 0:
            print(f"  {n+1}/{len(pairs)} pairs, {(time.time()-t0)/60:.1f} min", flush=True)

    meta = {"experiment": "P4 stale-source binding-specific causal test",
            "model": a.model, "arm": a.arm, "shard": a.shard, "nshard": a.nshard,
            "n_pairs": len(rows), "pool_hash": phash, "pool_n": len(pairs_all),
            "max_new": a.max_new, "query_step_sha256": hashlib.sha256(E7.QUERY_STEP.encode()).hexdigest(),
            "belief_state_shown": False,
            "twins_sha256": _sha(R / "scripts" / "phase4" / "p4_twins.py"),
            "mask_sha256": _sha(R / "scripts" / "phase4" / "p4_mask.py"),
            "arms_sha256": _sha(R / "scripts" / "phase4" / "p4_arms.py"),
            "runner_sha256": _sha(__file__),
            "canonicalizer_sha256": _sha(R / "scripts" / "v2_canon.py"),
            "wall_minutes": (time.time() - t0) / 60}
    tmp = out_f.with_suffix(".tmp")
    json.dump({"meta": meta, "pairs": rows}, open(tmp, "w"), indent=1)
    tmp.rename(out_f)
    print(f"P4_WROTE {out_f}")
    print(f"P4_DONE {a.model} {a.arm} shard{a.shard}of{a.nshard} n={len(rows)}")


if __name__ == "__main__":
    main()
