#!/usr/bin/env python
"""Section 5.3: frozen-prefix ORACLE DIAGNOSTIC interventions on natural v2 test500 failures (qwen7b, llama8b).

Every arm starts from the SAME stored history immediately before the SEARCH call of a v2 BASE test500 trajectory;
only that SEARCH decision is changed (no continuation). Oracle information defines the intervention target only
(gold missing slot / gold-unsupported slot / known conflicting value); it is never inserted as a value.

Families
  omex  OMISSION_ONLY events: NATIVE, FORCE_SLOT   (native query text + "; {slot}:" prefill, LM writes the value)
        EXTRA_ONLY    events: NATIVE, FORBID_SLOT  (native text kept up to the offending key; the key's first
                              token (+ synonyms) banned at that position only; LM continues; repeated <= 8x)
  src   OTHER_VALUE_ONLY / STALE_ONLY events: NATIVE, TARGET_SOURCE_SUPPRESS (-inf on every visible mention of the
        EMITTED wrong value, frozen P4 operator, SEARCH rows only), RANDOM_SOURCE_CONTROL (token-length-matched
        non-value spans), UNRELATED_SOURCE_CONTROL (mentions of another gold slot's value)
Profiles come from the frozen Section-5.2 per-event file results/breakpoint_v2/EVENTS_<model>.jsonl.
Spans: full-line coordinates, asserted to cover the value (no oracle_labels.locate / 6-char-bug path).
usage: LIG_QUERY_PROMPT=v2 s53_run.py --model qwen7b --family omex|src --shard i --nshard k [--pilot N]
"""
import argparse, glob, hashlib, json, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import bp_common as C
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import scorer as SC      # corrected query scorer (dontcare = no constraint)

OUTROOT = C.R / "results" / "section53"
SYN = {}
for k_, v_ in C.E7.SLOTKEYS.items(): SYN.setdefault(v_, set()).add(k_)


def execq(qdom, qraw, dom):
    return {k: C.NT.canon(str(v)) for k, v in (qraw or {}).items() if k in C.PP.CONSTRAIN.get(dom, ())} if qdom == dom else {}


def says(a, b): return a is not None and (a == b or C.NT.says(str(a), str(b)))


def score(text, dom, gold, db):
    qdom, qraw = C.CN.parse_query_v2(text)
    ex = execq(qdom, qraw, dom)
    _d, names, _u = C.E7.db_block(db, qdom, qraw)
    gnames = {(h.get("name") or "").lower() for h in C.PP.query(db, dom, SC.normalize(gold))}
    return {"text": text, "qdom": qdom, "exec": ex, "exact": SC.exact(qdom, ex, dom, gold),
            "db_equiv": int(bool(names) and set(names) == gnames), "db_names": sorted(names)}


QLINE = re.compile(r"(?i)(domain|restaurant|hotel|attraction|area|pricerange|price range|food|type|stars|parking|internet|name)\s*[:=;]")


def native_body(t):
    """Native query text up to the end of its LAST query line (drops trailing commentary such as 'Note: ...'),
    minus trailing '.', ';' and whitespace. The cut must not change the parsed query (asserted by the caller)."""
    lines = t.rstrip().split("\n")
    idx = max([i for i, ln in enumerate(lines) if QLINE.search(ln)], default=len(lines) - 1)
    return "\n".join(lines[:idx + 1]).rstrip().rstrip(".;").rstrip()


def key_pattern(slot):
    keys = sorted(SYN.get(slot, {slot}), key=len, reverse=True)
    return keys, re.compile(r"(^|;|\n)\s*(" + "|".join(re.escape(k) for k in keys) + r")\s*[:=]", re.I)


def body_off(line): return line.index(": ") + 2


def mentions(lines, value):
    pat = re.compile(r"(?<![a-z0-9])" + re.escape(value.lower()) + r"(?![a-z0-9])")
    return [(i, m.start(), m.end()) for i, ln in enumerate(lines) for m in pat.finditer(ln.lower()) if m.start() >= body_off(ln)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--family", required=True, choices=["omex", "src"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--pilot", type=int, default=0, help="per (phenotype, profile) cap; writes to pilot/")
    a = ap.parse_args()
    od = OUTROOT / ("pilot" if a.pilot else "full") / a.model; od.mkdir(parents=True, exist_ok=True)
    out_f = od / f"s53_{a.family}_shard{a.shard}of{a.nshard}.jsonl"
    if out_f.exists(): raise SystemExit(f"REFUSING_OVERWRITE {out_f}")
    EV = [json.loads(l) for l in open(C.R / "results/breakpoint_v2" / f"EVENTS_{a.model}.jsonl")]
    fam = ("OMISSION_ONLY", "EXTRA_ONLY") if a.family == "omex" else ("OTHER_VALUE_ONLY", "STALE_ONLY")
    EV = sorted([e for e in EV if e["phenotype"] in fam], key=lambda e: (e["seed"], e["t"], e["slot"]))
    if a.pilot:
        cap, cnt, sel = a.pilot, {}, []
        for e in EV:
            k = (e["phenotype"], e["profile"]); cnt[k] = cnt.get(k, 0) + 1
            if cnt[k] <= cap: sel.append(e)
        EV = sel
    EV = EV[a.shard::a.nshard]
    G = {g["seed"]: g for f in sorted(glob.glob(str(C.R / f"results/source_binding_v2/e2e/{a.model}/test500/BASE_a0_b0_shard*of8.json")))
         for g in json.load(open(f))["goals"]}
    M = C.Model(a.model); MK, B = M.MK, M.B; db = C.PP.load_db(); t = M.t
    rng = np.random.default_rng(954300 + a.shard)
    fo = open(out_f.with_suffix(".tmp"), "w"); gate = {"native_ok": 0, "native_mismatch": 0}; t0 = time.time()
    for n, e in enumerate(EV):
        g = G[e["seed"]]; tr = next(x for x in g["turns"] if x["t"] == e["t"]); dom = g["domain"]
        ctx = g["lines"][:2 * e["t"] + 1]; assert ctx[-1] == f"User: {tr['user']}"
        ptxt, qc = M.prompt(ctx); win = ctx[-C.E7.CTX:]
        ids, off, c_off, H = MK.prepare(ptxt, qc)
        MK.set_bias(0.0, [], 0.0, [])
        q0, _c, _l, _x = MK.generate(ids, H, [], max_new=C.E7.QUERY_TOKENS)
        if q0 != tr["query_text"]:
            gate["native_mismatch"] += 1; continue
        gate["native_ok"] += 1
        gold = tr["gold"]; slot = e["slot"]
        nat = score(q0, dom, gold, db)
        rec = {"model": a.model, "seed": e["seed"], "t": e["t"], "dom": dom, "slot": slot, "phenotype": e["phenotype"],
               "profile": e["profile"], "S_post": e["S_post"], "z_final": e["z_final"], "gold": gold,
               "oracle_intervention": True, "arms": {"NATIVE": nat}}
        if e["phenotype"] == "OMISSION_ONLY":
            nb_ = native_body(q0)
            assert C.CN.parse_query_v2(nb_) == C.CN.parse_query_v2(q0), "scaffold cut changed the native parse"
            _k, kp = key_pattern(slot)
            if re.search(r"(?i)(^|;|\n)\s*(" + "|".join(re.escape(k) for k in _k) + r")\s*[:=]$", nb_):
                scaf = nb_                                     # the model already opened this slot's key (empty)
            else:
                scaf = nb_ + f"; {slot}:"
            assert scaf.startswith(nb_) and scaf[len(nb_):] in ("", f"; {slot}:")    # nothing but the key is added
            sids = B.encode(ptxt, scaf)[0]
            cont, _c, _l, _x = MK.generate(sids, sids.shape[1], [], max_new=12)
            val = cont.split(";")[0].split("\n")[0].strip()
            r = score(scaf + " " + val, dom, gold, db); r.update({"forced_value": val, "scaffold": scaf})
            rec["arms"]["FORCE_SLOT"] = r
        elif e["phenotype"] == "EXTRA_ONLY":
            keys, pat = key_pattern(slot)
            text, tries, ok, start = q0, 0, False, 0
            P0 = None
            while tries < 8:                                     # re-ban wherever the key reappears (<= 8)
                m = pat.search(text, start)
                if not m: ok = True; break
                P = text[:m.start(2)].rstrip()                        # kept text up to the key, no trailing space
                if P0 is None: P0 = P; assert q0.startswith(P)
                pids = B.encode(ptxt, P)[0]
                banned = set()
                for k in keys:
                    for pre in (" ", ""):
                        for kk in (k, k.capitalize()):
                            full = B.encode(ptxt, P + pre + kk)[0][0].tolist()
                            if len(full) > pids.shape[1]: banned.add(full[pids.shape[1]])
                with t.no_grad():
                    lg = M.lm(input_ids=pids.to(M.dev), use_cache=False).logits[0, -1].float()
                lg[list(banned)] = -1e9
                t1 = int(lg.argmax())
                if t1 == B.tok.eos_token_id:
                    text = P.rstrip(";").rstrip(); tries += 1; start = len(text); continue
                nids = t.cat([pids, t.tensor([[t1]])], 1)
                cont, _c, _l, _x = MK.generate(nids, nids.shape[1], [], max_new=max(1, C.E7.QUERY_TOKENS - 8))
                text = P + B.tok.decode([t1]) + cont; tries += 1; start = len(P)
            if not ok and not pat.search(text): ok = True
            r = score(text, dom, gold, db); r.update({"forbid_ok": int(ok), "tries": tries, "kept_prefix": P0,
                                                     "banned_n": len(banned) if tries else 0})
            rec["arms"]["FORBID_SLOT"] = r
        else:
            wrong = e["emitted_vals"].get(slot)
            vis = mentions(win, wrong) if wrong else []
            ls, p_ = [], 0
            for ln in win: ls.append(p_); p_ += len(ln) + 1
            tok = lambda sp: [i for i, (x, y) in enumerate(off) if y > c_off + len(C.PRE) + ls[sp[0]] + sp[1]
                              and x < c_off + len(C.PRE) + ls[sp[0]] + sp[2] and y > x and i < H]
            rec["source"] = {"wrong_value": wrong, "n_mentions": len(vis),
                             "lines": [win[s[0]][:6] for s in vis]}
            if not vis:
                rec["arms"]["TARGET_SOURCE_SUPPRESS"] = {"no_source": 1}
            else:
                tgt = [tok(s) for s in vis]
                for cols, s in zip(tgt, vis):
                    assert wrong.split()[0][:3].lower() in B.tok.decode(ids[0, cols].tolist()).lower(), "span misalignment"
                allv = {str(v).lower() for v in gold.values()} | {wrong.lower()} | \
                       {str(v).lower() for vs in tr["prior_vals"].values() for v in vs}
                valtok = {c for cs in tgt for c in cs}
                for v in allv:
                    for s in mentions(win, v): valtok |= set(tok(s))
                def run(cols, name, meta):
                    q, _c, _l, _x = MK.generate(ids, H, sorted(set(cols)), max_new=C.E7.QUERY_TOKENS)
                    r = score(q, dom, gold, db); r.update(meta); rec["arms"][name] = r
                run([c for cs in tgt for c in cs], "TARGET_SOURCE_SUPPRESS",
                    {"n_cols": sum(map(len, tgt)), "span_text": [B.tok.decode(ids[0, c].tolist()) for c in tgt]})
                # random: contiguous non-value token runs of the same lengths, inside visible dialogue lines
                rnd, used = [], set(valtok)
                for cols in tgt:
                    k = len(cols); pool = []
                    for li in range(len(win)):
                        lt = tok((li, body_off(win[li]), len(win[li])))
                        pool += [lt[j:j + k] for j in range(len(lt) - k + 1)
                                 if lt[j + k - 1] - lt[j] == k - 1 and not (set(lt[j:j + k]) & used)]
                    if pool:
                        pick = pool[rng.integers(len(pool))]; rnd += pick; used |= set(pick)
                if rnd: run(rnd, "RANDOM_SOURCE_CONTROL", {"n_cols": len(rnd), "span_text": B.tok.decode(ids[0, rnd].tolist())})
                else: rec["arms"]["RANDOM_SOURCE_CONTROL"] = {"unresolved": 1}
                # unrelated: mentions of ANOTHER gold slot's value, most recent first, until the target's token count
                need = sum(map(len, tgt)); tset = {c for cs in tgt for c in cs}
                spans = sorted([sp for s2, v2 in gold.items() if s2 != slot and str(v2).lower() != wrong.lower()
                                for sp in mentions(win, str(v2))], key=lambda sp: (-sp[0], -sp[1]))
                un = []
                for sp in spans:
                    c_ = [c for c in tok(sp) if c not in tset and c not in un]
                    if c_ and len(un) < need: un += c_
                if un: run(un, "UNRELATED_SOURCE_CONTROL", {"n_cols": len(un), "span_text": B.tok.decode(ids[0, un].tolist())})
                else: rec["arms"]["UNRELATED_SOURCE_CONTROL"] = {"unresolved": 1}
        fo.write(json.dumps(rec) + "\n"); fo.flush()
        if (n + 1) % 20 == 0: print(f"  {n+1}/{len(EV)} events, {(time.time()-t0)/60:.1f} min, gate {gate}", flush=True)
    fo.close()
    (od / f"s53_{a.family}_shard{a.shard}of{a.nshard}.meta.json").write_text(json.dumps({
        "model": a.model, "family": a.family, "shard": a.shard, "nshard": a.nshard, "pilot": a.pilot, "n": len(EV),
        "gate": gate, "query_prompt_version": C.E7.QUERY_PROMPT_VERSION, "oracle_diagnostic_intervention": True,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=1))
    out_f.with_suffix(".tmp").rename(out_f)
    print(f"S53_DONE {a.model} {a.family} shard{a.shard}of{a.nshard} n={len(EV)} gate {gate}")


if __name__ == "__main__":
    main()
