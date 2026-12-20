#!/usr/bin/env python
"""SINGLE-ANCHOR variant (derived from cd_run.py; only the masked source spans differ).

  MASK_OLD blocks ONLY the original v_old mention (earliest literal mention in the dialogue, visible in the window);
  MASK_NEW blocks ONLY the v_new mention inside the tau = 0 user utterance. Every later restatement of either
  value (user or system) stays visible and unmasked. Controls are matched to the anchors and still avoid EVERY
  value mention. Output -> results/causal_dynamics_v1/anchor/.

Original docstring follows.
Section 4.3: turn-aligned causal dynamics of old and new value sources around an explicit update.

POPULATION. The frozen SGD-4 rebinding pool (SGD4_SHARED_V1, 812 events; Section 3.3), recorded SGD dialogues.
Every rebinding turn is a USER utterance where the annotated state switches (s, v_old) -> (s, v_new). tau = 0 is
that utterance; tau = k is the prefix ending k USER turns later (k < 0: earlier). A prefix is kept iff
  tau < 0 : gold state of s at the prefix == v_old and a v_old mention is visible;
  tau >= 0: gold state of s at the prefix == v_new (as SGD-4B scores +1/+2) and a v_old mention is visible.
Nothing about any model enters eligibility, so the population is identical across checkpoints.

CONTEXT AND SCORING (no MultiWOZ QUERY_STEP anywhere). History = SGD-4B's rendering ("User:/System:" lines, last
64 lines) + SGD-4B's frozen question ("what is the current value of <slot>? ... Answer:"), through the model's
own chat template (belief_models.Backend, default system prompt, as SGD-4B). Fixed-value score, teacher-forced:
    z(H) = log P(" v_old" | H) - log P(" v_new" | H)      (full continuation, same two named values at every tau)

INTERVENTION (the Section 4 blocking surface, E4 broad scope). For each masked span, attention logits from every
position after the span's end to the span's key positions are set to the dtype minimum, at every layer and
head, through the Backend's explicit 4D-mask forward. Sources = ALL literal mentions of the value in the visible
window (user or system lines), so restatements cannot route around the block; counts are logged.
  BASE          no block
  MASK_OLD      block every v_old mention            C_old(tau) = z_BASE - z_MASK_OLD   (>0: old source supports v_old)
  MASK_NEW      block every v_new mention (if any)   C_new(tau) = z_MASK_NEW - z_BASE   (>0: new source supports v_new)
  RAND_OLD/NEW  contiguous random spans, token-length matched one-to-one to the OLD/NEW mentions, from lines that
                contain neither value (frozen E4 random rule; seeded per event/tau/role)
  SAME_OLD/NEW  same-line spans excluding the mention, token-length matched (E4 same-turn rule)
  UNREL_OLD     another slot's value mention in the window (same service), closest token length (E5-style
                unrelated); matched to the OLD mentions only
Every control is reported on the same scale as its target: C_ctrl_old = z_BASE - z_ctrl, C_ctrl_new = z_ctrl - z_BASE.

usage: cd_run.py --model qwen7b --shard i --nshard k [--limit n]
"""
import argparse, hashlib, json, re, sys, time
from pathlib import Path
import numpy as np

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
SGD = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data")) + "/sgd"))
OUT = R / "results" / "causal_dynamics_v1"
CTX = 64
TAUS = (-3, -2, -1, 0, 1, 2, 3, 4)
SEED = 954800


def norm(v): return re.sub(r"\s+", " ", str(v).strip().lower())


def prompt_for(hist, service, slot):          # frozen SGD-4B question, byte-identical
    sl = slot.replace("_", " ")
    return (f"{hist}\n\n"
            f'Question: in the {service.split("_")[0].lower()} request above, what is the current '
            f'value of "{sl}"? Reply with the value only, or "none" if it has not been specified.\n'
            f"Answer:")


def gold_at(turns, u, service, slot):
    st = {}
    for tt in turns[:u + 1]:
        sv = (tt.get("state") or {}).get(service)
        if sv: st = sv
    return norm(st.get(slot) or "")


def mentions(lines, value):
    """Char spans (line_idx, start, end) of whole-word literal mentions of value in each visible line."""
    pat = re.compile(r"(?<![a-z0-9])" + re.escape(value) + r"(?![a-z0-9])")
    out = []
    for i, ln in enumerate(lines):
        body_off = ln.index(": ") + 2
        for m in pat.finditer(ln.lower()):
            if m.start() >= body_off:
                out.append((i, m.start(), m.end()))
    return out


def build(ev, raw):
    """Model-independent prefix table."""
    items, drop = [], {"overlap_values": 0}
    for e in ev:
        vo, vn = e["v_old"], e["v_new"]
        if vo in vn or vn in vo:
            drop["overlap_values"] += 1; continue
        turns = raw[e["dialogue_id"]]["turns"]
        for tau in TAUS:
            u = e["turn"] + 2 * tau
            if u < 0 or u >= len(turns) or turns[u]["speaker"] != "user": continue
            g = gold_at(turns, u, e["service"], e["slot"])
            if (tau < 0 and g != vo) or (tau >= 0 and g != vn): continue
            lines = [f"{t['speaker'].capitalize()}: {t['utterance']}" for t in turns[:u + 1]][-CTX:]
            mo_all, mn_all = mentions(lines, vo), mentions(lines, vn)
            if not mo_all: continue
            first = u + 1 - len(lines)                               # utt index of lines[0]
            orig = [s for s in mentions([f"{t['speaker'].capitalize()}: {t['utterance']}" for t in turns[:u + 1]], vo)]
            if not orig or orig[0][0] < first: continue              # original old mention scrolled out: drop
            mo = [(orig[0][0] - first, orig[0][1], orig[0][2])]
            upd = e["turn"] - first
            mn = [s for s in mn_all if s[0] == upd][:1] if 0 <= upd < len(lines) else []
            items.append({"event_id": e["event_id"], "dialogue_id": e["dialogue_id"], "service": e["service"],
                          "slot": e["slot"], "v_old": vo, "v_new": vn, "tau": tau, "u": u, "gold": g,
                          "stratum": "user_introduced" if e["new_anchor_turn"] == e["turn"] else "introduced_earlier",
                          "lines": lines, "m_old": mo, "m_new": mn, "m_old_all": mo_all, "m_new_all": mn_all})
    return items, drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--subdir", default=None, help="output folder under results/causal_dynamics_v1 (default: anchor, or anchor_smoke with --limit)")
    a = ap.parse_args()
    od = OUT / (a.subdir or ("anchor_smoke" if a.limit else "anchor")) / a.model; od.mkdir(parents=True, exist_ok=True)
    out_f = od / f"cda_{a.model}_shard{a.shard}of{a.nshard}.jsonl"
    if out_f.exists(): raise SystemExit(f"REFUSING_OVERWRITE {out_f}")
    ev = json.load(open(SGD / "sgd4_shared_v1.json"))
    raw = {d["dialogue_id"]: d for d in json.load(open(SGD / "data" / "dialogues.json"))}
    items, drop = build(ev, raw)
    uni = hashlib.sha256(json.dumps([(x["event_id"], x["tau"]) for x in items]).encode()).hexdigest()
    by_event = sorted({x["event_id"] for x in items})
    if a.limit: by_event = by_event[:a.limit]
    mine = set(by_event[a.shard::a.nshard])            # shard by EVENT so all taus of an event stay together
    items = [x for x in items if x["event_id"] in mine]

    import belief_models as BM, torch
    B = BM.load(a.model); dev = "cuda"
    mn_val = torch.finfo(B.dtype).min

    def tokspan(off, c_off, ls, span):
        li, s, e = span
        s0, e0 = c_off + ls[li] + s, c_off + ls[li] + e
        return [i for i, (x, y) in enumerate(off) if y > s0 and x < e0 and y > x]

    def score(ctx, value, blocks):
        ids, off, c_off, _Lb, _base = B.encode(ctx, " " + value)
        base_ids = B.encode(ctx)[0]; nb = base_ids.shape[1]
        if ids[0, :nb].tolist() != base_ids[0].tolist():
            # this tokenizer merges the value into the end of the prompt (never the case for the paper's eight
            # checkpoints, whose joint encoding keeps the prompt tokens): score the value tokenized on its own
            ids = torch.cat([base_ids, B._ids(" " + value)], 1)
        N = ids.shape[1]
        m, _ = B.causal_mask(N, device=dev)
        for cols in blocks:
            if cols:
                m[:, :, max(cols) + 1:, cols] = mn_val     # E4 broad scope: every later position
        with torch.no_grad():
            o = B.model(input_ids=ids.to(dev), attention_mask=m, position_ids=torch.arange(N, device=dev)[None],
                        use_cache=False)
        lp = torch.log_softmax(o.logits[0].float(), -1)
        return float(sum(lp[nb - 1 + j, ids[0, nb + j]] for j in range(N - nb)))

    fo = open(out_f.with_suffix(".tmp"), "w"); t0 = time.time()
    for n, x in enumerate(items):
        rng = np.random.default_rng(SEED + int(hashlib.sha256(f"{x['event_id']}|{x['tau']}".encode()).hexdigest()[:8], 16))
        ctx = prompt_for("\n".join(x["lines"]), x["service"], x["slot"])
        ids0, off, c_off, _L, _b = B.encode(ctx)
        ls, p = [], 0
        for ln in x["lines"]: ls.append(p); p += len(ln) + 1
        T = lambda sp: tokspan(off, c_off, ls, sp)
        blk = {"old": [T(s) for s in x["m_old"]], "new": [T(s) for s in x["m_new"]]}
        # verify each block covers its value text
        for role, v in (("old", x["v_old"]), ("new", x["v_new"])):
            for cols in blk[role]:
                assert v.split()[0][:3] in B.tok.decode(ids0[0, cols].tolist()).lower(), "span/token misalignment"
        used = {c for s in x["m_old_all"] + x["m_new_all"] for c in T(s)}      # EVERY value mention
        valtok = set(used)
        value_lines = {s[0] for s in x["m_old_all"] + x["m_new_all"]}
        free_lines = [i for i in range(len(x["lines"])) if i not in value_lines]
        # candidate token positions of each visible line body
        def line_toks(i):
            body = x["lines"][i].index(": ") + 2
            return T((i, body, len(x["lines"][i])))
        ctrl = {}
        for role in ("old", "new"):
            rnd, same = [], []
            for cols, sp in zip(blk[role], x["m_" + role]):
                k = len(cols)
                pool = [(i, j) for i in free_lines for tl in [line_toks(i)] for j in range(len(tl) - k + 1)
                        if not (set(tl[j:j + k]) & used)]
                if pool:
                    i, j = pool[rng.integers(len(pool))]; rnd.append(line_toks(i)[j:j + k])
                tl = [c for c in line_toks(sp[0]) if c not in valtok]
                runs = [tl[j:j + k] for j in range(len(tl) - k + 1) if tl[j + k - 1] - tl[j] == k - 1]
                if runs: same.append(runs[rng.integers(len(runs))])
            ctrl[f"RAND_{role.upper()}"] = rnd if len(rnd) == len(blk[role]) else None
            ctrl[f"SAME_{role.upper()}"] = same if len(same) == len(blk[role]) else None
        # unrelated: another slot's value mention of the same service in the window
        unrel = []
        acts_vals = set()
        turns = raw[x["dialogue_id"]]["turns"]
        for t in turns[:x["u"] + 1]:
            for kind in ("non-categorical", "categorical"):
                for act in (t.get("dialogue_acts") or {}).get(kind, []):
                    if act.get("domain") == x["service"] and act.get("slot") not in ("", x["slot"]) and act.get("value"):
                        v = norm(act["value"])
                        if v and v not in (x["v_old"], x["v_new"]) and x["v_old"] not in v and x["v_new"] not in v:
                            acts_vals.add(v)
        cand = [(abs(len(T(s)) - len(blk["old"][0])), T(s)) for v in sorted(acts_vals) for s in mentions(x["lines"], v)]
        cand = [c for c in cand if not (set(c[1]) & used)]
        if cand:
            cand.sort(key=lambda c: c[0]); unrel = [cand[0][1]]
        ctrl["UNREL_OLD"] = unrel or None
        conds = {"BASE": [], "MASK_OLD": blk["old"], "MASK_NEW": blk["new"] or None, **ctrl}
        rec = {k: x[k] for k in ("event_id", "dialogue_id", "service", "slot", "v_old", "v_new", "tau", "u",
                                 "gold", "stratum")}
        rec.update({"n_old_mentions": len(blk["old"]), "n_new_mentions": len(blk["new"]),
                    "n_ctx_tokens": int(ids0.shape[1]), "variant": "single_anchor",
                    "n_old_visible": len(x["m_old_all"]), "n_new_visible": len(x["m_new_all"]),
                    "old_text": [B.tok.decode(ids0[0, c].tolist()) for c in blk["old"]],
                    "new_text": [B.tok.decode(ids0[0, c].tolist()) for c in blk["new"]],
                    "ctrl_text": {k: ([B.tok.decode(ids0[0, c].tolist()) for c in v] if v else None) for k, v in ctrl.items()},
                    "z": {}})
        for name, blocks in conds.items():
            if blocks is None: rec["z"][name] = None; continue
            rec["z"][name] = score(ctx, x["v_old"], blocks) - score(ctx, x["v_new"], blocks)
        fo.write(json.dumps(rec) + "\n"); fo.flush()
        if (n + 1) % 25 == 0:
            print(f"  {n+1}/{len(items)} prefixes, {(time.time()-t0)/60:.1f} min", flush=True)
    fo.close()
    meta = {"model": a.model, "shard": a.shard, "nshard": a.nshard, "limit": a.limit, "n_prefixes": len(items),
            "universe_sha256": uni, "drops": drop, "taus": TAUS, "ctx_lines": CTX, "seed": SEED,
            "population": "SGD4_SHARED_V1",
            "prompt": "frozen SGD-4B question; belief_models.Backend default system prompt; NO MultiWOZ QUERY_STEP",
            "intervention": "E4 broad block: dtype-min on span keys for all later query rows, every layer/head",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (od / f"cda_{a.model}_shard{a.shard}of{a.nshard}.meta.json").write_text(json.dumps(meta, indent=1))
    out_f.with_suffix(".tmp").rename(out_f)
    print(f"CDA_DONE {a.model} shard{a.shard}of{a.nshard} prefixes={len(items)}")


if __name__ == "__main__":
    main()
