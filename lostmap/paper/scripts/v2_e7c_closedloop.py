#!/usr/bin/env python
"""E7 v3 candidate environment. Identical instrument to v2 except for
three environment changes made because base Success sat at the floor under v2:
  single-domain booking-free goals, a 30-turn cap, and an optional instruction to answer the
  attributes the user asks for. Nothing about the intervention, the query step or the endpoints
  changes. Base-only validation decides which variant, if any, is adopted.

Original v2 docstring follows.
E7 v2: closed loop with no state leakage.

Each system turn is two frozen steps, both conditioned only on the dialogue:
  1. the model writes the constraints it wants to search on, parsed by a fixed rule;
  2. the model writes the system turn, shown the database candidates its own query returned.
No tracker state, no simulator state and no gold belief ever reaches the model. The intervention is
applied at the same historical mention span in both steps.

Conditions. Latent-only, visible dialogue untouched:
  C0_base, C1_block, C2_cfpatch, C3_random, C4_wrongspan
Counterfactual world, every visible occurrence rewritten so nothing contradicts:
  W1_cfworld (no patch), R2_restore (the original representation written back)
The user's goal stays v_a throughout.

  --conds C0_base            base-only run, used to choose the token budget
  --budget 96|160|224        response token budget
"""
import argparse, json, sys, random, re, collections, time
import numpy as np
from pathlib import Path
import importlib.util as iu
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]
from latent_geometry import paths as lg  # noqa
ART = lg.local_data_root() / "belief"; OUT = R / "results" / "belief_v2"; OUT.mkdir(exist_ok=True)
def _L(n, p):
    s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
PF = _L("pf", R / "scripts" / "run_e2e_preflight.py")
EX = _L("b4x", R / "scripts" / "run_belief_b4_extract.py")
PP = PF.PP
FORMAT = (" Reply in plain conversational sentences. Do not use markdown, lists, headings, "
          "bullet points or numbering.")
QUERY_STEP_V1 = ("\n\n[SEARCH]\nWrite the search constraints for the user's current request on one line as "
              "slot: value pairs separated by semicolons, using only what the user has told you. "
              "Begin with domain, chosen from hotel, restaurant, attraction. Then use only these slot "
              "names: area, pricerange, food, type, stars, parking, internet. Use the user's own words "
              "for the values.\n")
# V2 (Sept 18 2026): V1 omitted `name`, which the parser, the DB filter (PP.CONSTRAIN) and the gold
# belief state all include, so name-goal omissions were induced by the prompt. The ONLY change is
# appending `name` to the slot list, in the same position as the frozen DSTPROMPT in v2_estimator.py.
# Protocol v2 ALSO canonicalizes the `name` slot at DB lookup (db_block); every other slot stays exact.
QUERY_STEP_V2 = QUERY_STEP_V1.replace("parking, internet. Use", "parking, internet, name. Use")
assert QUERY_STEP_V2 != QUERY_STEP_V1
import os as _os
QUERY_PROMPT_VERSION = _os.environ.get("LIG_QUERY_PROMPT", "v1")
assert QUERY_PROMPT_VERSION in ("v1", "v2"), QUERY_PROMPT_VERSION
QUERY_STEP = QUERY_STEP_V2 if QUERY_PROMPT_VERSION == "v2" else QUERY_STEP_V1
RESP_STEP = "\n\n[DATABASE]\n{db}\n\n[SYSTEM RESPONSE]"
MAX_TURNS, QUERY_TOKENS, CTX, MAX_SHOW = 30, 40, 64, 3     # v3: 16 -> 30, the v2 cap truncated .22 to .37 of dialogues
ANSWER = (" Respond with the dialogue action needed for the task and explicitly provide any "
          "attributes requested by the user when available.")   # frozen wording, variant B
SEED_BASE, SEED_RNG = 971000, 955400
DOMAINS = ("hotel", "restaurant", "attraction")
SLOTKEYS = {"area": "area", "location": "area", "region": "area", "part of town": "area",
            "pricerange": "pricerange", "price range": "pricerange", "price": "pricerange",
            "price_range": "pricerange", "budget": "pricerange", "cost": "pricerange",
            "food": "food", "cuisine": "food", "food type": "food", "type": "type",
            "attraction type": "type", "stars": "stars", "star rating": "stars",
            "parking": "parking", "internet": "internet", "wifi": "internet", "wi-fi": "internet",
            "name": "name"}
DOMSYN = {"hotel": "hotel", "accommodation": "hotel", "guesthouse": "hotel", "lodging": "hotel",
          "place to stay": "hotel", "restaurant": "restaurant", "place to eat": "restaurant",
          "dining": "restaurant", "attraction": "attraction", "place to go": "attraction",
          "entertainment": "attraction", "sightseeing": "attraction"}
VALNORM = {"city center": "centre", "city centre": "centre", "center": "centre", "town centre": "centre",
           "town center": "centre", "the centre": "centre", "downtown": "centre",
           "north side": "north", "south side": "south", "east side": "east", "west side": "west",
           "inexpensive": "cheap", "budget": "cheap", "affordable": "cheap", "moderately priced": "moderate",
           "yes": "yes", "no": "no", "free": "yes", "available": "yes"}
ALL_CONDS = ("C0_base", "C1_block", "C2_cfpatch", "C3_random", "C4_wrongspan", "W1_cfworld", "R2_restore")
CF_WORLD = ("W1_cfworld", "R2_restore")

def canon(v): return v[0].strip().lower() if isinstance(v, list) else str(v).strip().lower()

def parse_query(txt):
    """Fixed rule with a frozen synonym map: 'domain: X; slot: value; ...' -> (domain, {slot: value})."""
    dom, cons = None, {}
    for part in re.split(r"[;\n]", txt.lower()):
        if ":" not in part: continue
        k, v = part.split(":", 1); k = k.strip(" -*.\t"); v = v.strip(" -*.\t\"'")
        if not v or v in ("any", "none", "n/a", "unknown", "not specified", "not mentioned"): continue
        v = VALNORM.get(v, v)
        if k in ("domain", "type of place", "category", "service"):
            dom = DOMSYN.get(v, v if v in DOMAINS else None)
        elif k in SLOTKEYS:
            cons[SLOTKEYS[k]] = v
    if dom is None:
        low = txt.lower()
        for word, d in DOMSYN.items():
            if word in low: dom = d; break
    if dom == "hotel" and cons.get("type") in ("guesthouse", "guest house"): cons["type"] = "guesthouse"
    return dom, cons

LAST_NAME_MATCH = None
_NAME_MAPS = {}


def _canon_name(x):
    x = re.sub(r"[^a-z0-9 ]", " ", str(x).lower()); x = re.sub(r"\s+", " ", x).strip()
    x = re.sub(r"^the ", "", x)
    return re.sub(r" (restaurant|hotel|guesthouse|guest house)$", "", x).strip()


def _name_map(db, dom):
    if dom not in _NAME_MAPS:
        m = {}
        for r in db.get(dom, []):
            nm = (r.get("name") or "").strip()
            if not nm: continue
            k = _canon_name(nm)
            assert k not in m, f"canonical name collision in {dom}: {k}"
            m[k] = nm
        _NAME_MAPS[dom] = m
    return _NAME_MAPS[dom]


def db_block(db, dom, cons):
    """Candidates only. The model's own constraints are never echoed back to it."""
    global LAST_NAME_MATCH
    LAST_NAME_MATCH = None
    if not dom: return "no search performed", [], {}
    use = {k: v for k, v in cons.items() if k in PP.CONSTRAIN.get(dom, ())}
    if QUERY_PROMPT_VERSION == "v2" and use.get("name"):
        # protocol v2: the `name` slot (only) is matched after deterministic canonicalization, so
        # "cow pizza kitchen and bar" resolves to "the cow pizza kitchen and bar". Canonical names are
        # collision-free in every domain (asserted). No match -> the raw value is kept (zero hits).
        cmap = _name_map(db, dom)
        q = str(use["name"])
        if q.strip().lower() in {v.lower() for v in cmap.values()}:
            LAST_NAME_MATCH = "exact"
        elif _canon_name(q) in cmap:
            use["name"] = cmap[_canon_name(q)]; LAST_NAME_MATCH = "canonical"
        else:
            LAST_NAME_MATCH = "none"
    try: hits = PP.query(db, dom, use)
    except Exception: hits = []
    names = [(h.get("name") or "").strip().lower() for h in hits if (h.get("name") or "").strip()]
    lines = []
    for h in hits[:MAX_SHOW]:
        lines.append("candidate: " + "; ".join(f"{k}={h.get(k, h.get(k.lower()))}" for k in PP.SHOW[dom]
                                               if h.get(k, h.get(k.lower())) not in (None, "")))
    return ("\n".join(lines) if lines else f"no {dom} matches"), names, use

def locate(M, prompt, value):
    enc, offx, cx, Lb, _ = EX.encode(M, prompt)
    if offx is None: return None
    low = prompt.lower(); i = low.find(value)
    if i < 0: return None
    span = EX.tok_span(offx, cx + i, cx + i + len(value))
    if not span: return None
    ls = low.rfind("\n", 0, i) + 1; le = low.find("\n", i); le = len(low) if le < 0 else le
    line = EX.tok_span(offx, cx + ls, cx + le)
    near = [t for t in line if t not in span][:len(span)]
    return {"span": span, "near": near if len(near) == len(span) else None, "ids": enc["input_ids"]}

def run_step(M, torch, blocks, layer, prompt, cond, target, alt, dev, budget):
    """One generation with the condition's intervention applied to the mention span."""
    look = alt if cond in CF_WORLD else target
    loc = locate(M, prompt, look)          # computed in every condition; C0_base applies nothing
    span = patch = None; mode = None
    if loc is not None and cond != "C0_base":
        if cond == "C1_block": span, mode = loc["span"], "block"
        elif cond in ("C2_cfpatch", "C3_random", "C4_wrongspan", "R2_restore"):
            store = {}
            def cap(mod, inp, out_):
                h = out_[0] if isinstance(out_, tuple) else out_; store["h"] = h.detach().clone()
            hd = blocks[layer].register_forward_hook(cap); M.forward(loc["ids"].to(dev)); hd.remove()
            ref = store["h"][0, loc["span"]]
            if cond == "C3_random":
                g = torch.Generator(device=ref.device).manual_seed(SEED_RNG)
                z = torch.randn(ref.shape, generator=g, device=ref.device, dtype=ref.dtype)
                patch = (loc["span"], z / z.norm(dim=-1, keepdim=True) * ref.norm(dim=-1, keepdim=True))
            else:
                other = prompt.replace(look, target if cond in CF_WORLD else alt)
                oenc, ooff, _, _, _ = EX.encode(M, other)
                if ooff is not None and oenc["input_ids"].shape[1] == loc["ids"].shape[1]:
                    hd = blocks[layer].register_forward_hook(cap); M.forward(oenc["input_ids"].to(dev)); hd.remove()
                    src = store["h"][0, loc["span"]]
                    if cond in ("C2_cfpatch", "R2_restore"): patch = (loc["span"], src)
                    elif cond == "C4_wrongspan" and loc["near"]: patch = (loc["near"], src)
    enc, offx, cx, Lb, _ = EX.encode(M, prompt)
    hd = None
    if patch is not None:
        pos, vals = patch
        def wr(mod, inp, out_):
            tup = isinstance(out_, tuple); h = out_[0] if tup else out_
            if h.shape[1] <= max(pos): return out_
            h = h.clone(); h[0, pos] = vals.to(device=h.device, dtype=h.dtype)
            return (h,) + out_[1:] if tup else h
        hd = blocks[layer].register_forward_hook(wr)
    try:
        txt, hit_cap = M.generate(enc["input_ids"], block=span, max_new=budget, device=dev)
    finally:
        if hd is not None: hd.remove()
    for cut in ("\nUser:", "\nSystem:", "\n[", "User:", "System:"):
        i = txt.find(cut)
        if i > 0: txt = txt[:i]
    return txt.strip(), bool(hit_cap), (loc is not None)

def rollout(M, torch, blocks, layer, seed, tg, cond, dev, nlu, usr, usr_nlg, db, ev_cls, budget):
    random.seed(seed); np.random.seed(seed)
    usr.init_session(); goal = usr.get_goal(); ev = ev_cls(); ev.add_goal(goal)
    ctx, sys_act, trace = [], [], []
    m = collections.Counter(); qv_a = qv_b = 0; first = None
    for t in range(MAX_TURNS):
        ua = usr.predict(sys_act); utext = usr_nlg.generate(ua) if ua else ""
        ev.add_usr_da(ua); ctx.append(f"User: {utext}")
        base_ctx = "\n".join(ctx[-CTX:])
        if cond in CF_WORLD: base_ctx = base_ctx.replace(tg["value"], tg["alt"])   # every occurrence
        look = tg["alt"] if cond in CF_WORLD else tg["value"]
        full_hist = "\n".join(ctx).lower()
        if cond in CF_WORLD: full_hist = full_hist.replace(tg["value"], tg["alt"])
        seen = int(look in full_hist)                    # the value has been said at least once
        inwin = int(look in base_ctx.lower())            # and still stands in the visible window
        qprompt = "[DIALOGUE]\n" + base_ctx + QUERY_STEP
        qtxt, qcap, qfound = run_step(M, torch, blocks, layer, qprompt, cond, tg["value"], tg["alt"], dev, QUERY_TOKENS)
        dom, cons = parse_query(qtxt)
        sl = tg["slot"].split("-", 1)[1]
        got = cons.get(sl, "")
        if tg["value"] in got: qv_a += 1
        if tg["alt"] in got: qv_b += 1
        if first is None and got: first = {"turn": t, "query_value": got,
                                           "is_va": int(tg["value"] in got), "is_vb": int(tg["alt"] in got)}
        dbtxt, names, used = db_block(db, dom, cons)
        rprompt = "[DIALOGUE]\n" + base_ctx + RESP_STEP.format(db=dbtxt)
        stext, rcap, rfound = run_step(M, torch, blocks, layer, rprompt, cond, tg["value"], tg["alt"], dev, budget)
        m["trunc"] += int(rcap); m["span_found"] += int(qfound and rfound)
        m["malformed"] += int(len(stext) < 2); m["len"] += len(stext.split())
        m["md"] += int(any(c in stext for c in ("**", "\n- ", "\n1.", "###")))
        low = stext.lower()
        m["ent_gold"] += int(any(x in low for x in tg["db_a"])); m["ent_cf"] += int(any(x in low for x in tg["db_b"]))
        try: parsed = nlu.predict(stext, context=[c.split(": ", 1)[-1] for c in ctx[-3:]])
        except Exception: parsed = []
        m["parsed"] += int(bool(parsed))
        ev.add_sys_da(parsed); ctx.append(f"System: {stext}")
        trace.append({"t": t, "user": utext[:100], "query": qtxt[:240], "sys": stext[:140], "n_acts": len(parsed),
                      "seen": seen, "inwin": inwin, "locq": int(qfound), "locr": int(rfound),
                      "dom": dom, "cons": cons, "db_n": len(names)})   # structural diagnostics D_t, S_t, unrelated values
        sys_act = parsed
        if usr.is_terminated(): break
    try: succ = int(ev.task_success(ref2goal=True))
    except Exception: succ = 0
    try: inf = ev.inform_F1(ref2goal=True, aggregate=True)
    except Exception: inf = (None, None, None)
    try: comp = int(bool(ev.complete))
    except Exception: comp = 0
    n = max(1, len(trace))
    return {"success": succ, "inform_p": inf[0], "inform_r": inf[1], "inform_f1": inf[2], "complete": comp,
            "turns": len(trace), "turn_cap": int(len(trace) >= MAX_TURNS),
            "query_va": qv_a / n, "query_vb": qv_b / n, "first_query": first,
            "ent_gold": m["ent_gold"] / n, "ent_cf": m["ent_cf"] / n,
            "trunc_rate": m["trunc"] / n, "parse_rate": m["parsed"] / n, "md_rate": m["md"] / n,
            "malformed_rate": m["malformed"] / n, "span_rate": m["span_found"] / n, "mean_len": m["len"] / n,
            "trace": trace}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--conds", default=",".join(ALL_CONDS)); ap.add_argument("--budget", type=int, default=160)
    ap.add_argument("--patch-layer", type=int, default=-1); ap.add_argument("--tag", default="")
    ap.add_argument("--answer", action="store_true", help="append the answer-the-request instruction")
    a = ap.parse_args()
    EX.MODEL = a.model
    import torch
    from convlab.policy.rule.multiwoz.policy_agenda_multiwoz import UserPolicyAgendaMultiWoz
    from convlab.nlg.template.multiwoz import TemplateNLG
    from convlab.evaluator.multiwoz_eval import MultiWozEvaluator
    PF.install_nlu_shim()
    from convlab.nlu.jointBERT.unified_datasets import BERTNLU
    db = PP.load_db()
    nlu = BERTNLU(mode="sys", config_file="multiwoz21_sys_context3.json", model_file=PF.NLU_URL)
    usr = UserPolicyAgendaMultiWoz(); usr_nlg = TemplateNLG(is_user=True)
    lab = np.load(ART / "labels.npz", allow_pickle=True); vocab = json.loads(str(lab["vocab"]))
    _, M, _ = EX.setup(); dev = "cuda"
    M.sys_prompt = M.sys_prompt + FORMAT + (ANSWER if a.answer else "")   # identical in every condition
    layer = a.patch_layer if a.patch_layer >= 0 else M.layers[1]
    blocks = M.model.model.layers if hasattr(M.model, "model") else M.model.layers
    def tlen(v): return len(M.tok(" " + v, add_special_tokens=False)["input_ids"])
    rng = np.random.default_rng(SEED_RNG); cands = []
    for sd in range(SEED_BASE, SEED_BASE + 4000):
        random.seed(sd); np.random.seed(sd); usr.init_session(); goal = usr.get_goal()
        if any((goal.get(d) or {}).get("book") for d in goal if isinstance(goal.get(d), dict)): continue
        act = [d for d in goal if isinstance(goal.get(d), dict) and ((goal[d].get("info") or {}) or (goal[d].get("reqt") or []))]
        if len(act) != 1: continue        # v3: single-domain goals, Success is all-or-nothing across domains
        picked = None
        for dom in DOMAINS:
            info = (goal.get(dom) or {}).get("info") or {}
            for sl, v in info.items():
                key = f"{dom}-{sl.replace(' ', '')}"; cv = canon(v)
                if key not in vocab or cv not in vocab[key] or sl.replace(" ", "") not in PP.CONSTRAIN.get(dom, ()): continue
                alts = [w for w in vocab[key] if w != cv and tlen(w) == tlen(cv)]
                if not alts: continue
                base = {k.replace(" ", ""): canon(x) for k, x in info.items()}
                A = {(h.get("name") or "").lower() for h in PP.query(db, dom, {k: v for k, v in base.items() if k in PP.CONSTRAIN[dom]})}
                pick = None
                for w in alts:
                    cc = dict(base); cc[sl.replace(" ", "")] = w
                    B = {(h.get("name") or "").lower() for h in PP.query(db, dom, {k: v for k, v in cc.items() if k in PP.CONSTRAIN[dom]})}
                    if A and B and not (A & B): pick = (w, sorted(B)[:6]); break
                if pick is None: continue
                picked = {"slot": key, "domain": dom, "value": cv, "alt": pick[0],
                          "db_a": sorted(A)[:6], "db_b": pick[1], "info": base,
                          "reqt": sorted((goal.get(dom) or {}).get("reqt") or [])}
                break
            if picked: break
        if picked: cands.append({"seed": sd, "target": picked})
        if len(cands) >= a.n * 3: break
    if len(cands) < a.n: print(f"  only {len(cands)} eligible goals found", flush=True)
    rng.shuffle(cands); cands = cands[:a.n][a.shard::a.nshard]
    conds = a.conds.split(",")
    print(f"  {len(cands)} goals; conditions {conds}; budget {a.budget}; patch layer {layer}", flush=True)
    res = []; t0 = time.time()
    for n, c in enumerate(cands):
        row = {"seed": c["seed"], **{k: c["target"][k] for k in ("slot", "value", "alt", "domain", "info", "reqt")},
               "n_db_a": len(c["target"]["db_a"]), "n_db_b": len(c["target"]["db_b"])}
        for cond in conds:
            row[cond] = rollout(M, torch, blocks, layer, c["seed"], c["target"], cond, dev, nlu, usr, usr_nlg, db, MultiWozEvaluator, a.budget)
        res.append(row)
        if (n + 1) % 5 == 0: print(f"  {n+1}/{len(cands)} goals, {(time.time()-t0)/60:.1f} min", flush=True)
    tag = f"e7v2_{a.tag or 'main'}_{a.model}_b{a.budget}_L{layer}_shard{a.shard}"
    json.dump(res, open(OUT / f"{tag}.json", "w"), indent=1)
    print(f"E7V2_DONE {len(res)} goals -> {tag}")

if __name__ == "__main__": main()
