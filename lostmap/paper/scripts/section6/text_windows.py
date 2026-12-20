#!/usr/bin/env python
"""Text selectors, step 1 (Section 6.3, Tables 31 to 33): the dialogue windows every text selector reads.

Window = the last 64 dialogue lines up to the decision, joined by newlines (exactly what the model sees).
  train, dev       the probe's own sites (breakpoint/bp_extract_recorded.load: 22,083 training and 2,441 development
                   sites from data/bs1_belief_state/steps.jsonl), labels = slot present in the reference state
  simdev_<model>   the simulator development turns the probe's Platt map was fitted on (data/breakpoint_v2/sim/<model>/
                   sim_dev_shard*.json), windows rebuilt from the Base LM development histories (calibration_histories)
  test_<model>     every search turn of the TEST1000 Base LM runs (closed_loop.py --arm base; --runs selects the
                   directory, results/section6/runs by default)
  e11              the human-authored turns (results/section6/realtext/REALTEXT_POPULATION.json)
Writes results/section6/text_selectors/texts_<set>.jsonl; an existing file is kept.
usage: text_windows.py --models qwen7b [llama8b ...] [--runs results/section6/runs]
"""
import argparse, glob, json, os, sys
from pathlib import Path
os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
sys.path.insert(0, str(Path(__file__).parents[1] / "breakpoint"))
import bp_common as C
import bp_extract_recorded as BR
R = C.R; OUT = R / "results/section6/text_selectors"; W = lambda lines: "\n".join(lines[-C.E7.CTX:])


def dump(name, rows):
    f = OUT / f"texts_{name}.jsonl"
    if f.exists(): print(name, "exists, kept"); return
    with open(f, "w") as fo:
        for r in rows: fo.write(json.dumps(r) + "\n")
    print(name, len(rows), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--runs", default="results/section6/runs")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        steps = BR.load(split); ids = [s["id"] for s in steps]; assert len(set(ids)) == len(ids)
        dump(split, [{"key": s["id"], "dialogue": s["dialogue"], "dom": s["dom"], "y": [int(x in s["cons"]) for x in C.SLOTS], "text": W(s["lines"])} for s in steps])
    for m in a.models:
        rows = [r for f in sorted(glob.glob(str(C.DATA / "sim" / m / "sim_dev_shard*of*.json"))) for r in json.load(open(f))["rows"]]
        G = {g["seed"]: g for f in glob.glob(str(R / f"results/source_binding_v2/e2e/{m}/dev/BASE_a0_b0_shard*of*.json")) for g in json.load(open(f))["goals"]}
        out = []
        for r in rows:
            g = G[r["seed"]]; ctx = []
            for tr in g["turns"]:
                ctx.append(f"User: {tr['user']}")
                if tr["t"] == r["t"]: break
                ctx.append(f"System: {tr['system']}")
            assert g["turns"][r["t"]]["query_text"] == r["query_text"]
            out.append({"key": f"{r['seed']}#{r['t']}", "seed": r["seed"], "t": r["t"], "dom": r["dom"], "gold": sorted(r["gold"]), "text": W(ctx)})
        dump(f"simdev_{m}", out)
        G = {g["seed"]: g for f in glob.glob(str(R / a.runs / m / "BASE" / "test1000_shard*.json")) for g in json.load(open(f))["goals"]}
        out = []
        for s in sorted(G):
            g = G[s]
            for tr in g["turns"]:
                if not tr.get("eval"): continue
                out.append({"key": f"{s}#{tr['t']}", "seed": s, "t": tr["t"], "domain": g["domain"], "text": W(g["lines"][:2 * tr["t"] + 1])})
        dump(f"test_{m}", out)
    P = json.load(open(R / "results/section6/realtext/REALTEXT_POPULATION.json"))
    dump("e11", [{"key": p["step_id"], "dialogue": p["dialogue"], "domain": p["domain"], "text": W(p["context_text"].split("\n"))} for p in P])


if __name__ == "__main__":
    main()
