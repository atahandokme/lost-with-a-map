#!/usr/bin/env python
"""Text selectors, step 2b (GPU): the slots T5-DST predicts for each window (the "T5 presence" selector).

Same tracker, input formatting and greedy decoding as the T5-DST arm of closed_loop.py. --t5 is the training directory
(its SELECTION.json names the epoch) or one epoch directory. Writes results/section6/text_selectors/t5_<set>.json for the
test_<model> and e11 windows present; an existing file is kept.
usage: t5_presence.py [--sets test_qwen7b e11] [--t5 data/t5dst_TURNMATCHED] [--limit N]   (--limit: first N windows; smoke runs)
"""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
sys.path.insert(0, str(Path(__file__).parents[1] / "breakpoint"))
import bp_common as C
R = C.R; OUT = R / "results/section6/text_selectors"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="*"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--t5", default=str(Path(os.environ.get("LWAM_DATA", str(R / "data"))) / "t5dst_TURNMATCHED"))
    a = ap.parse_args(); t5dir = Path(a.t5)
    if (t5dir / "SELECTION.json").exists(): t5dir = t5dir / f"epoch{json.load(open(t5dir / 'SELECTION.json'))['selected_epoch']}"
    sets = a.sets or sorted(f.name[len("texts_"):-len(".jsonl")] for f in OUT.glob("texts_*.jsonl") if f.name.startswith(("texts_test_", "texts_e11")))
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tok = AutoTokenizer.from_pretrained(t5dir); tok.truncation_side = "left"; t5 = AutoModelForSeq2SeqLM.from_pretrained(t5dir).to("cuda").eval()
    for s in sets:
        f = OUT / f"t5_{s}.json"
        if f.exists(): print("kept", f.name); continue
        X = [json.loads(l) for l in open(OUT / f"texts_{s}.jsonl")]; X = X[:a.limit] if a.limit else X; out = {}
        for x in X:
            seq = "\n".join(l.replace("User: ", "user: ", 1).replace("System: ", "system: ", 1) for l in x["text"].split("\n"))
            e = tok(seq, max_length=512, truncation=True, return_tensors="pt").to("cuda")
            with torch.no_grad(): o = t5.generate(**e, max_length=64, num_beams=1)
            raw = tok.decode(o[0], skip_special_tokens=True).strip(); st = {}
            if raw != "none":
                for seg in raw.split(" | "):
                    pd, pk = C.CN.parse_query_v2(seg)
                    if pd: st[pd] = pk or {}
            out[x["key"]] = {"raw": raw, "state": st}
        f.write_text(json.dumps(out)); print("t5", s, len(out), flush=True)


if __name__ == "__main__":
    main()
