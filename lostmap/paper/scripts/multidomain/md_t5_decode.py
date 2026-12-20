#!/usr/bin/env python
"""Multi-domain extension, T5-DST-MD step 3: decode the trained tracker on the test turns (model-independent).

  md_t5_decode.py [--tracker data/t5dst_md_model] [--limit N]

The epoch selected by the trainer (SELECTION.json, by validation joint goal accuracy; the paper's run selected epoch 4),
the input of md_t5_data.py, left truncation to 512 tokens, greedy, at most 64 target tokens, batches of 32. GPU if
available. Writes results/multidomain/t5dst_md_test.json (raw output per turn); refuses to overwrite.
"""
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import md_common as M
from md_t5_data import t5_input


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    ap = argparse.ArgumentParser(); ap.add_argument("--tracker", default=os.path.join(os.environ.get("LWAM_DATA", str(M.R / "data")), "t5dst_md_model"))
    ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    fn = M.OUT / ("t5dst_md_test.json" if not a.limit else f"t5dst_md_test_limit{a.limit}.json")
    if fn.exists(): raise SystemExit(f"{fn} exists; refusing to overwrite")
    ep = json.load(open(Path(a.tracker) / "SELECTION.json"))["selected_epoch"]; P = Path(a.tracker) / f"epoch{ep}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(P)); tok.truncation_side = "left"; T5 = AutoModelForSeq2SeqLM.from_pretrained(str(P)).to(dev).eval()
    D = M.manifest("test"); D = D[:a.limit] if a.limit else D; R = []; t0 = time.time()
    for i in range(0, len(D), 32):
        ch = D[i:i + 32]; e = tok([t5_input(x["context_text"]) for x in ch], max_length=512, truncation=True, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad(): o = T5.generate(**e, max_length=64, num_beams=1)
        R += [{"step_id": x["step_id"], "raw": tok.decode(y, skip_special_tokens=True).strip()} for x, y in zip(ch, o)]
    json.dump({"split": "test", "n": len(R), "epoch": ep, "tracker": str(a.tracker), "minutes": (time.time() - t0) / 60, "rows": R}, open(fn, "w"))
    print(f"MD_T5_DONE n={len(R)} epoch {ep}", flush=True)


if __name__ == "__main__":
    main()
