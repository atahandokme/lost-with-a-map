#!/usr/bin/env python
"""Text selectors, step 2a (GPU): frozen all-mpnet-base-v2 embeddings of the windows (the retriever of Prompted DST).

A window longer than the encoder's limit loses whole lines from the front until it fits; if the last line alone is too
long, its last tokens are kept. Mean-pooled, normalized embedding. Writes results/section6/text_selectors/enc_<set>.npy and
enc_meta.json for every texts_<set>.jsonl present; an existing embedding file is kept.
usage: text_encode.py [--sets train dev ...] [--limit N]
"""
import argparse, json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; OUT = R / "results/section6/text_selectors"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="*"); ap.add_argument("--limit", type=int, default=0, help="first N windows only (a partial file)")
    a = ap.parse_args()
    sets = a.sets or sorted(f.name[len("texts_"):-len(".jsonl")] for f in OUT.glob("texts_*.jsonl"))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda"); tok = enc.tokenizer; MAXL = enc.max_seq_length

    def fit(text):
        lines = text.split("\n"); n = [len(tok(l, add_special_tokens=False)["input_ids"]) for l in lines]; k = 0
        while k < len(lines) - 1 and sum(n[k:]) > MAXL - 2: k += 1
        t = "\n".join(lines[k:]); ids = tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) > MAXL - 2: return tok.decode(ids[-(MAXL - 2):]), 1, k
        return t, 0, k
    mf = OUT / "enc_meta.json"; meta = json.load(open(mf)) if mf.exists() else {"model": "sentence-transformers/all-mpnet-base-v2", "max_seq_length": MAXL}
    for s in sets:
        f = OUT / f"enc_{s}.npy"
        if f.exists(): print("kept", f.name); continue
        X = [json.loads(l) for l in open(OUT / f"texts_{s}.jsonl")]; X = X[:a.limit] if a.limit else X
        F = [fit(x["text"]) for x in X]
        E = enc.encode([x[0] for x in F], batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        np.save(f, E.astype(np.float32))
        if not a.limit:
            meta[s] = {"n": len(X), "token_truncated": int(sum(x[1] for x in F)), "lines_dropped_any": int(sum(x[2] > 0 for x in F))}
        print("enc", s, len(X), flush=True)
    mf.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
