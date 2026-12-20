#!/usr/bin/env python
"""IC-DST baseline, step 2: embed the selection pool with pretrained SBERT.

Uses IC-DST's exact retrieval key (retriever/code/embed_based_retriever.py):

    [CONTEXT] <dom slot>: <value>, ...  [SYS] <sys utt> [USER] <usr utt>

Needed by both branches: as the retriever itself for the off-the-shelf variant, and as the
hard-negative mining index for their fine-tuning recipe.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
OUT = R / "results/section6/icdst"
EMB = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data")) + "/section6/icdst"))
MODEL = "sentence-transformers/all-mpnet-base-v2"


def state_to_NL(sv):
    out = "[CONTEXT] "
    for k, v in sv.items():
        out += f"{' '.join(k.split('-'))}: {str(v).split('|')[0]}, "
    return out


def input_to_string(context_dict, sys_utt, usr_utt):
    h = state_to_NL(context_dict)
    if sys_utt == "none": sys_utt = ""
    if usr_utt == "none": usr_utt = ""
    return h + f" [SYS] {sys_utt} [USER] {usr_utt}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tag", default="all_mpnet_base_v2")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()

    blob = json.load(open(OUT / f"ICDST_POOL_{a.split}.json"))
    items = blob["items"]
    keys = [input_to_string(it["last_slot_values"], it["sys_utt"], it["usr_utt"]) for it in items]

    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(a.model, device="cuda")
    emb = m.encode(keys, batch_size=a.batch, show_progress_bar=True,
                   convert_to_numpy=True, normalize_embeddings=True)
    d = EMB / a.tag; d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{a.split}_emb.npy", emb.astype(np.float32))
    json.dump({"split": a.split, "model": a.model, "n": len(items), "dim": int(emb.shape[1]),
               "labels": [f"{it['ID']}_turn_{it['turn_id']}" for it in items]},
              open(d / f"{a.split}_index.json", "w"))
    print(f"  embedded {len(items)} pool items -> {emb.shape}  saved {d}")
    print(f"  example key: {keys[2][:150]}")


if __name__ == "__main__":
    main()
