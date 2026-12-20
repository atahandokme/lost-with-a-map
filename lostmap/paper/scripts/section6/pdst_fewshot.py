#!/usr/bin/env python
"""Few-shot Prompted DST: retrieved in-context exemplars prepended to the EXISTING prompt.

This is NOT IC-DST. It adopts only the retrieval-based exemplar idea of Hu et al. (2022) and
holds everything else in our Prompted DST arm fixed:

  - the state prompt is byte-identical to the zero-shot arm (examples go ON TOP of it)
  - the target stays the FULL current state as JSON, not IC-DST's SQL state CHANGE
  - the test turn still sees the same 64-line dialogue window
  - no previous-state conditioning, so the arm stays memoryless per turn like Base / PDST / T5

k = 0 reproduces the existing Prompted DST arm exactly, which is why it costs nothing to report.

Design decision, stated: exemplars are retrieved among pool turns whose executable state covers
the SAME single domain as the test turn's parsed domain, so every exemplar's JSON uses exactly
the allowed keys the model is being asked for. Cross-domain exemplars would show keys outside
the current allowed set and make the demonstration inconsistent with the instruction.
"""
import json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("LIG_QUERY_PROMPT", "v2")
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "scripts/section6")); sys.path.insert(0, str(R / "scripts/breakpoint"))
import bp_common as C
from icdst_embed_pool import input_to_string

PP = C.PP
POOL = R / "results/section6/icdst"
EMB = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data")) + "/section6/icdst"))
EXEC_DOMS = ["hotel", "restaurant", "attraction"]


class FewShotRetriever:
    """Pretrained-SBERT nearest-neighbour retrieval over the MultiWOZ TRAIN pool."""

    def __init__(self, tag="all_mpnet_base_v2", split="train", device="cuda"):
        self.items = json.load(open(POOL / f"ICDST_POOL_{split}.json"))["items"]
        self.E = np.load(EMB / tag / f"{split}_emb.npy")
        # keep only turns whose executable state covers exactly one domain, and tag it
        doms, keep = [], []
        for i, it in enumerate(self.items):
            ds = {k.split("-")[0] for k in it["slot_values"]}
            ds = {d for d in ds if d in EXEC_DOMS}
            if len(ds) == 1 and it["slot_values"]:
                keep.append(i); doms.append(next(iter(ds)))
        self.keep = np.array(keep, dtype=np.int64)
        self.doms = np.array(doms)
        self.Ek = self.E[self.keep]
        self.by_dom = {d: np.where(self.doms == d)[0] for d in EXEC_DOMS}
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)
        self.provenance = {"tag": tag, "split": split, "pool_items": len(self.items),
                           "single_domain_items": int(len(self.keep)),
                           "by_domain": {d: int(len(v)) for d, v in self.by_dom.items()}}

    def query_vec(self, sys_utt, usr_utt, context_state=None):
        key = input_to_string(context_state or {}, sys_utt, usr_utt)
        return self.model.encode([key], convert_to_numpy=True, normalize_embeddings=True)[0]

    def topk(self, qv, dom, k=10):
        idx = self.by_dom.get(dom)
        if idx is None or len(idx) == 0:
            return []
        sims = self.Ek[idx] @ qv
        top = idx[np.argsort(-sims)[:k]]
        return [self.items[int(self.keep[t])] for t in top]


def state_json(item, dom):
    """The exemplar target: the full executable state for `dom`, in the arm's output format."""
    order = [s for s in PP.CONSTRAIN.get(dom, ()) if s in C.SLOTS]
    fields = {}
    for k, v in item["slot_values"].items():
        d, _, s = k.partition("-")
        if d == dom and s in order:
            fields[s] = v
    return json.dumps({s: fields[s] for s in order if s in fields}, ensure_ascii=False)


def exemplar_block(examples, dom):
    """Compact demonstrations, in the same input -> output shape as the test turn."""
    out = []
    for n, ex in enumerate(examples):
        lines = [f"Example {n+1}"]
        if ex["sys_utt"]:
            lines.append(f"System: {ex['sys_utt']}")
        lines.append(f"User: {ex['usr_utt']}")
        lines.append(state_json(ex, dom))
        out.append("\n".join(lines))
    return "\n\n".join(out) + "\n\n" if out else ""
