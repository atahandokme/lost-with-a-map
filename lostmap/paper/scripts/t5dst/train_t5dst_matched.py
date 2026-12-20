#!/usr/bin/env python
"""CORPUS-MATCHED T5-DST trainer.

THE ONLY DIFFERENCE is that --data selects the training corpus. Serialization,
hyperparameters, seed, validation set and the validation-JGA selection rule are
unchanged. Used to train on the 5,932 dialogues SAC's readout can also use, so all
three trained arms draw from one shared dialogue corpus and each extracts its own
natural unit from it.
"""
#!/usr/bin/env python
"""SUPERVISED_DST_T5: T5-small full-state DST, supervised SFT on official MW2.2 train.

Independent of all D1 machinery: no structural probe, no HIST-BIND, no native query,
no Probe-State code, no thresholds, no intervention logic.

Checkpoint selection: MW2.2 validation JGA (primary). Slot P/R/F1, exact-parse rate and
loss are recorded per epoch but never used to select. Closed-loop outcomes are never used.
"""
import argparse, json, os, random, time, hashlib
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup

DATA = (__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data")) + "/t5dst_sft")   # overridden by --data
CANON = {"restaurant": ["food", "pricerange", "area", "name"],
         "hotel": ["type", "pricerange", "area", "parking", "internet", "stars", "name"],
         "attraction": ["type", "area", "name"]}


def load(split, limit=None):
    rows = [json.loads(l) for l in open(f"{DATA}/{split}.jsonl")]
    return rows[:limit] if limit else rows


def parse_target(s):
    """target string -> {domain: {slot: value}} (pure string parsing; no convlab import)"""
    out = {}
    if s.strip() == "none": return out
    for seg in s.split(" | "):
        parts = [p.strip() for p in seg.split(";")]
        if not parts or not parts[0].startswith("domain:"): continue
        d = parts[0].split(":", 1)[1].strip()
        if d not in CANON: continue
        kv = {}
        for p in parts[1:]:
            if ":" not in p: continue
            k, v = p.split(":", 1); k, v = k.strip(), v.strip()
            if k in CANON[d] and v: kv[k] = v
        out[d] = kv
    return out


class DS(Dataset):
    def __init__(self, rows, tok, msl, mtl):
        self.rows, self.tok, self.msl, self.mtl = rows, tok, msl, mtl
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        # truncation_side='left' keeps the most recent turns, matching closed-loop use
        x = self.tok(r["input"], max_length=self.msl, truncation=True)
        y = self.tok(text_target=r["target"], max_length=self.mtl, truncation=True)
        return {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"], "labels": y["input_ids"]}


def collate(b, pad):
    m = max(len(x["input_ids"]) for x in b); ml = max(len(x["labels"]) for x in b)
    ii = torch.full((len(b), m), pad, dtype=torch.long)
    am = torch.zeros((len(b), m), dtype=torch.long)
    lb = torch.full((len(b), ml), -100, dtype=torch.long)
    for i, x in enumerate(b):
        ii[i, :len(x["input_ids"])] = torch.tensor(x["input_ids"])
        am[i, :len(x["attention_mask"])] = torch.tensor(x["attention_mask"])
        lb[i, :len(x["labels"])] = torch.tensor(x["labels"])
    return {"input_ids": ii, "attention_mask": am, "labels": lb}


@torch.no_grad()
def evaluate(model, tok, rows, dev, msl, mtl, bs=64):
    model.eval()
    tp = fp = fn = 0; jga = 0; parse_ok = 0
    for i in range(0, len(rows), bs):
        ch = rows[i:i + bs]
        enc = tok([r["input"] for r in ch], max_length=msl, truncation=True,
                  padding=True, return_tensors="pt").to(dev)
        out = model.generate(**enc, max_length=mtl, num_beams=1)
        pred = tok.batch_decode(out, skip_special_tokens=True)
        for p, r in zip(pred, ch):
            P, G = parse_target(p), parse_target(r["target"])
            # exact parse rate: decoded string is a fixed point of our target grammar
            reser = " | ".join("domain: " + d + "".join(f"; {s}: {P[d][s]}" for s in CANON[d] if s in P[d])
                               for d in ["attraction", "hotel", "restaurant"] if P.get(d)) or "none"
            parse_ok += (reser == p.strip())
            jga += (P == G)
            ps = {(d, s, v) for d in P for s, v in P[d].items()}
            gs = {(d, s, v) for d in G for s, v in G[d].items()}
            tp += len(ps & gs); fp += len(ps - gs); fn += len(gs - ps)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return dict(JGA=jga / len(rows), slot_P=pr, slot_R=rc, slot_F1=f1,
                exact_parse_rate=parse_ok / len(rows), n=len(rows))


def main():
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=None, help="training corpus directory")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--msl", type=int, default=512)
    ap.add_argument("--mtl", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--limit_val", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overfit", action="store_true", help="evaluate on the TRAIN slice (capacity/serialization check only)")
    a = ap.parse_args()
    if a.data: DATA = a.data
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("t5-small")
    tok.truncation_side = "left"
    model = AutoModelForSeq2SeqLM.from_pretrained("t5-small").to(dev)
    tr = load("train", a.limit_train or None)
    va = tr if a.overfit else load("validation", a.limit_val or None)
    print(f"  train={len(tr)} val={len(va)} device={dev}", flush=True)
    dl = DataLoader(DS(tr, tok, a.msl, a.mtl), batch_size=a.bs, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id), num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    tot = len(dl) * a.epochs
    sch = get_linear_schedule_with_warmup(opt, int(.1 * tot), tot)
    os.makedirs(a.out, exist_ok=True)
    hist = []
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for st, b in enumerate(dl):
            b = {k: v.to(dev) for k, v in b.items()}
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            run += loss.item()
            if a.smoke and st % 5 == 0: print(f"    ep{ep} step{st} loss={run/(st+1):.4f}", flush=True)
        m = evaluate(model, tok, va, dev, a.msl, a.mtl)
        m.update(epoch=ep, train_loss=run / len(dl), minutes=(time.time() - t0) / 60)
        hist.append(m)
        print(f"  epoch {ep}: loss={m['train_loss']:.4f} JGA={m['JGA']:.4f} "
              f"F1={m['slot_F1']:.4f} P={m['slot_P']:.4f} R={m['slot_R']:.4f} "
              f"parse={m['exact_parse_rate']:.4f} ({m['minutes']:.1f} min)", flush=True)
        model.save_pretrained(f"{a.out}/epoch{ep}"); tok.save_pretrained(f"{a.out}/epoch{ep}")
        json.dump(hist, open(f"{a.out}/history.json", "w"), indent=1)
    best = max(hist, key=lambda h: h["JGA"])
    json.dump({"selection_criterion": "MW2.2 validation JGA (primary); closed-loop never used",
               "selected_epoch": best["epoch"], "selected_metrics": best, "history": hist,
               "hyperparams": vars(a), "base_model": "t5-small", "seed": a.seed,
               "data_manifest": json.load(open(f"{DATA}/DATA_MANIFEST.json"))},
              open(f"{a.out}/SELECTION.json", "w"), indent=1)
    print(f"  SELECTED epoch {best['epoch']} by validation JGA={best['JGA']:.4f}", flush=True)


if __name__ == "__main__":
    main()
