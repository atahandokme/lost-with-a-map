#!/usr/bin/env python
"""E1: dimensional anatomy of the belief state.

Rank sweep for domain, slot presence, requests and values, per model, against FullHidden, PCA of the
same rank, an 8-seed random bank, a shuffled-label basis, a nonlinear probe, gold-label compression
and split-half basis stability. Legacy B1 is left untouched; this is the v2 runner.
  --labels                      build block-normalized Y_B and vocabularies from train (labels.npz)
  --bases --layer l             joint/struct/value/req PLS-SVD bases, PCA, GOLD, split-half bases, slot-conditioned bases (bases_L{l}.npz)
  --fit --arm A --rank r --layer l   frozen decoder for one arm; dev selection of weight decay; b1_{A}_r{r}_L{l}.json
Arms: ZB ZSTRUCT ZVALUE ZREQ PCA GOLD FULL R_<seed>."""
import argparse, json, collections
import numpy as np
from pathlib import Path
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1])); DAT = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + "/bs1_belief_state"))
OUT = R / "results" / "belief_v2"; OUT.mkdir(exist_ok=True); ART = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + "/belief"))
MODEL = "qwen7b"; V2 = Path((__import__("os").environ.get("LWAM_DATA", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data")) + "/belief_v2"))
def mdir():
    p = V2 / MODEL; (p / "bases").mkdir(parents=True, exist_ok=True); return p
MIN_VAL = 20; RANKS = (4, 8, 16, 32, 64, 96, 128, 160, 192, 256, 384, 512); SEEDS = tuple(range(954201, 954209))
EPOCHS, WD_GRID, LR, SEED = 20, (0.0, 1e-5, 1e-4, 1e-3), 1e-2, 0
STAB_RANKS = (16, 32, 64, 128, 256)

def rows_by_split():
    rows = [json.loads(l) for l in open(DAT / "steps.jsonl")]; by = {r["step_id"]: r for r in rows}
    return {s: [by[i] for i in json.load(open(DAT / f"feat/{s}_ids.json"))] for s in ("train", "dev", "test")}

def canon(v): return v[0].strip().lower() if isinstance(v, list) else str(v).strip().lower()

def encode(rs, slots, doms, reqs, vocab):
    n = len(rs); Ycls = np.zeros((n, len(slots)), np.int64); Ydom = np.zeros((n, len(doms)), np.float32); Yreq = np.zeros((n, len(reqs)), np.float32)
    for i, r in enumerate(rs):
        for j, s in enumerate(slots):
            if s in r["slot_values"]:
                v = canon(r["slot_values"][s]); Ycls[i, j] = (vocab[s].index(v) + 1) if v in vocab[s] else len(vocab[s]) + 1
                Ydom[i, doms.index(s.split("-")[0])] = 1.0
        for q in r["requested"]:
            q = q if isinstance(q, str) else "-".join(q)
            if q in reqs: Yreq[i, reqs.index(q)] = 1.0
    return Ycls, Ydom, Yreq

def blocks_of(Ycls, Ydom, Yreq, slots, vocab):
    """Return the four raw label blocks: domain, slot-active, slot=value(+other), requested."""
    val = []
    for j, s in enumerate(slots):
        K = len(vocab[s]) + 2; oh = np.zeros((len(Ycls), K - 1), np.float32)
        for c in range(1, K): oh[:, c - 1] = (Ycls[:, j] == c)
        val.append(oh)
    return {"dom": Ydom, "slot": (Ycls > 0).astype(np.float32), "value": np.concatenate(val, 1), "req": Yreq}

def build_labels():
    RS = rows_by_split(); tr = RS["train"]
    slots = sorted({k for r in tr for k in r["slot_values"]}); doms = sorted({s.split("-")[0] for s in slots})
    reqs = sorted({q if isinstance(q, str) else "-".join(q) for r in tr for q in r["requested"]})
    cnt = {s: collections.Counter(canon(r["slot_values"][s]) for r in tr if s in r["slot_values"]) for s in slots}
    vocab = {s: sorted(v for v, c in cnt[s].items() if c >= MIN_VAL) for s in slots}
    L = {}
    for s in ("train", "dev", "test"):
        Ycls, Ydom, Yreq = encode(RS[s], slots, doms, reqs, vocab); L[f"{s}_cls"], L[f"{s}_dom"], L[f"{s}_req"] = Ycls, Ydom, Yreq
        L[f"{s}_dialogue"] = np.array([r["dialogue"] for r in RS[s]]); L[f"{s}_k"] = np.array([r["k"] for r in RS[s]])
    blk = blocks_of(L["train_cls"], L["train_dom"], L["train_req"], slots, vocab)
    # block normalization: center, then scale each block to unit total variance
    # float() keeps the numpy 1 arithmetic under numpy 2 as well: the root in float32, the division in float64
    scale = {b: 1.0 / float(np.sqrt(max(1e-12, ((blk[b] - blk[b].mean(0)) ** 2).sum(1).mean()))) for b in blk}
    slot_cols = {}; c0 = 0
    for j, s in enumerate(slots): K = len(vocab[s]) + 1; slot_cols[s] = [c0, c0 + K]; c0 += K
    np.savez_compressed(ART / "labels.npz", slots=np.array(slots), doms=np.array(doms), reqs=np.array(reqs), vocab=json.dumps(vocab), scale=json.dumps(scale), slot_cols=json.dumps(slot_cols), **L)
    print(f"labels: {len(slots)} slots, {len(doms)} domains, {len(reqs)} requestables; value columns {blk['value'].shape[1]}; block scales {json.dumps({k: round(v, 3) for k, v in scale.items()})}")

def label_matrix(split, L, which):
    slots = list(L["slots"]); vocab = json.loads(str(L["vocab"])); scale = json.loads(str(L["scale"]))
    blk = blocks_of(L[f"{split}_cls"], L[f"{split}_dom"], L[f"{split}_req"], slots, vocab)
    use = {"joint": ["dom", "slot", "value", "req"], "struct": ["dom", "slot"], "value": ["value"], "req": ["req"]}[which]
    return np.concatenate([blk[b] * scale[b] for b in use], 1)

def pls(Xc, Y):
    Yc = Y - Y.mean(0); U, S, _ = np.linalg.svd(Xc.T @ Yc, full_matrices=False); return U.astype(np.float32), S

def principal_angles(A, B):
    s = np.linalg.svd(A.T @ B, compute_uv=False); return np.degrees(np.arccos(np.clip(s, -1, 1)))

def build_bases(layer):
    L = np.load(ART / "labels.npz", allow_pickle=True); slots = list(L["slots"]); vocab = json.loads(str(L["vocab"])); slot_cols = json.loads(str(L["slot_cols"]))
    X = np.load(mdir() / f"feat/train_h_L{layer}.npy").astype(np.float64); mu = X.mean(0); Xc = X - mu
    out = {"mu": mu.astype(np.float32)}
    Yj = label_matrix("train", L, "joint"); out["ymean"] = Yj.mean(0).astype(np.float32)
    for which, key in (("joint", "ZB"), ("struct", "ZSTRUCT"), ("value", "ZVALUE"), ("req", "ZREQ")):
        U, S = pls(Xc, label_matrix("train", L, which)); out[key] = U[:, :512]; out[f"sv_{key}"] = S[:512]
        print(f"  {key}: label rank {len(S)}, singular values {S[:4].round(1)} ... {S[min(len(S), 512) - 1]:.1f}")
    rs = np.random.default_rng(954650); perm = rs.permutation(len(Yj))
    Us, Ss = pls(Xc, Yj[perm]); out["ZBSHUF"] = Us[:, :512]; out["sv_ZBSHUF"] = Ss[:512]
    print(f"  ZBSHUF (label rows permuted): singular values {Ss[:4].round(1)}")
    cov = (Xc.T @ Xc) / len(Xc); w, V = np.linalg.eigh(cov); out["PCA"] = V[:, ::-1][:, :512].astype(np.float32); out["eig"] = w[::-1][:512]
    Yp = Yj - Yj.mean(0); wy, Vy = np.linalg.eigh((Yp.T @ Yp) / len(Yp)); out["GOLD"] = Vy[:, ::-1][:, :512].astype(np.float32)
    # split-half stability on dialogue-disjoint halves
    dl = L["train_dialogue"]; uniq = np.array(sorted(set(dl.tolist()))); rng = np.random.default_rng(954600); rng.shuffle(uniq); half = set(uniq[: len(uniq) // 2].tolist())
    m1 = np.array([d in half for d in dl]); Ua, _ = pls(Xc[m1] - Xc[m1].mean(0), Yj[m1]); Ub, _ = pls(Xc[~m1] - Xc[~m1].mean(0), Yj[~m1])
    stab = {}
    for r in STAB_RANKS:
        ang = principal_angles(Ua[:, :r], Ub[:, :r]); Ra = np.linalg.qr(np.random.default_rng(1).standard_normal((3584, r)))[0]; Rb = np.linalg.qr(np.random.default_rng(2).standard_normal((3584, r)))[0]
        stab[r] = {"mean_angle": float(ang.mean()), "median_angle": float(np.median(ang)), "frac_below_30": float((ang < 30).mean()), "random_mean_angle": float(principal_angles(Ra, Rb).mean())}
    out["ZB_halfA"] = Ua[:, :256]; out["ZB_halfB"] = Ub[:, :256]
    # slot-conditioned subspaces
    Yv = label_matrix("train", L, "value"); slotsub = {}
    for s in slots:
        a, b = slot_cols[s]
        if b - a >= 2:
            U, S = pls(Xc, Yv[:, a:b]); out[f"ZS_{s}"] = U[:, : min(64, b - a)]; slotsub[s] = int(min(64, b - a))
    np.savez_compressed(mdir() / f"bases/bases_L{layer}.npz", **out)
    json.dump({"layer": layer, "split_half": stab, "slot_subspaces": slotsub, "sv_ZB": out["sv_ZB"][:64].tolist(), "eig": out["eig"][:64].tolist()}, open(OUT / f"e1_bases_{MODEL}_L{layer}.json", "w"), indent=1)
    print(f"bases L{layer} written; split-half mean principal angle at r=32: {stab[32]['mean_angle']:.1f} deg (random {stab[32]['random_mean_angle']:.1f})")

def features(arm, rank, layer, split, B, L):
    if arm == "GOLD": return (label_matrix(split, L, "joint") - B["ymean"]) @ B["GOLD"][:, :rank]
    X = np.load(mdir() / f"feat/{split}_h_L{layer}.npy")
    if arm == "FULL": return X.astype(np.float32)
    if arm in ("ZB", "ZSTRUCT", "ZVALUE", "ZREQ", "PCA", "ZBSHUF"): P = B[arm][:, :rank]
    elif arm.startswith("R_"): P = np.linalg.qr(np.random.default_rng(int(arm.split("_")[1])).standard_normal((B["mu"].shape[0], rank)))[0].astype(np.float32)
    else: raise ValueError(arm)
    return (X - B["mu"]) @ P

def fit(arm, rank, layer, mlp=0):
    import torch
    torch.manual_seed(SEED); dev = "cuda" if torch.cuda.is_available() else "cpu"
    L = np.load(ART / "labels.npz", allow_pickle=True); B = dict(np.load(mdir() / f"bases/bases_L{layer}.npz"))
    slots = list(L["slots"]); vocab = json.loads(str(L["vocab"])); Ks = [len(vocab[s]) + 2 for s in slots]; off = np.cumsum([0] + Ks)
    if arm in ("ZB", "ZSTRUCT", "ZVALUE", "ZREQ", "ZBSHUF", "GOLD"): rank = int(min(rank, B[arm].shape[1] if arm != "GOLD" else B["GOLD"].shape[1]))
    SPL = ("train", "dev")            # v2: the official test split is not used
    Z = {s: features(arm, rank, layer, s, B, L) for s in SPL}
    m, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6; Z = {s: torch.tensor((Z[s] - m) / sd, dtype=torch.float32, device=dev) for s in Z}
    Y = {s: (torch.tensor(L[f"{s}_cls"], device=dev), torch.tensor(L[f"{s}_dom"], device=dev), torch.tensor(L[f"{s}_req"], device=dev)) for s in SPL}
    d = Z["train"].shape[1]; nd, nr = L["train_dom"].shape[1], L["train_req"].shape[1]; other = torch.tensor([len(vocab[s]) + 1 for s in slots], device=dev)
    def evaluate(W, split):
        with torch.no_grad():
            lo = forward(Z[split], W); Yc, Yd, Yr = Y[split]
            pred = torch.stack([lo[:, off[j]:off[j + 1]].argmax(1) for j in range(len(slots))], 1)
            act = Yc > 0; valid = act & (Yc != other)
            sup = [int(valid[:, j].sum().item()) for j in range(len(slots))]
            hit = [int(((pred[:, j] == Yc[:, j]) & valid[:, j]).sum().item()) for j in range(len(slots))]
            slot_acc = [h / n if n else float("nan") for h, n in zip(hit, sup)]
            macro = float(np.nanmean(slot_acc)) if any(sup) else 0.0          # slots with no in-vocabulary instances are excluded
            micro = sum(hit) / max(1, sum(sup))
            pa = pred > 0; tp = (pa & act).sum().item(); pres_f1 = 2 * tp / max(1, pa.sum().item() + act.sum().item())
            joint = (pred == Yc).all(1).float().mean().item()
            pr = (torch.sigmoid(lo[:, off[-1]:off[-1] + nr]) > 0.5).float(); reqf1 = (2 * (pr * Yr).sum() / (pr.sum() + Yr.sum() + 1e-9)).item()
            pdm = (torch.sigmoid(lo[:, off[-1] + nr:]) > 0.5).float(); domf1 = (2 * (pdm * Yd).sum() / (pdm.sum() + Yd.sum() + 1e-9)).item()
            return {"domain_f1": domf1, "slot_presence_f1": pres_f1, "value_acc_macro": macro, "value_acc_micro": micro, "value_acc": slot_acc, "value_support": sup, "joint": joint, "request_f1": reqf1}
    trunk = {}
    if mlp:
        torch.manual_seed(SEED); trunk = {"t1": torch.nn.Linear(d, mlp).to(dev), "t2": torch.nn.Identity()}
    def forward(X, W):
        if mlp: X = torch.nn.functional.gelu(trunk["t1"](X))
        return X @ W["w"] + W["b"]
    best = None
    for wd in WD_GRID:
        torch.manual_seed(SEED)
        din = mlp if mlp else d
        if mlp: trunk["t1"] = torch.nn.Linear(d, mlp).to(dev)
        W = {"w": torch.zeros(din, off[-1] + nr + nd, device=dev, requires_grad=True), "b": torch.zeros(off[-1] + nr + nd, device=dev, requires_grad=True)}
        params = list(W.values()) + (list(trunk["t1"].parameters()) if mlp else [])
        opt = torch.optim.Adam(params, lr=LR if not mlp else 1e-3, weight_decay=wd); n = len(Z["train"]); g = torch.Generator(device=dev).manual_seed(SEED); Yc, Yd, Yr = Y["train"]
        for ep in range(EPOCHS):
            perm = torch.randperm(n, generator=g, device=dev)
            for i in range(0, n, 1024):
                idx = perm[i:i + 1024]; lo = forward(Z["train"][idx], W)
                loss = sum(torch.nn.functional.cross_entropy(lo[:, off[j]:off[j + 1]], Yc[idx, j]) for j in range(len(slots))) / len(slots)
                loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(lo[:, off[-1]:off[-1] + nr], Yr[idx]) + torch.nn.functional.binary_cross_entropy_with_logits(lo[:, off[-1] + nr:], Yd[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        ev = evaluate(W, "dev"); tr = evaluate(W, "train")
        print(f"  wd {wd:g}: dev value_macro {ev['value_acc_macro']:.4f} micro {ev['value_acc_micro']:.4f} presence_f1 {ev['slot_presence_f1']:.4f} joint {ev['joint']:.4f} req_f1 {ev['request_f1']:.4f} dom_f1 {ev['domain_f1']:.4f} | train value_macro {tr['value_acc_macro']:.4f}", flush=True)
        ev["train_value_acc_macro"] = tr["value_acc_macro"]; ev["train_joint"] = tr["joint"]
        if best is None or ev["value_acc_macro"] + ev["slot_presence_f1"] + ev["request_f1"] > best[1]["value_acc_macro"] + best[1]["slot_presence_f1"] + best[1]["request_f1"]:
            best = (wd, ev, {k: v.detach().cpu().numpy() for k, v in W.items()})
    wd, ev, W = best
    res = {"model": MODEL, "arm": arm, "rank": rank if arm != "FULL" else int(Z["train"].shape[1]), "layer": layer, "wd": wd, "mlp": mlp, "dev": ev, "n_train": int(len(Z["train"]))}
    tag = f"{MODEL}_{arm}_r{rank}_L{layer}" + (f"_mlp{mlp}" if mlp else "")
    np.savez_compressed(mdir() / f"bases/dec_{tag}.npz", w=W["w"], b=W["b"], m=m, sd=sd, wd=wd, **({"t1w": trunk["t1"].weight.detach().cpu().numpy(), "t1b": trunk["t1"].bias.detach().cpu().numpy()} if mlp else {}))
    json.dump(res, open(OUT / f"e1_{tag}.json", "w"), indent=1)
    print(f"B1 {arm} r{rank} L{layer}: dev value_macro {ev['value_acc_macro']:.4f} micro {ev['value_acc_micro']:.4f} presence_f1 {ev['slot_presence_f1']:.4f} joint {ev['joint']:.4f} req_f1 {ev['request_f1']:.4f} dom_f1 {ev['domain_f1']:.4f} (wd {wd:g}, train macro {ev['train_value_acc_macro']:.4f})"); print("B1_DONE")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", action="store_true"); ap.add_argument("--bases", action="store_true"); ap.add_argument("--fit", action="store_true")
    ap.add_argument("--arm"); ap.add_argument("--rank", type=int, default=0); ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--mlp", type=int, default=0)   # control: hidden width of a GELU trunk before the frozen heads (0 = linear, as frozen)
    ap.add_argument("--model", default="qwen7b")
    a = ap.parse_args()
    MODEL = a.model
    if a.layer < 0: a.layer = __import__("lostmap.registry", fromlist=["analysis_layers"]).analysis_layers()[a.model]   # the analysis layer of Table 2
    if a.labels: build_labels()
    if a.bases: build_bases(a.layer)
    if a.fit: fit(a.arm, a.rank, a.layer, a.mlp)
