"""Section 5.2 shared machinery (protocol v2 only).

SEARCH-PRE  the last prompt token of the exact v2 SEARCH prompt used by the v2 BASE runs:
            chat(system = SYS + FORMAT + ANSWER, user = "[DIALOGUE]\\n" + last-64-line context + QUERY_STEP_v2),
            generation prompt appended. Hidden states at ALL layers (embedding output + every block) are kept.
NATIVE ACTION  greedy decoding from that prompt (40 tokens), parsed by the frozen parser (CN.parse_query_v2).
VALUE-RESOLUTION MARGIN  conditional on writing slot s: assistant prefill "domain: {dom}; {s}:" and each candidate
            " {v}" teacher-forced token by token; at every layer l the residual at each candidate position is
            passed through the model's final norm + unembedding (logit lens), log-softmaxed, and summed over the
            candidate's tokens -> lp_l(v). The FINAL entry is the model's own logits (exact behavioral score); the
            lens on the normed final state is computed only as an indexing sanity check (bf16 tolerance).
"""
import os, sys
from pathlib import Path

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts")); sys.path[:0] = [p for p in [__import__("os").environ.get("CONVLAB_SRC")] if p]
assert os.environ.get("LIG_QUERY_PROMPT") == "v2", "Section 5.2 runs only under protocol v2"
import importlib.util as iu
_s = iu.spec_from_file_location("vass", R / "scripts/phase6/vass.py"); VA = iu.module_from_spec(_s)
sys.modules["vass"] = VA; _s.loader.exec_module(VA)
E7, NT, PP, CN = VA.E7, VA.NT, VA.PP, VA.CN
PRE = VA.PRE
assert E7.QUERY_PROMPT_VERSION == "v2" and PRE == "[DIALOGUE]\n"
SLOTS = ["area", "pricerange", "food", "type", "stars", "parking", "internet", "name"]
DOMS = ["restaurant", "hotel", "attraction"]
REQS = ["address", "phone", "postcode", "entrancefee", "area", "pricerange", "type", "stars", "internet",
        "parking", "food", "name", "ref"]
from latent_geometry import paths as lg
DATA = lg.local_data_root() / "breakpoint_v2"


def norm_req(x):
    return str(x).split("-", 1)[-1].replace(" ", "").lower()


class Model:
    def __init__(self, key):
        import torch, belief_models as BM
        self.t = torch
        self.B = BM.load(key)
        self.B.sys_prompt = self.B.sys_prompt + E7.FORMAT + E7.ANSWER          # identical to the v2 BASE runs
        sys.path.insert(0, str(R / "scripts" / "phase8"))
        from p8_bias import BiasKernel
        self.MK = BiasKernel(self.B); self.MK.set_bias(0.0, [], 0.0, [])      # same engine as v2 BASE
        self.lm = self.B.model; self.dev = next(self.lm.parameters()).device
        inner = getattr(self.lm, "model", self.lm)
        self.norm = inner.norm; self.head = self.lm.get_output_embeddings()
        self.cap = getattr(self.lm.config, "final_logit_softcapping", None)
        self.L = self.lm.config.num_hidden_layers

    def prompt(self, ctx_lines):
        base_ctx = "\n".join(ctx_lines[-E7.CTX:])
        return PRE + base_ctx + E7.QUERY_STEP, len(PRE + base_ctx)

    def pre_and_action(self, ptxt, qchar, max_new=None):
        """(hidden [L+1, d] fp16 numpy at SEARCH-PRE, native query text) through the v2 BASE engine."""
        t = self.t
        ids, off, c_off, H = self.MK.prepare(ptxt, qchar)
        with t.no_grad():
            o = self.lm(input_ids=ids.to(self.dev), output_hidden_states=True, use_cache=False)
        hs = t.stack([h[0, -1] for h in o.hidden_states]).to(t.float16).cpu().numpy()
        q, _c, _l, _x = self.MK.generate(ids, H, [], max_new=max_new or E7.QUERY_TOKENS)
        return hs, q

    def _lens(self, h, last):
        x = h if last else self.norm(h)
        lg_ = self.head(x).float()
        if self.cap: lg_ = self.t.tanh(lg_ / self.cap) * self.cap
        return lg_.log_softmax(-1)

    def value_margins(self, ptxt, dom, slot, cands, bs=6):
        """{v: [lp_l(v) for l in 0..L]} for each candidate, teacher-forced after "domain: {dom}; {slot}:"."""
        t = self.t
        pre = f"domain: {dom}; {slot}:"
        base = self.B.encode(ptxt, pre)[0][0].tolist(); nb = len(base)
        seqs, keep = [], []
        for v in cands:
            full = self.B.encode(ptxt, pre + " " + v)[0][0].tolist()
            if full[:nb] != base or len(full) <= nb: continue
            seqs.append(full); keep.append(v)
        out = {}
        for i in range(0, len(seqs), bs):
            chunk = seqs[i:i + bs]; vs = keep[i:i + bs]
            T = max(len(s) for s in chunk)
            pad = self.B.tok.pad_token_id if self.B.tok.pad_token_id is not None else 0
            ids = t.tensor([s + [pad] * (T - len(s)) for s in chunk], device=self.dev)
            att = t.tensor([[1] * len(s) + [0] * (T - len(s)) for s in chunk], device=self.dev)
            with t.no_grad():
                o = self.lm(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False)
            nh = len(o.hidden_states)
            for j, (s, v) in enumerate(zip(chunk, vs)):
                pos = list(range(nb - 1, len(s) - 1)); tgt = s[nb:]
                ix = (t.arange(len(tgt)), t.tensor(tgt, device=self.dev))
                lps = [float(self._lens(o.hidden_states[l][j, pos], last=False)[ix].sum()) for l in range(nh - 1)]
                # final layer = the MODEL'S OWN output distribution (exact behavioral score, not a lens re-computation)
                own = float(o.logits[j, pos].float().log_softmax(-1)[ix].sum())
                # indexing sanity only: the lens on the (already normed) final state must agree up to bf16 noise
                chk = float(self._lens(o.hidden_states[nh - 1][j, pos], last=True)[ix].sum())
                assert abs(own - chk) < 0.25 * len(tgt) + 0.05 * abs(own), f"final-layer mismatch {chk} vs model {own}"
                out[v] = lps + [own]
        return out

    def first_token_rank(self, ptxt, dom, slot, vocab, k=5):
        """Top-k vocab values by the model's own next-token probability after the slot prefix (final layer)."""
        t = self.t
        pre = f"domain: {dom}; {slot}:"
        ids = self.B.encode(ptxt, pre)[0]
        with t.no_grad():
            lp = self.lm(input_ids=ids.to(self.dev), use_cache=False).logits[0, -1].float().log_softmax(-1)
        sc = []
        nb = ids.shape[1]
        for v in vocab:
            full = self.B.encode(ptxt, pre + " " + v)[0][0].tolist()
            if len(full) > nb: sc.append((float(lp[full[nb]]), v))
        return [v for _s, v in sorted(sc, reverse=True)[:k]]


def value_vocab():
    db = PP.load_db(); voc = {}
    for dom in DOMS:
        for r in db.get(dom, []):
            for s in SLOTS:
                v = r.get(s)
                if v not in (None, "", "?"):
                    voc.setdefault((dom, s), set()).add(NT.canon(str(v)))
    for dom in ("hotel",):
        for s in ("parking", "internet"): voc.setdefault((dom, s), set()).update({"yes", "no"})
    return {k: sorted(v) for k, v in voc.items()}
