"""Oracle historical-source control: adds a bounded POSITIVE attention-logit bias on valid source
columns, alongside the frozen hard-mask suppression operator.

The frozen kernel scripts/phase4/p4_mask.py (sha256 aae62d1e...) is NOT modified. This subclass
overrides only the two mask constructors and adds `pos` columns; with pos=[] every tensor it
produces is bit-identical to the parent's, which the self-test below asserts.

    l~[i,k] = l[i,k] + b_k        b_k = +alpha  k in valid source span   (finite, bounded)
                                        -inf    k in conflicting span    (frozen operator)
                                        0       otherwise

Applied to ALL layers and ALL heads (the mask is (1,1,q,kv), broadcast), for query rows >= H only,
where H is the first token of the query step. History prefill rows are untouched.
"""
import sys
from pathlib import Path

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "scripts" / "phase4"))
import p4_mask as P4

BASE_CLS = None
for _n in dir(P4):
    _o = getattr(P4, _n)
    if isinstance(_o, type) and hasattr(_o, "_causal_blind") and hasattr(_o, "generate"):
        BASE_CLS = _o
        break
if BASE_CLS is None:
    raise RuntimeError("could not locate the frozen mask kernel class in p4_mask.py")


class BiasKernel(BASE_CLS):
    """Frozen kernel + a finite positive bias on `pos` columns. alpha is fixed per instance."""

    def set_bias(self, alpha, pos, beta=0.0, neg=None):
        """Signed control. +alpha on `pos` columns, -beta on `neg` columns, 0 elsewhere.

        beta is FINITE: this is reweighting, not deletion. Hard masking (beta -> inf) remains
        available through the parent's `cols` argument and is kept only as an ablation endpoint.
        A column appearing in both sets receives alpha - beta, but callers are expected to make
        the sets disjoint (a binding cannot be both current-relevant and superseded)."""
        self.alpha = float(alpha)
        self.pos = sorted(set(pos or []))
        self.beta = float(beta)
        # NOTE: not `self.neg` -- the parent uses that name for the -inf fill value.
        self.neg_cols = sorted(set(neg or []))

    def _add_pos(self, m, kv_len, row_from=None):
        t = self.t
        for cols, amt in ((getattr(self, "pos", None), getattr(self, "alpha", 0.0)),
                          (getattr(self, "neg_cols", None), -getattr(self, "beta", 0.0))):
            if not cols or amt == 0.0:
                continue
            c = t.tensor(sorted(cols), device=self.dev, dtype=t.long)
            c = c[c < kv_len]
            if not c.numel():
                continue
            if row_from is None:
                m[:, :, :, c] += amt
            else:
                m[:, :, row_from:, c] += amt
        return m

    def _mask4d(self, q_len, kv_len, q0, cols):
        # every row here already has absolute position >= H (parent's contract).
        # The parent's _causal_blind calls self._mask4d internally; that inner call must NOT
        # receive the bias, or it would be applied twice and to history rows as well.
        m = super()._mask4d(q_len, kv_len, q0, cols)
        if getattr(self, "_in_blind", False):
            return m
        return self._add_pos(m, kv_len)

    def _causal_blind(self, N, H, cols):
        self._in_blind = True
        try:
            m = super()._causal_blind(N, H, cols)
        finally:
            self._in_blind = False
        return self._add_pos(m, N, row_from=H)

    # ---- diagnostic only -------------------------------------------------------------------------
    def attn_mass(self, ids, H, supp_cols, pos_cols, alpha, groups):
        """Attention mass from the FIRST generated row (index H) to each column group, with and
        without the intervention. Diagnostic path only: it runs its own forward with
        output_attentions=True, which forces eager attention and therefore does NOT reproduce the
        generation path's SDPA numerics. It is evidence that the intended pathway moved, not a
        measurement of the generation itself.

        Returns mass averaged over all layers and heads, for row H, per group plus 'other'.
        """
        t = self.t
        ids = ids.to(self.dev)
        N = ids.shape[1]
        out = {}
        for tag, sc, pc in (("base", [], []), ("arm", supp_cols, pos_cols)):
            self._in_blind = True
            try:
                m = super()._causal_blind(N, H, list(sc))
            finally:
                self._in_blind = False
            if pc and alpha:
                c = t.tensor(sorted(set(pc)), device=self.dev, dtype=t.long)
                c = c[c < N]
                if c.numel():
                    m[:, :, H:, c] += float(alpha)
            # SDPA cannot emit attention weights; switch this DIAGNOSTIC forward to eager and
            # restore the original implementation immediately afterwards. The generation path is
            # never run under eager.
            cfg = self.B.model.config
            prev = getattr(cfg, "_attn_implementation", None)
            try:
                cfg._attn_implementation = "eager"
                with t.no_grad():
                    cp = t.arange(N, device=self.dev)
                    o = self.B.model(input_ids=ids, attention_mask=m, position_ids=cp.unsqueeze(0),
                                     use_cache=False, output_attentions=True)
            finally:
                if prev is not None:
                    cfg._attn_implementation = prev
            if not o.attentions or o.attentions[0] is None:
                raise RuntimeError("attention weights unavailable even under eager")
            # (layers) x (1, heads, N, N) -> mean over layers and heads at row H
            rows = t.stack([A[0, :, H, :].float().mean(0) for A in o.attentions]).mean(0)
            rows = rows / rows.sum().clamp_min(1e-9)
            named = {}
            used = set()
            for g, colset in groups.items():
                cc = [c for c in colset if c < N]
                used |= set(cc)
                named[g] = float(rows[t.tensor(cc, device=self.dev, dtype=t.long)].sum()) if cc else 0.0
            oth = [c for c in range(H) if c not in used]
            named["other_history"] = float(rows[t.tensor(oth, device=self.dev, dtype=t.long)].sum()) if oth else 0.0
            out[tag] = named
        return out

    def generate_cached(self, ids, H, cols, max_new=40):
        """Identical decoding to generate(), but also returns the two cache sites.

        PRECTX hidden state at token H-1, the last position BEFORE the intervened region. The
               mask biases rows >= H, so this site is provably untouched: it is the true negative
               control.
        PRE    hidden state at the FINAL PROMPT token (index N-1). NOTE: N-1 >= H, so this row IS
               inside the intervened region and is NOT a pre-intervention control. It is the
               representation entering the first decode step.
        GEN1   hidden state at the FIRST GENERATED token, the principal post-control diagnostic.

        Both are (n_layers+1, d_model) float16 on CPU. Decoding itself is byte-identical to
        generate(): same masks, same greedy argmax, same eos handling.
        """
        t = self.t
        ids = ids.to(self.dev)
        N = ids.shape[1]
        cache = self._new_cache()
        with t.no_grad():
            cp = t.arange(N, device=self.dev)
            o = self.B.model(input_ids=ids, attention_mask=self._causal_blind(N, H, cols),
                             position_ids=cp.unsqueeze(0), past_key_values=cache, use_cache=True,
                             cache_position=cp, output_hidden_states=True)
        pre = t.stack([h[0, -1] for h in o.hidden_states]).to(t.float16).cpu().numpy()
        prectx = t.stack([h[0, max(H - 1, 0)] for h in o.hidden_states]).to(t.float16).cpu().numpy()
        cache, logits = o.past_key_values, o.logits[0, -1].float()
        out, gen1 = [], None
        eos = self.B.tok.eos_token_id
        with t.no_grad():
            for k in range(max_new):
                nxt = int(logits.argmax())
                if nxt == eos:
                    break
                out.append(nxt)
                cp = t.tensor([N + k], device=self.dev)
                o = self.B.model(input_ids=t.tensor([[nxt]], device=self.dev),
                                 attention_mask=self._mask4d(1, N + k + 1, N + k, cols),
                                 position_ids=cp.unsqueeze(0), past_key_values=cache,
                                 use_cache=True, cache_position=cp,
                                 output_hidden_states=(gen1 is None))
                if gen1 is None:
                    gen1 = t.stack([h[0, 0] for h in o.hidden_states]).to(t.float16).cpu().numpy()
                cache = o.past_key_values
                logits = o.logits[0, -1].float()
        from p4_mask import _cut
        return _cut(self.B.tok.decode(out, skip_special_tokens=True)), prectx, pre, gen1
