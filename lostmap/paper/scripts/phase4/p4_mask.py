#!/usr/bin/env python
"""Phase-IV masked-attention engine: source-blinding with intact KV geometry.

CONTRACT, enforced rather than assumed.
  * The history is prefilled NORMALLY. Tokens [0, H) attend to each other under the ordinary causal mask;
    no source is hidden from the history itself.
  * From token H, the first token of the frozen E7 SEARCH step, onward (the query suffix AND every
    generated continuation token), attention to the designated historical source columns is set to
    -inf in the additive mask.
  * KV entries are NEVER deleted, reordered or renumbered. The cache keeps exactly N + k entries after k
    generated tokens, and `position_ids` / `cache_position` are always the untouched arange. Blinding is
    done in the attention logits only.

transformers >= 4.5x returns a 4D `attention_mask` as-is (masking_utils.create_causal_mask, "If the mask is
already 4D, simply return as-is"), so the additive mask reaches scaled_dot_product_attention unmodified.

The BASE arm runs this SAME three-phase path with an empty column set, so BASE is not produced by a
different code path from the masked arms. `selfcheck_reproduction` proves the three-phase path with no
mask is token-identical to an ordinary single-shot forward.
"""
import sys
from pathlib import Path

R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))

CUTS = ("\nUser:", "\nSystem:", "\n[", "User:", "System:")


def _cut(txt):
    for c in CUTS:
        i = txt.find(c)
        if i > 0:
            txt = txt[:i]
    return txt.strip()


class MaskedLM:
    """Wraps a belief_models.Backend read-only. Never mutates the backend or its weights."""

    def __init__(self, B, device="cuda"):
        self.B = B
        self.t = B.torch
        self.dev = device
        self.dtype = next(B.model.parameters()).dtype
        self.neg = self.t.finfo(self.dtype).min

    # ---- prompt geometry -------------------------------------------------------------------------
    def prepare(self, context_text, query_step_char):
        """Tokenize through the model's own chat template and locate the intervention boundary H.

        Returns ids [1,N], the offset mapping, the char offset of context_text inside the templated
        string, and H = index of the FIRST token of the SEARCH step. Attention masking begins at H, so it
        is in force before any scored query token is computed.
        """
        ids, off, c_off, _Lb, _full = self.B.encode(context_text)
        if off is None:
            raise RuntimeError("tokenizer offset mapping unavailable for this model")
        g = c_off + query_step_char
        hit = [i for i, (a, b) in enumerate(off) if b > g and a < g + 8 and b > a]
        if not hit:
            raise RuntimeError("could not locate the SEARCH step boundary")
        return ids, off, c_off, min(hit)

    @staticmethod
    def tok_span(off, c0, c1):
        return [i for i, (a, b) in enumerate(off) if b > c0 and a < c1 and b > a]

    def span_of(self, off, c_off, char_span):
        a, b = char_span
        return self.tok_span(off, c_off + a, c_off + b)

    # ---- masks -----------------------------------------------------------------------------------
    def _mask4d(self, q_len, kv_len, q0, cols):
        """Additive mask: causal, plus -inf at `cols` for every query row. Every row here has an absolute
        position >= H, so the caller is responsible for only using this from the boundary onward."""
        t = self.t
        m = t.zeros((1, 1, q_len, kv_len), dtype=self.dtype, device=self.dev)
        idx = t.arange(kv_len, device=self.dev).view(1, -1)
        qi = (t.arange(q_len, device=self.dev) + q0).view(-1, 1)
        m.masked_fill_((idx > qi).view(1, 1, q_len, kv_len), self.neg)
        if cols:
            c = t.tensor(sorted(cols), device=self.dev, dtype=t.long)
            c = c[c < kv_len]
            if c.numel():
                m[..., c] = self.neg
        return m

    def _new_cache(self):
        from transformers.cache_utils import DynamicCache
        return DynamicCache()

    def _causal_blind(self, N, H, cols):
        """(1,1,N,N) additive mask: ordinary causal for EVERY row, plus -inf at `cols` for rows >= H only.

        Rows below H are therefore bit-identical to an ordinary causal forward, which is what "prefill the
        history normally" means. Built as ONE tensor so the prefill is a single forward: chunking the
        prefill into two calls changes bf16 reduction order and perturbs logits by ~0.3, which is enough to
        flip an argmax and would make BASE irreproducible for reasons unrelated to the intervention.
        """
        t = self.t
        m = self._mask4d(N, N, 0, [])
        if cols:
            c = t.tensor(sorted(cols), device=self.dev, dtype=t.long)
            m[:, :, H:, c] = self.neg
        return m

    def _prefill(self, ids, H, cols):
        """One forward over the whole prompt. Returns (cache, last-token logits, N, all logits)."""
        t = self.t
        ids = ids.to(self.dev)
        N = ids.shape[1]
        cache = self._new_cache()
        with t.no_grad():
            cp = t.arange(N, device=self.dev)
            o = self.B.model(input_ids=ids, attention_mask=self._causal_blind(N, H, cols),
                             position_ids=cp.unsqueeze(0), past_key_values=cache, use_cache=True,
                             cache_position=cp)
        return o.past_key_values, o.logits[0, -1].float(), N, o.logits[0]

    # ---- public operations -----------------------------------------------------------------------
    def generate(self, ids, H, cols, max_new=40):
        """Greedy decode with the blinding in force from H onward. Returns (text, hit_cap, first_logits,
        cache_lengths). `cache_lengths` is recorded so the caller can prove no KV entry was removed."""
        t = self.t
        cache, logits, N, _all = self._prefill(ids, H, cols)
        first = logits.clone()
        out, lens = [], [int(cache.get_seq_length())]
        eos = self.B.tok.eos_token_id
        with t.no_grad():
            for k in range(max_new):
                nxt = int(logits.argmax())
                if nxt == eos:
                    break
                out.append(nxt)
                kv = N + k + 1
                cp = t.tensor([N + k], device=self.dev)
                o = self.B.model(input_ids=t.tensor([[nxt]], device=self.dev),
                                 attention_mask=self._mask4d(1, kv, N + k, cols),
                                 position_ids=cp.unsqueeze(0), past_key_values=cache,
                                 use_cache=True, cache_position=cp)
                cache = o.past_key_values
                logits = o.logits[0, -1].float()
                lens.append(int(cache.get_seq_length()))
        return _cut(self.B.tok.decode(out, skip_special_tokens=True)), len(out) >= max_new, first, lens

    def score_continuation(self, ctx_ids, H, cols, cont_ids):
        """Sum log P of `cont_ids` teacher-forced after `ctx_ids`, with the same blinding in force.

        Used for the current-vs-stale log-probability margin. The continuation tokens sit after H, so they
        are blinded exactly as generated tokens would be. One forward, no chunking."""
        t = self.t
        full = t.cat([ctx_ids.to(self.dev), t.tensor([cont_ids], device=self.dev)], dim=1)
        N = ctx_ids.shape[1]
        M = full.shape[1]
        with t.no_grad():
            cp = t.arange(M, device=self.dev)
            o = self.B.model(input_ids=full, attention_mask=self._causal_blind(M, H, cols),
                             position_ids=cp.unsqueeze(0), use_cache=False)
        lg = t.log_softmax(o.logits[0].float(), dim=-1)
        return float(sum(lg[N - 1 + j, tid] for j, tid in enumerate(cont_ids)))

    # ---- self-checks -----------------------------------------------------------------------------
    def single_shot(self, ids, max_new=40):
        """Reference generation: ONE prefill under a plain explicit causal mask, then incremental steps.
        Identical kernel path to `generate`, so any difference isolates the mask content itself."""
        t = self.t
        ids = ids.to(self.dev)
        N = ids.shape[1]
        cache = self._new_cache()
        out = []
        eos = self.B.tok.eos_token_id
        with t.no_grad():
            cp = t.arange(N, device=self.dev)
            o = self.B.model(input_ids=ids, attention_mask=self._mask4d(N, N, 0, []),
                             position_ids=cp.unsqueeze(0), past_key_values=cache, use_cache=True,
                             cache_position=cp)
            cache = o.past_key_values
            logits = o.logits[0, -1].float()
            for k in range(max_new):
                nxt = int(logits.argmax())
                if nxt == eos:
                    break
                out.append(nxt)
                cp = t.tensor([N + k], device=self.dev)
                o = self.B.model(input_ids=t.tensor([[nxt]], device=self.dev),
                                 attention_mask=self._mask4d(1, N + k + 1, N + k, []),
                                 position_ids=cp.unsqueeze(0), past_key_values=cache,
                                 use_cache=True, cache_position=cp)
                cache = o.past_key_values
                logits = o.logits[0, -1].float()
        return _cut(self.B.tok.decode(out, skip_special_tokens=True)), out
