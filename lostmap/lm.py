"""Model adapter: the one place where the package touches a language model.

Behavioral evaluation needs three things from a model: its chat template, greedy decoding, and a
tokenizer. Probing and the interventions of Sections 3 to 5 also need hidden states, an attention
mask over chosen key positions, and write access to one residual-stream layer. ``LanguageModel``
provides all of these for decoder-only Hugging Face checkpoints.

Adapter contract (what another backbone must provide)
-----------------------------------------------------
* ``chat(user, system)``: the full prompt string, with the reply opened.
* ``encode(user, suffix, system)``: token ids, character offsets of every token in the prompt
  string, the character offset of ``user`` inside it, and the number of prompt tokens before
  ``suffix``. Token spans are derived from characters with ``token_span``; the *decision site* is
  token ``n_prompt - 1``.
* ``generate(ids, max_new, blocked)``: greedy decoding; ``blocked`` lists key positions that no
  position may attend to.
* ``forward(ids, blocked)``: one pass with ``output_hidden_states``.
* ``hidden(out, layer)``: residual stream after block ``layer`` (0 is the embedding output).
* ``patch(layer, positions, values)``: overwrite the output of block ``layer`` at ``positions``.

Layer numbering. ``hidden(out, 0)`` is the embedding output and ``hidden(out, l)`` for ``l > 0``
is the output of block ``l`` counted from zero, i.e. ``out.hidden_states[l + 1]``. The analysis
layers of Table 2 use this numbering. The slot-presence probe of Sections 5 and 6 stores the
index into ``out.hidden_states`` directly (``probes.SlotPresenceProbe.layer``).

Architectures without a plain stack of decoder blocks are rejected with an error instead of
being patched silently.
"""
from __future__ import annotations

from contextlib import contextmanager

from . import prompts


class UnsupportedArchitecture(RuntimeError):
    pass


class LanguageModel:
    def __init__(self, model, revision=None, dtype="bfloat16", device="cuda", device_map=None,
                 max_memory=None, tokenizer=None):
        """``model`` is a Hub id or a local directory. ``device_map``/``max_memory`` shard large
        checkpoints across GPUs; by default the whole model is placed on ``device``."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name, self.revision = str(model), revision
        self.tok = AutoTokenizer.from_pretrained(tokenizer or model, revision=revision)
        kw = {"torch_dtype": getattr(torch, dtype), "device_map": device_map or device}
        if max_memory is not None:
            kw["max_memory"] = max_memory
        if str(device) != "cpu":
            kw["attn_implementation"] = "sdpa"
        self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision, **kw)
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.dtype = next(self.model.parameters()).dtype
        self.n_layers = self.model.config.num_hidden_layers
        self.hidden_size = self.model.config.hidden_size

    # ------------------------------------------------------------------ prompts and tokens
    def chat(self, user, system=prompts.SYSTEM):
        return prompts.chat(self.tok, system, user)

    def ids(self, text):
        return self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]

    def encode(self, user, suffix="", system=prompts.SYSTEM):
        """Returns ``(ids [1, N], offsets, user_offset, n_prompt, prompt)``.

        ``offsets[i]`` is the character span of token ``i`` in ``prompt + suffix`` (None if the
        tokenizer cannot provide offsets), ``user_offset`` is where ``user`` starts in ``prompt``,
        and ``n_prompt`` counts the tokens before ``suffix``.
        """
        prompt = self.chat(user, system)
        full = prompt + suffix
        ids = self.ids(full)
        n_prompt = self.ids(prompt).shape[1]
        enc = self.tok(full, return_offsets_mapping=True, add_special_tokens=False)
        offsets = list(enc["offset_mapping"]) if list(enc["input_ids"]) == ids[0].tolist() else None
        try:
            user_offset = prompt.index(user)
        except ValueError:                       # some templates strip the content
            user_offset = prompt.index(user.strip())
        return ids, offsets, user_offset, n_prompt, prompt

    @staticmethod
    def token_span(offsets, start, end):
        """Indices of the tokens whose characters intersect ``[start, end)``."""
        return [i for i, (a, b) in enumerate(offsets) if b > start and a < end and b > a]

    # ------------------------------------------------------------------ decoding
    def generate(self, ids, max_new=prompts.QUERY_TOKENS, blocked=None):
        """Greedy decoding. Returns ``(text, hit_budget)``. Stops at the tokenizer's EOS token."""
        t = self.torch
        ids = ids.to(self.device)
        n = ids.shape[1]
        mask = t.ones((1, n), dtype=t.long, device=self.device)
        if blocked:
            mask[0, t.tensor(list(blocked), device=self.device)] = 0
        out_ids = []
        with t.no_grad():
            o = self.model(input_ids=ids, attention_mask=mask,
                           position_ids=t.arange(n, device=self.device).unsqueeze(0), use_cache=True)
            past = o.past_key_values
            for step in range(max_new):
                nxt = int(o.logits[0, -1].argmax())
                if nxt == self.tok.eos_token_id:
                    break
                out_ids.append(nxt)
                mask = t.cat([mask, t.ones((1, 1), dtype=t.long, device=self.device)], 1)
                o = self.model(input_ids=t.tensor([[nxt]], device=self.device), attention_mask=mask,
                               position_ids=t.tensor([[n + step]], device=self.device),
                               past_key_values=past, use_cache=True)
                past = o.past_key_values
        return self.tok.decode(out_ids, skip_special_tokens=True), len(out_ids) >= max_new

    def write_query(self, lines, version="v2", system=None):
        """Greedy search query for a dialogue given as ``User:``/``System:`` lines."""
        system = system or (prompts.SEARCH_SYSTEM if version == "v2" else prompts.SYSTEM)
        ids = self.encode(prompts.search_user_message(lines, version), system=system)[0]
        return prompts.clean_generation(self.generate(ids, prompts.QUERY_TOKENS)[0])

    # ------------------------------------------------------------------ internals
    def forward(self, ids, blocked=None):
        """One forward pass with hidden states. ``blocked`` key positions receive no attention
        from any position (a causal 4D mask with those columns closed)."""
        t = self.torch
        kw = {"input_ids": ids.to(self.device), "output_hidden_states": True}
        if blocked:
            n = ids.shape[1]
            low = t.finfo(self.dtype).min
            mask = t.triu(t.full((1, 1, n, n), low, device=self.device, dtype=self.dtype), diagonal=1)
            mask[..., t.tensor(list(blocked), device=self.device)] = low
            kw["attention_mask"] = mask
        with t.no_grad():
            return self.model(**kw)

    @staticmethod
    def hidden(out, layer):
        return out.hidden_states[0] if layer == 0 else out.hidden_states[layer + 1]

    def blocks(self):
        """The list of decoder blocks, or an error for architectures without one."""
        inner = getattr(self.model, "model", None)
        layers = getattr(inner, "layers", None)
        if layers is None or len(layers) != self.n_layers:
            raise UnsupportedArchitecture(
                f"{self.name}: expected model.model.layers with {self.n_layers} decoder blocks. "
                "Interventions are implemented for decoder-only checkpoints with this layout; "
                "write an adapter with the same methods for other architectures.")
        return layers

    @contextmanager
    def patch(self, layer, positions, values):
        """Overwrite the output of block ``layer`` at ``positions`` with ``values`` while active.

        Every later block computes on the patched output. Whether ``hidden_states`` returned by
        the model shows the patch at ``layer`` itself depends on the transformers version; read
        the block output with a forward hook when you need it.
        """
        positions = list(positions)

        def hook(module, inputs, output):
            tup = isinstance(output, tuple)
            h = output[0] if tup else output
            if h.shape[1] <= max(positions):
                return output
            h = h.clone()
            h[0, positions] = values.to(device=h.device, dtype=h.dtype)
            return (h,) + output[1:] if tup else h

        handle = self.blocks()[layer].register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    def continuation_logprob(self, ids, continuation):
        """Sum of token log-probabilities of ``continuation`` teacher-forced after ``ids``."""
        t = self.torch
        cont = self.tok(continuation, add_special_tokens=False, return_tensors="pt")["input_ids"]
        full = t.cat([ids, cont], 1).to(self.device)
        with t.no_grad():
            logp = self.model(input_ids=full).logits[0].float().log_softmax(-1)
        n = ids.shape[1]
        return float(sum(logp[n - 1 + i, int(tok)] for i, tok in enumerate(cont[0])))
