#!/usr/bin/env python
"""Architecture-agnostic backend for the belief-bindings experiments.

One interface for every model: build the prompt from the frozen system prompt plus the rendered
history as a single user message, tokenize with character offsets, run a forward pass that accepts a
custom 4D attention mask, and expose depth-normalized layer indices so positions and depths are
comparable across families.

Layer grid is frozen as depth fractions (0, .18, .36, .54, .71, .89), which reproduces the
0/5/10/15/20/25 grid used for Qwen2.5-Omni-7B and maps sensibly onto deeper models.
"""
import json
import os
import sys
from pathlib import Path
R = Path(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
from latent_geometry import paths as lg  # noqa
import importlib.util as iu

DEPTHS = (0.0, 0.18, 0.36, 0.54, 0.71, 0.89, 1.0)   # 1.0 maps to the last layer (amendment 1)
MODELS = {
    "omni":         {"path": "Qwen/Qwen2.5-Omni-7B",          "kind": "omni"},
    "qwen7b":       {"path": "Qwen/Qwen2.5-7B-Instruct",      "kind": "causal"},
    "qwen7b-base":  {"path": "Qwen/Qwen2.5-7B",               "kind": "causal"},
    "llama8b":      {"path": "meta-llama/Llama-3.1-8B-Instruct", "kind": "causal"},
    "llama8b-base": {"path": "meta-llama/Llama-3.1-8B",       "kind": "causal"},
    "mistral7b":    {"path": "mistralai/Mistral-7B-Instruct-v0.3", "kind": "causal"},
    "olmo7b": {"path": "allenai/OLMo-2-1124-7B-Instruct", "kind": "causal"},
    # large-scale entries shard across the visible GPUs; small entries keep the frozen single-GPU load
    # 8B spread over 4 A40s: same checkpoint and dtype as "llama8b", only the placement differs. Added for
    # long-context Snowball capture, where output_hidden_states over a ~70k-token prompt needs ~17GiB of
    # transient on top of weights and KV. The frozen "llama8b" entry is untouched.
    # 8B over 2 A40s: 88GiB total, enough headroom for Snowball's long-tail prompts (~100k tokens),
    # which OOM a single 44GiB card. Same checkpoint and dtype as "llama8b"; placement only.
    "llama8b_2gpu": {"path": "meta-llama/Llama-3.1-8B-Instruct", "kind": "causal", "device_map": "auto",
                     "max_memory": {0: "40GiB", 1: "40GiB"}},
    "llama8b_4gpu": {"path": "meta-llama/Llama-3.1-8B-Instruct", "kind": "causal", "device_map": "auto",
                     "max_memory": {0: "40GiB", 1: "40GiB", 2: "40GiB", 3: "40GiB"}},
    "qwen72b": {"path": "Qwen/Qwen2.5-72B-Instruct", "kind": "causal", "device_map": "auto",
                "max_memory": {0: "40GiB", 1: "40GiB", 2: "40GiB", 3: "40GiB"}},
    "llama70b": {"path": "meta-llama/Llama-3.1-70B-Instruct", "kind": "causal", "device_map": "auto",
                 "max_memory": {0: "40GiB", 1: "40GiB", 2: "40GiB", 3: "40GiB"}},
    "olmo32b": {"path": "allenai/OLMo-2-0325-32B-Instruct", "kind": "causal", "device_map": "auto",
                "max_memory": {0: "40GiB", 1: "40GiB"}},
    "mistral24b": {"path": "mistralai/Mistral-Small-24B-Instruct-2501", "kind": "causal", "device_map": "auto",
                   "max_memory": {0: "40GiB", 1: "40GiB"}},
}


def _registry_models():
    """The eight checkpoints of the paper as listed in the package registry (configs/models.yaml): Hub id or local
    directory (LOSTMAP_MODEL_PATH_<KEY>), pinned revision, and placement. One card loads exactly as the frozen
    single-GPU entries did (device_map="cuda"); more cards shard with 40 GiB per card, as in the paper's runs.
    Without the package on the import path the built-in table above is used unchanged (same Hub ids, no pin)."""
    try:
        from lostmap import registry
    except Exception:
        return {}
    out = {}
    for key, entry in registry.models().items():
        path, revision, _ = registry.resolve(key)
        cfg = {"path": path, "kind": "causal", "revision": revision}
        if int(entry.get("gpus", 1)) > 1:
            cfg["device_map"] = "auto"; cfg["max_memory"] = {i: "40GiB" for i in range(int(entry["gpus"]))}
        out[key] = cfg
    return out


MODELS.update(_registry_models())
CORE = ("qwen7b", "llama8b", "mistral7b")          # frozen core suite
BASE_CONTROLS = ("qwen7b-base", "llama8b-base")

def _sys_prompt():
    s = iu.spec_from_file_location("run_phase8b_dynamics", R / "scripts" / "run_phase8b_dynamics.py")
    m = iu.module_from_spec(s); sys.modules["run_phase8b_dynamics"] = m; s.loader.exec_module(m)
    return m.SYS_PROMPT

class Backend:
    def __init__(self, key):
        import torch
        self.key = key; self.cfg = MODELS[key]; self.kind = self.cfg["kind"]; self.torch = torch
        self.sys_prompt = _sys_prompt()
        if self.kind == "omni":
            sys.path.insert(0, str(lg.aux_code_root())); import extract_acts as ea
            self.model = ea.load_thinker(attn_implementation="sdpa"); self.model.eval()
            self.proc = ea.load_processor(); self.tok = self.proc.tokenizer
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            _rev = {"revision": self.cfg["revision"]} if self.cfg.get("revision") else {}
            self.tok = AutoTokenizer.from_pretrained(self.cfg["path"], **_rev)
            # device_map/max_memory come from the MODELS entry; every frozen entry omits both and so
            # loads exactly as before (device_map="cuda", no max_memory). Sharded entries set them.
            _dm = {"device_map": self.cfg.get("device_map", "cuda")}
            if self.cfg.get("max_memory") is not None: _dm["max_memory"] = self.cfg["max_memory"]
            # PLACEMENT ONLY. LIG_MAX_MEMORY retargets a sharded entry at a different card geometry
            # (llama70b's 4x40GiB A40 budget onto 3 H200s) without editing the registry. Unset -> byte-
            # identical behaviour. Checkpoint, dtype and every other load argument are unchanged.
            _mm = os.environ.get("LIG_MAX_MEMORY")
            if _mm: _dm["max_memory"] = {int(k): v for k, v in json.loads(_mm).items()}
            self.model = AutoModelForCausalLM.from_pretrained(self.cfg["path"], torch_dtype=torch.bfloat16,
                                                              attn_implementation="sdpa", **_dm, **_rev)
            self.model.eval(); self.proc = None
        cfg = self.model.config
        tcfg = getattr(cfg, "text_config", cfg)
        self.n_layers = getattr(cfg, "num_hidden_layers", None) or tcfg.num_hidden_layers
        self.hidden = getattr(cfg, "hidden_size", None) or tcfg.hidden_size
        self.layers = sorted({0} | {min(self.n_layers - 1, round(f * self.n_layers)) for f in DEPTHS[1:]})
        self.dtype = next(self.model.parameters()).dtype

    def chat(self, context_text):
        msgs = [{"role": "system", "content": [{"type": "text", "text": self.sys_prompt}]},
                {"role": "user", "content": [{"type": "text", "text": context_text}]}] if self.kind == "omni" else \
               [{"role": "system", "content": self.sys_prompt}, {"role": "user", "content": context_text}]
        if self.kind == "omni":
            return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:      # models without a system role or without a template
            return f"{self.sys_prompt}\n\n{context_text}\n"

    def encode(self, context_text, suffix=""):
        """Returns (input_ids [1,N], offset mapping into the full string, char offset of the context, L_b, full string).
        L_b is the token length of the prompt before `suffix`, so L_b - 1 is the pre-response position."""
        base = self.chat(context_text); full = base + suffix
        ids = self._ids(full)
        L_b = self._ids(base).shape[1]
        tk = self.tok(full, return_offsets_mapping=True, add_special_tokens=False)
        off = list(tk["offset_mapping"]) if list(tk["input_ids"]) == ids[0].tolist() else None
        try: c_off = base.index(context_text)
        except ValueError:                      # some templates strip the content
            c_off = base.index(context_text.strip())
        return ids, off, c_off, L_b, base

    def _ids(self, text):
        if self.kind == "omni":
            return self.proc(text=text, return_tensors="pt")["input_ids"]
        return self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]

    def causal_mask(self, N, device="cuda"):
        mn = self.torch.finfo(self.dtype).min
        return self.torch.triu(self.torch.full((1, 1, N, N), mn, device=device, dtype=self.dtype), diagonal=1), mn

    def forward(self, ids, mask4d=None, device="cuda"):
        """Forward with an optional custom 4D additive mask. Omni needs explicit 3D rope positions."""
        kw = {"input_ids": ids.to(device), "output_hidden_states": True}
        if mask4d is not None:
            kw["attention_mask"] = mask4d
            if self.kind == "omni":
                N = ids.shape[1]
                kw["position_ids"] = self.torch.arange(N, device=device).view(1, 1, N).expand(3, 1, N)
        with self.torch.no_grad():
            return self.model(**kw)

    def generate(self, ids, block=None, max_new=64, device="cuda", boost=None):
        """Greedy decoding with a key-value cache. `block` is a list of key positions that every
        query is prevented from attending to, which is the broad-scope mention block of E4.
        `boost` is (positions, delta): delta is added to the attention logits of those key positions
        at every query position and every step, the inverse of a block. Optional and off by default,
        so every experiment frozen before it is unaffected."""
        t = self.torch
        ids = ids.to(device); N = ids.shape[1]
        am = t.ones((1, N), dtype=t.long, device=device)
        if block: am[0, t.tensor(block, device=device)] = 0
        pos = t.arange(N, device=device).unsqueeze(0)
        dt = next(self.model.parameters()).dtype
        def mask4d(q_len, kv_len, q_off):
            neg = t.finfo(dt).min
            m = t.zeros((1, 1, q_len, kv_len), dtype=dt, device=device)
            idx = t.arange(kv_len, device=device).unsqueeze(0)
            qi = (t.arange(q_len, device=device) + q_off).unsqueeze(1)
            m = m.masked_fill((idx > qi).unsqueeze(0).unsqueeze(0), neg)
            if block: m[..., t.tensor(block, device=device)] = neg
            if boost:
                bp = [p for p in boost[0] if p < kv_len]
                if bp: m[..., t.tensor(bp, device=device)] += dt.to(t.float32) if False else boost[1]
            return m
        use4d = bool(boost)
        out_ids = []
        with t.no_grad():
            o = self.model(input_ids=ids, attention_mask=(mask4d(N, N, 0) if use4d else am),
                           position_ids=pos, use_cache=True)
            past = o.past_key_values
            for step in range(max_new):
                nxt = int(o.logits[0, -1].argmax())
                if nxt == self.tok.eos_token_id: break
                out_ids.append(nxt)
                am = t.cat([am, t.ones((1, 1), dtype=t.long, device=device)], 1)
                kv = N + step + 1
                o = self.model(input_ids=t.tensor([[nxt]], device=device),
                               attention_mask=(mask4d(1, kv, kv - 1) if use4d else am),
                               position_ids=t.tensor([[N + step]], device=device),
                               past_key_values=past, use_cache=True)
                past = o.past_key_values
        return self.tok.decode(out_ids, skip_special_tokens=True), len(out_ids) >= max_new

    def hs(self, out, layer):
        """Hidden state tensor at a layer index, 0 meaning the input embedding."""
        return out.hidden_states[0] if layer == 0 else out.hidden_states[layer + 1]

def load(key): return Backend(key)
