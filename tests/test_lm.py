"""Model adapter: the attention mask and the residual patch must really apply.

Uses a small local checkpoint. Set LOSTMAP_TEST_MODEL to a model directory or a cached Hub id
(for example Qwen/Qwen2.5-0.5B-Instruct); without it these tests are skipped. No download is
attempted.
"""
import os

import pytest

MODEL = os.environ.get("LOSTMAP_TEST_MODEL")
pytestmark = pytest.mark.skipif(not MODEL, reason="set LOSTMAP_TEST_MODEL to a small local checkpoint")


@pytest.fixture(scope="module")
def lm():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from lostmap.lm import LanguageModel

    return LanguageModel(MODEL, dtype="float32", device="cpu")


DIALOGUE = "User: I'd like a cheap restaurant in the north.\nSystem: What kind of food would you like?\nUser: I would prefer Italian."


def test_spans_and_decision_site(lm):
    ids, offsets, user_offset, n_prompt, prompt = lm.encode(DIALOGUE, suffix="domain: restaurant; pricerange:")
    assert offsets is not None and prompt[user_offset:user_offset + len(DIALOGUE)] == DIALOGUE
    start = user_offset + DIALOGUE.index("cheap")
    span = lm.token_span(offsets, start, start + len("cheap"))
    assert span and "cheap" in lm.tok.decode(ids[0, span]).lower()
    assert 0 < n_prompt < ids.shape[1]                         # the supplied prefix follows the decision site


def test_blocking_a_span_changes_later_states_only(lm):
    import torch

    ids, offsets, user_offset, n_prompt, _ = lm.encode(DIALOGUE)
    start = user_offset + DIALOGUE.index("cheap")
    span = lm.token_span(offsets, start, start + len("cheap"))
    clean, blocked = lm.forward(ids), lm.forward(ids, blocked=span)
    layer = lm.n_layers // 2
    a, b = lm.hidden(clean, layer)[0], lm.hidden(blocked, layer)[0]
    assert torch.allclose(a[:span[0]], b[:span[0]], atol=1e-4)                 # positions before the span are untouched
    assert (a[n_prompt - 1] - b[n_prompt - 1]).abs().max() > 1e-3              # the decision site is not


def test_patch_overwrites_one_layer_at_the_given_positions(lm):
    import torch

    ids = lm.encode(DIALOGUE)[0]
    layer, pos = 2, [5, 6]
    values = torch.zeros(len(pos), lm.hidden_size)
    seen = {}

    def read(module, inputs, output):                      # registered after the patch, so it sees the patched output
        seen["h"] = (output[0] if isinstance(output, tuple) else output).detach().clone()

    clean = lm.forward(ids)
    with lm.patch(layer, pos, values):
        handle = lm.blocks()[layer].register_forward_hook(read)
        patched = lm.forward(ids)
        handle.remove()
    assert torch.allclose(seen["h"][0, pos], values, atol=1e-6)                 # the block output was overwritten
    after = lm.hidden(patched, layer + 1)[0]
    assert (after - lm.hidden(clean, layer + 1)[0]).abs().max() > 1e-3          # and the next block computed on it
    again = lm.forward(ids)                                                     # the hook is removed afterwards
    assert torch.allclose(lm.hidden(again, layer + 1), lm.hidden(clean, layer + 1), atol=1e-5)


def test_generation_is_greedy_and_bounded(lm):
    from lostmap import prompts

    ids = lm.encode(prompts.search_user_message(DIALOGUE.split("\n"), "v2"), system=prompts.SEARCH_SYSTEM)[0]
    text, hit = lm.generate(ids, max_new=8)
    assert text == lm.generate(ids, max_new=8)[0] and len(lm.tok(text)["input_ids"]) <= 8 + 2


def test_unsupported_architecture_fails_clearly(lm, monkeypatch):
    from lostmap.lm import UnsupportedArchitecture

    import types

    monkeypatch.setattr(lm, "model", types.SimpleNamespace(model=object()))
    with pytest.raises(UnsupportedArchitecture):
        lm.blocks()
