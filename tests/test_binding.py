"""Strict scoring of the preference-update test (Section 3.3)."""
import json

import pytest

from lostmap import binding

ITEMS = binding.load_items(fixture=True)
FOOD = ("food", "chinese", "german")


@pytest.mark.parametrize("query, outcome", [
    ("domain: restaurant; food: chinese", "current_only"),
    ("domain: restaurant; food: german", "other_only"),
    ("domain: restaurant; food: chinese; food: german", "both"),
    ("domain: restaurant; food: german; food: chinese", "both"),      # order never decides
    ("domain: restaurant; food: italian", "neither"),
    ("domain: restaurant; food: chinese; food: chinese", "current_only"),
    ("domain: hotel; cuisine: chinese", "current_only"),
])
def test_every_occurrence_of_the_slot_is_read(query, outcome):
    assert binding.classify(query, *FOOD) == outcome


def test_numeric_values_use_digit_boundaries():
    assert binding.classify("domain: hotel; stars: 4", "stars", "4", "3") == "current_only"
    assert binding.classify("domain: hotel; stars: 14", "stars", "4", "3") == "neither"


def test_fixture_pair_and_recorded_predictions():
    a, b = ITEMS
    assert a["history"] == b["history"] and a["closing_cue"] != b["closing_cue"]
    assert (a["correct_value"], b["correct_value"]) == ("chinese", "german") and a["candidates"] == b["candidates"]
    qwen = binding.read_predictions(binding.FIXTURES / "binding_predictions_qwen7b.jsonl")
    example = binding.read_predictions(binding.FIXTURES / "binding_predictions_example.jsonl")
    assert binding.score(ITEMS, qwen)[1]["pair_accuracy"] == 0.0 and binding.score(ITEMS, qwen)[1]["both_listed"] == 2
    assert binding.score(ITEMS, example)[1]["pair_accuracy"] == 1.0
    flipped = [dict(example[0]), {"item_id": example[1]["item_id"], "query": "domain: restaurant; food: chinese"}]
    assert binding.score(ITEMS, flipped)[1]["pair_accuracy"] == 0.0          # one wrong dialogue fails the pair


def test_a_pair_needs_both_dialogues():
    half = [{"item_id": ITEMS[0]["item_id"], "query": "domain: restaurant; food: chinese"},
            {"item_id": ITEMS[1]["item_id"], "query": "domain: restaurant; food: chinese"}]     # same answer twice
    records, summary = binding.score(ITEMS, half)
    assert summary["item_accuracy"] == 0.5 and summary["pair_accuracy"] == 0.0


def test_model_inputs_carry_no_labels():
    for x in binding.model_inputs(ITEMS):
        assert set(x) == {"item_id", "dialogue"}
    message = binding.user_message(ITEMS[0]["dialogue"])
    assert message.startswith("[DIALOGUE]\n") and "internet. Use" in message and "name. Use" not in message   # search prompt v1
    assert "correct" not in json.dumps(binding.model_inputs(ITEMS))


@pytest.mark.parametrize("predictions, word", [
    ([{"item_id": "bind-test-0000-a", "query": "x"}, {"item_id": "bind-test-0000-a", "query": "y"}, {"item_id": "bind-test-0000-b", "query": "z"}], "duplicate"),
    ([{"item_id": "bind-test-0000-a", "query": "x"}, {"item_id": "bind-test-0000-b", "query": "y"}, {"item_id": "nope", "query": "z"}], "unknown"),
    ([{"item_id": "bind-test-0000-a", "query": "x"}], "missing"),
])
def test_full_evaluation_rejects_bad_id_sets(predictions, word):
    with pytest.raises(SystemExit) as err:
        binding.score(ITEMS, predictions, complete=True)
    assert word in str(err.value)


def test_partial_run_is_labelled_incomplete():
    records, summary = binding.score(ITEMS, [{"item_id": "bind-test-0000-a", "query": "domain: restaurant; food: chinese"}], complete=False)
    assert summary["complete"] is False and summary["pairs_scored"] == 0 and len(records) == 1


def _three_pairs(monkeypatch):
    """Three copies of the fixture pair under new ids, standing in for a split."""
    items = []
    for n in range(3):
        for it in ITEMS:
            items.append(dict(it, item_id=f"{it['item_id']}-{n}", pair_id=f"{it['pair_id']}-{n}"))
    real = binding.load_items

    def fake(split="test", source=None, revision=None, limit_pairs=None, fixture=False):
        keep = items[:2 * limit_pairs] if limit_pairs else items
        return keep
    monkeypatch.setattr(binding, "load_items", fake)
    return items


def _run(tmp_path, preds, limit):
    from lostmap import cli
    path = tmp_path / "preds.jsonl"
    path.write_text("".join(json.dumps(p) + "\n" for p in preds))
    args = cli.parser().parse_args(["binding", "--predictions", str(path), "--limit-pairs", str(limit),
                                          "--output", str(tmp_path / "out")])
    assert args.fn(args) == 0
    return json.loads((tmp_path / "out" / "summary.json").read_text())


def test_limit_pairs_scores_the_first_pairs_of_a_full_predictions_file(tmp_path, monkeypatch):
    items = _three_pairs(monkeypatch)
    preds = [{"item_id": it["item_id"], "query": f"domain: restaurant; food: {it['correct_value']}"} for it in items]
    s = _run(tmp_path, preds, 1)
    assert s["pairs_scored"] == 1 and s["pair_accuracy"] == 1.0 and s["complete"] is False
    with pytest.raises(SystemExit, match="unknown"):                  # ids outside the split are still refused
        _run(tmp_path, preds + [{"item_id": "not-an-item", "query": ""}], 1)


def test_an_incomplete_pair_in_a_partial_run_does_not_crash(tmp_path, monkeypatch, capsys):
    items = _three_pairs(monkeypatch)
    s = _run(tmp_path, [{"item_id": items[0]["item_id"], "query": "domain: restaurant; food: chinese"}], 1)
    assert s["pairs_scored"] == 0 and s["pair_accuracy"] is None and s["complete"] is False
    assert "no pair has both items scored" in capsys.readouterr().out
