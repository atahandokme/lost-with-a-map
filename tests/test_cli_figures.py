"""Command line, registry, figures and the dataset (when a local copy is configured)."""
import json
import os

import pytest

from lostmap import cli, registry


def test_offline_demo_runs(capsys):
    assert cli.main(["demo", "--offline"]) == 0
    out = capsys.readouterr().out
    assert "domain: hotel; type: hotel; internet: yes; stars: 4" in out and "pair 1/1" in out and "pair 0/1" in out


def test_binding_fixture_scoring_from_a_predictions_file(tmp_path, capsys):
    from lostmap import binding

    path = binding.FIXTURES / "binding_predictions_example.jsonl"
    assert cli.main(["binding", "--predictions", str(path), "--fixture", "--output", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["scope"] == "fixture (one pair)" and summary["pair_accuracy"] == 1.0
    assert "fixture (one pair)" in capsys.readouterr().out


def test_registry_has_the_eight_checkpoints_and_the_table1_panel():
    models = registry.models()
    assert len(models) == 8 and all(len(m["revision"]) == 40 for m in models.values())
    assert registry.panel() == ["qwen7b", "llama8b", "mistral7b", "olmo7b", "olmo32b"]
    assert [k for k, m in models.items() if m["coverage"]["closed_loop"] == "full"] == registry.panel()
    assert models["llama70b"]["coverage"]["forcing"] is False and models["mistral24b"]["coverage"]["profiles"] is False
    path, revision, entry = registry.resolve("some/other-model")
    assert (path, revision, entry) == ("some/other-model", None, None)


def test_run_lists_steps_without_running(capsys):
    for section in (3, 4, 5, 6):
        assert cli.main(["run", "--section", str(section), "--list"]) == 0
    assert capsys.readouterr().out.strip()


def test_figures_from_saved_summaries(tmp_path):
    pytest.importorskip("matplotlib")
    assert cli.main(["figures", "--from", "paper", "--output", str(tmp_path)]) == 0
    assert (tmp_path / "figure2.pdf").stat().st_size > 5000 and (tmp_path / "figure3.pdf").stat().st_size > 5000
    table = (tmp_path / "table1.md").read_text()
    assert "| Base LM | .272 | .355 |" in table and "| SAC-P | .371 | .639 |" in table


def test_table1_means_are_recomputed_from_per_checkpoint_rows():
    from lostmap import figures, tables

    table = json.loads((figures.DATA / "table1.json").read_text())
    for arm, entry in table["arms"].items():
        assert sorted(entry["per_model"]) == sorted(registry.panel()) and all(r["goals"] == 1000 for r in entry["per_model"].values())
        mean = tables.panel_mean(entry["per_model"])
        assert all(abs(mean[c] - v) < 1e-12 for c, v in entry["mean"].items())
    assert round(table["arms"]["Base LM"]["mean"]["Exact"], 3) == 0.355 and round(table["arms"]["SAC-P"]["mean"]["Exact"], 3) == 0.639
    assert round(table["arms"]["Base LM"]["mean"]["TS"], 3) == 0.272 and round(table["arms"]["SAC-P"]["mean"]["TS"], 3) == 0.371


@pytest.mark.skipif(not os.environ.get("LOSTMAP_DATASET"), reason="set LOSTMAP_DATASET to a copy of the dataset")
def test_binding_pairs_split_is_complete():
    from lostmap import binding

    items = binding.load_items("test")
    assert len(items) == 960 and len({i["pair_id"] for i in items}) == 480 and len({i["item_id"] for i in items}) == 960
    for a, b in zip(items[0::2], items[1::2]):
        assert a["history"] == b["history"] and a["correct_value"] == b["other_value"] and a["dialogue"].endswith(a["closing_cue"])


def test_figure3c_from_a_small_run_without_some_profiles(tmp_path):
    """A smoke run can have no Binding or Deployment omission: Figure 3c shows gaps and lists them."""
    import json
    import math
    from lostmap import aggregate
    ev = tmp_path / "results" / "breakpoint_v2"
    ev.mkdir(parents=True)
    rows = [{"phenotype": "OMISSION_ONLY", "slot": s, "gold": {s: "yes"}, "profile": p}
            for s, p in (("internet", "structure"), ("parking", "structure"), ("type", "ambiguous"))]
    (ev / "EVENTS_qwen7b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    s53 = tmp_path / "results" / "section53"
    s53.mkdir(parents=True)
    cell = {"FORCE_SLOT": {"rep": 1.0, "lo": 1.0, "hi": 1.0}}
    (s53 / "S53_SUMMARY_full_qwen7b.json").write_text(json.dumps({"qwen7b": {"OMISSION_ONLY": {"STRUCTURE": cell, "AMBIGUOUS": cell}}}))
    values, missing = aggregate._figure3_panel_c(tmp_path, None)
    assert values is not None
    r = dict(zip(values["force_order"], values["force"]["Q7"]["r"]))
    assert r["Structure"] == 1.0 and math.isnan(r["Binding"]) and math.isnan(r["Deployment"])
    assert math.isnan(values["ds"][0])
    assert any("no Binding omissions" in m for m in missing)
    assert any("Deployment minus Structure" in m for m in missing)
