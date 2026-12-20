"""State-Action Controller (Appendix E.1), omission profiles (Appendix D.1) and the Figure 1 case."""
import json

import pytest

from lostmap import demo, profiles
from lostmap.controller import OPERATING_POINTS, Controller
from lostmap.query import Database, parse_query
from lostmap.scoring import score_query

DB = Database()
FX = json.loads((demo.FIXTURES / "hotel_example.json").read_text())
P = FX["recorded"]["slot_probabilities"]
SACP = Controller.named("SAC-P", db=DB)
FLAT = {"food": .5, "pricerange": .5, "area": .5, "name": .5}       # between the thresholds: propose nothing


# ---- the Figure 1 case (Qwen-7B-IT, saved turn)
def test_figure1_slot_forcing_repairs_wifi_but_not_the_whole_query():
    h = demo.hotel_example()
    assert h["draft"]["exact"] == 0 and sorted(h["missing"]) == ["internet", "type"]
    assert h["forcing"]["slot_repaired"] and h["forcing"]["exact"] == 0 and h["forcing"]["still_missing"] == ["type"]
    assert h["profile"] == "Deployment"


def test_figure1_sac_restores_both_fields():
    h = demo.hotel_example()
    assert sorted(h["sac"]["added"]) == ["internet", "type"] and h["sac"]["deleted"] == []
    assert h["sac"]["executed"] == "domain: hotel; type: hotel; internet: yes; stars: 4"
    assert h["sac"]["exact"] == 1 and h["sac"]["db_equivalent"] == 1


def test_controller_never_reads_reference_labels():
    """Changing the hidden reference changes the scores, never the edit."""
    before = demo.hotel_example()["sac"]
    after = demo.hotel_example(dict(FX, reference={"stars": "3", "internet": "no", "type": "guesthouse"}))["sac"]
    assert after["executed"] == before["executed"] and after["added"] == before["added"]
    assert after["exact"] == 0 and before["exact"] == 1
    assert "reference" not in Controller.edit.__code__.co_varnames


# ---- thresholds
def test_operating_points():
    assert OPERATING_POINTS == {"SAC-C": (0.90, 0.30), "SAC-P": (0.70, 0.50), "SAC-B": (0.50, 0.50)}


def test_addition_needs_p_above_tau_add_and_deletion_p_below_tau_del():
    window = ["User: I want a cheap restaurant ."]
    tie_add = SACP.edit("domain: restaurant", window, {**FLAT, "pricerange": 0.70})
    assert tie_add.added == [] and not tie_add.changed                              # p == .70 is not an addition
    assert SACP.edit("domain: restaurant", window, {**FLAT, "pricerange": 0.7001}).added == ["pricerange"]
    draft = "domain: restaurant; area: north"
    assert SACP.edit(draft, ["User: hello"], {**FLAT, "area": 0.50}).deleted == []   # p == .50 is not a deletion
    assert SACP.edit(draft, ["User: hello"], {**FLAT, "area": 0.4999}).deleted == ["area"]
    binary = Controller.named("SAC-B", db=DB)
    assert not binary.edit(draft, ["User: hello"], {**FLAT, "area": 0.50}).changed   # an exact tie keeps the draft


def test_profile_thresholds_differ_from_controller_thresholds():
    assert profiles.structural_signal(0.70) == "active" and profiles.assign(0.70, 1.0) == "Deployment"
    assert SACP.edit("domain: hotel", ["User: I need wifi ."], {s: (0.70 if s == "internet" else 0.5) for s in P}).added == []


# ---- safeguards
def test_abstains_on_an_invalid_domain():
    e = SACP.edit("domain: train; destination: london", ["User: a train to london"], {})
    assert e.abstained == "invalid_native_domain" and e.executed == "domain: train; destination: london" and not e.changed
    assert SACP.edit("I am not sure what you mean", ["User: hi"], {}).abstained == "invalid_native_domain"


def test_protect_cancels_a_deletion_the_user_supports():
    low = {**FLAT, "area": 0.05}
    e = SACP.edit("domain: restaurant; area: north", ["User: Something in the north please ."], low)
    assert e.vetoed == ["area"] and e.deleted == [] and not e.changed
    unsupported = SACP.edit("domain: restaurant; area: Cambridge", ["User: I am visiting Cambridge , can you find a restaurant ?"], low)
    assert unsupported.deleted == ["area"] and unsupported.executed == "domain: restaurant"
    no_veto = Controller(0.70, 0.50, db=DB, protect=False).edit("domain: restaurant; area: north", ["User: Something in the north please ."], low)
    assert no_veto.deleted == ["area"]


def test_dontcare_evidence_is_compiled_as_omission():
    window = ["User: I do n't care about the price range ."]
    e = SACP.edit("domain: restaurant", window, {**FLAT, "pricerange": 0.95})
    assert e.sources["pricerange"].endswith("dontcare_omitted") and "pricerange" not in parse_query(e.executed)[1]


def test_addition_without_user_evidence_is_skipped():
    e = SACP.edit("domain: restaurant", ["User: I am hungry ."], {**FLAT, "food": 0.99})
    assert e.added == [] and not e.changed


def test_value_is_replaced_only_after_a_later_update_cue():
    draft = "domain: restaurant; pricerange: cheap"
    updated = ["User: A cheap restaurant please .", "System: Sure .", "User: Actually , make it moderate ."]
    assert SACP.edit(draft, updated, FLAT).executed == "domain: restaurant; pricerange: moderate"
    no_cue = ["User: A cheap restaurant please .", "System: Sure .", "User: Is there a moderate one ?"]
    assert not SACP.edit(draft, no_cue, FLAT).changed


def test_illegal_draft_field_for_the_domain_is_dropped_on_compile():
    e = SACP.edit("domain: restaurant; food: thai; stars: 4", ["User: thai food please ."], FLAT)
    assert e.executed == "domain: restaurant; food: thai"
    assert score_query(e.executed, "restaurant", {"food": "thai"}, DB)["exact"] == 1


# ---- ordered profile rule
@pytest.mark.parametrize("p, z, tau, profile", [
    (0.30, 12.0, 0.0, "Structure"),          # inactive first, whatever the margin
    (0.29, None, 0.0, "Structure"),
    (0.50, 12.0, 0.0, "Ambiguous"),          # uncertain activity
    (0.90, None, 0.0, "Ambiguous"),          # no margin
    (0.90, 1.0, 2.5, "Ambiguous"),           # inside the margin band (OLMo-7B-IT threshold)
    (0.90, -0.1, 0.0, "Binding"),
    (0.90, -3.0, 2.5, "Binding"),
    (0.90, 0.0, 0.0, "Deployment"),          # a zero margin is not a competitor decisively favored
    (0.70, 15.0, 0.0, "Deployment"),
    (0.90, -2.5, 2.5, "Deployment"),         # exactly -tau: not below it
])
def test_profile_rule_is_applied_in_order(p, z, tau, profile):
    assert profiles.assign(p, z, tau) == profile


def test_margin_thresholds_per_checkpoint():
    assert profiles.TAU_Z["olmo7b"] == 2.5 and all(v == 0.0 for k, v in profiles.TAU_Z.items() if k != "olmo7b")


# ------------------------------------------------------------------ a probe belongs to one checkpoint
def _probe_files(tmp_path, meta):
    import json
    import numpy as np
    L, d = 3, 3584
    np.savez(tmp_path / "p.npz", MU=np.zeros((L, d), np.float32), SD=np.ones((L, d), np.float32),
             W_S=np.zeros((L, d, 8), np.float32), B_S=np.zeros((L, 8), np.float32))
    (tmp_path / "p.json").write_text(json.dumps({"meta": meta}))
    (tmp_path / "cal.json").write_text(json.dumps({"S": {"layer": 2, "platt": [1.0, 0.0]}}))
    return tmp_path / "p.npz", tmp_path / "cal.json"


def test_probe_is_refused_for_another_model_and_without_metadata(tmp_path, monkeypatch):
    import pytest
    from lostmap import probes
    monkeypatch.delenv("LOSTMAP_MODEL_PATH_QWEN7B", raising=False)
    npz, cal = _probe_files(tmp_path, probes.fit_identity("qwen7b"))
    p = probes.SlotPresenceProbe.from_pipeline(npz, cal)
    p.check_model("qwen7b")                                   # the model it was fit on
    p.check_model("Qwen/Qwen2.5-7B-Instruct")
    with pytest.raises(ValueError, match="fit on qwen7b"):
        p.check_model("llama8b")
    with pytest.raises(SystemExit):
        probes.check_probe_file(npz, "mistral7b")
    bare, cal = _probe_files(tmp_path, {})
    with pytest.raises(ValueError, match="does not record"):
        probes.SlotPresenceProbe.from_pipeline(bare, cal).check_model("qwen7b")


def test_probe_is_refused_when_the_weights_behind_the_name_change(tmp_path, monkeypatch):
    """A probe fit on the pinned Qwen-7B-IT is refused once LOSTMAP_MODEL_PATH_QWEN7B points at
    another copy of the same width, and a copy of another shape is refused by the registry."""
    import json
    import pytest
    from lostmap import probes, registry
    monkeypatch.delenv("LOSTMAP_MODEL_PATH_QWEN7B", raising=False)
    npz, _ = _probe_files(tmp_path, probes.fit_identity("qwen7b"))
    same_width = tmp_path / "other_7b"
    same_width.mkdir()
    (same_width / "config.json").write_text(json.dumps({"num_hidden_layers": 28, "hidden_size": 3584}))
    monkeypatch.setenv("LOSTMAP_MODEL_PATH_QWEN7B", str(same_width))
    with pytest.raises(SystemExit, match="refit"):
        probes.check_probe_file(npz, "qwen7b")
    small = tmp_path / "qwen_1_5b"
    small.mkdir()
    (small / "config.json").write_text(json.dumps({"num_hidden_layers": 28, "hidden_size": 1536}))
    monkeypatch.setenv("LOSTMAP_MODEL_PATH_QWEN7B", str(small))
    with pytest.raises(ValueError, match="does not match registry model qwen7b"):
        registry.resolve("qwen7b")


def test_a_cache_folder_of_a_registry_model_resolves_to_its_entry(tmp_path):
    import json
    from lostmap import registry
    snap = tmp_path / "models--Qwen--Qwen2.5-7B-Instruct" / "snapshots" / "a09a35458c702b33eeacc393d103063234e8bc28"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"num_hidden_layers": 28, "hidden_size": 3584}))
    path, revision, entry = registry.resolve(str(snap))
    assert entry["name"] == "Qwen-7B-IT" and revision.startswith("a09a3545") and registry.key_of(str(snap)) == "qwen7b"


def test_a_cache_folder_of_another_model_is_refused_under_a_registry_name(tmp_path, monkeypatch):
    import json
    import pytest
    from lostmap import registry
    base = tmp_path / "models--Qwen--Qwen2.5-7B" / "snapshots" / "d149729398750b98c0af14eb82c78cfe92750796"
    base.mkdir(parents=True)
    (base / "config.json").write_text(json.dumps({"num_hidden_layers": 28, "hidden_size": 3584}))
    monkeypatch.setenv("LOSTMAP_MODEL_PATH_QWEN7B", str(base))
    with pytest.raises(ValueError, match="is a copy of Qwen/Qwen2.5-7B"):
        registry.resolve("qwen7b")


def test_a_refused_model_path_is_one_line_on_the_command_line(tmp_path, monkeypatch, capsys):
    import json
    from lostmap import cli
    small = tmp_path / "qwen_1_5b"
    small.mkdir()
    (small / "config.json").write_text(json.dumps({"num_hidden_layers": 28, "hidden_size": 1536}))
    monkeypatch.setenv("LOSTMAP_MODEL_PATH_QWEN7B", str(small))
    assert cli.main(["binding", "--model", "qwen7b", "--fixture", "--output", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("lostmap: ") and "does not match registry model qwen7b" in err[0]
