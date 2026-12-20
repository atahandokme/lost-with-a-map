"""Appendix analyses added to the section pipelines: Table 15, the checks of Appendices C.2, D.1 and D.2, and the wiring
of Tables 41 and 43. CPU only, no model.

The dataset tests run when LOSTMAP_DATASET points at a local copy; the slot-forcing test also needs scikit-learn.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from lostmap import binding
from lostmap.paper import section3, section4, section5, section6

SCRIPTS = Path(section3.__file__).parent / "scripts"
DATASET = os.environ.get("LOSTMAP_DATASET")
needs_dataset = pytest.mark.skipif(not (DATASET and Path(DATASET).is_dir()), reason="set LOSTMAP_DATASET to a local copy")
M6 = ["qwen7b", "llama8b", "mistral7b", "olmo7b", "olmo32b", "qwen72b"]


def _run(*args, cwd=None):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=cwd)
    assert r.returncode == 0, r.stderr
    return r


def _item(i, slot, current, stale):
    return {"split": "test", "member": "AB"[i % 2], "slot": slot, "current": current, "stale": stale}


def test_repeated_slot_rules(tmp_path):
    """Table 15 rules on two pairs: one query lists both candidates (current first), the other pair is clean."""
    items = [_item(0, "food", "chinese", "german"), _item(1, "food", "german", "chinese"),
             _item(2, "area", "north", "south"), _item(3, "area", "south", "north")]
    queries = ["domain: restaurant; food: chinese; food: german", "domain: restaurant; food: german",
               "domain: restaurant; area: north", "domain: restaurant; area: south"]
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    scored = [{"item_id": f"bind-test-{i // 2:04d}-{'ab'[i % 2]}", "query": q,
               "outcome": binding.classify(q, x["slot"], x["current"], x["stale"])} for i, (x, q) in enumerate(zip(items, queries))]
    (tmp_path / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scored))
    _run(SCRIPTS / "binding/repeated_slot.py", "--items", tmp_path / "items.jsonl", "--behavior", tmp_path / "scored.jsonl", "--out", tmp_path / "out.json")
    d = json.loads((tmp_path / "out.json").read_text())
    assert d["both_listed"] == 1 and d["pairs_kept"] == 1
    assert d["pair_accuracy_reported"] == 0.5 and d["pair_accuracy_conflicts_removed"] == 1.0
    assert d["pair_accuracy_first_occurrence"] == 1.0 and d["pair_accuracy_last_occurrence"] == 0.5
    scored[0]["outcome"] = "current_only"                                   # an outcome that disagrees with the query
    (tmp_path / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scored))
    r = subprocess.run([sys.executable, str(SCRIPTS / "binding/repeated_slot.py"), "--items", str(tmp_path / "items.jsonl"),
                        "--behavior", str(tmp_path / "scored.jsonl"), "--out", str(tmp_path / "out.json")], capture_output=True, text=True)
    assert r.returncode != 0 and "recomputed" in r.stderr


def test_binding_steps_that_need_model_behavior_come_last():
    names = [s["name"] for s in section3.STEPS]
    assert names[-2:] == ["binding_joint", "binding_repeats"]
    assert "binding/Qwen-7B-IT/items_scored.jsonl" in [n.format(model="qwen7b") for n in section3.STEPS[-1]["needs"]]


def test_repeated_key_check(tmp_path):
    (tmp_path / "scripts/phase4").mkdir(parents=True); shutil.copy(SCRIPTS / "phase4/repeated_key_check.py", tmp_path / "scripts/phase4/")
    d = tmp_path / "results/phase4/stale_source"; d.mkdir(parents=True)
    twin = lambda q, ok=True: {"eligible": ok, "query_text": q, "binding_value": "north", "stale_value": "south"}
    pairs = [{"slot": "area", "stale": twin("area: north; area: south"), "current": twin("area: north")},
             {"slot": "area", "stale": twin("area: south; area: south"), "current": twin("area: north", ok=False)}]
    (d / "p4_m_TARGET_MASK_shard0of1.json").write_text(json.dumps({"pairs": pairs}))
    _run(tmp_path / "scripts/phase4/repeated_key_check.py", "--models", "m", "--out", tmp_path / "out.json")
    r = json.loads((tmp_path / "out.json").read_text())["m"]
    assert r["arms"]["TARGET_MASK"] == {"queries": 3, "slot_repeated": 2, "both_candidates": 1}
    assert r["contrast_arms_max"] == {"queries_with_both_candidates": 1, "queries": 3, "arm": "TARGET_MASK"}
    empty = subprocess.run([sys.executable, str(tmp_path / "scripts/phase4/repeated_key_check.py"), "--models", "none", "--out", str(tmp_path / "e.json")],
                           capture_output=True, text=True)
    assert empty.returncode != 0 and not (tmp_path / "e.json").exists()    # no outputs: the step fails instead of recording {}


def test_new_steps_are_wired():
    s4 = {s["name"]: s for s in section4.STEPS}; s5 = {s["name"]: s for s in section5.STEPS}; s6 = {s["name"]: s for s in section6.STEPS}
    assert "pairs_repeated_key" in s4 and "profile_boundaries" in s5 and "forcing_checks" in s5 and "failure_causes" in s6
    names5 = list(s5)
    assert names5.index("profiles") < names5.index("profile_boundaries") and names5.index("forcing_criteria") < names5.index("forcing_checks")
    md = [s for s in section6.STEPS if s["name"].startswith("md_")]
    assert [s["name"] for s in md] == ["md_population", "md_states_train", "md_states_dev", "md_states_test", "md_fit", "md_text_fit", "md_select",
                                       "md_eval", "md_t5_data", "md_t5_train", "md_t5_decode", "md_pdst_k0", "md_pdst_k10", "md_report"]
    assert all(s.get("optional") for s in md)                               # GPU hours: run only when named
    assert [n.format(model="qwen7b") for n in s6["md_states_train"]["makes_full"]][-1] == "data/multidomain/qwen7b/train_shard7of8.json"


@needs_dataset
def test_profile_boundaries_from_the_dataset(tmp_path):
    """Appendix D.1: no tie at a threshold decides a profile."""
    _run(SCRIPTS / "breakpoint/profile_boundaries.py", *M6, "llama70b", "--dataset", DATASET, "--out", tmp_path / "pb.json")
    p = json.loads((tmp_path / "pb.json").read_text())["pooled"]
    assert p["omissions"] == 1241 and p["posterior_exactly_.70"] == 0 and p["posterior_exactly_.30"] == 0
    assert p["margin_at_minus_tau"] == 0 and p["margin_at_plus_tau"] == 0
    assert p["margin_exactly_0"] == 2 and p["margin_0_decided_by_posterior"] == 2
    assert p["binding_or_deployment_at_or_below_.70"] == 0


@needs_dataset
def test_forcing_checks_from_the_dataset(tmp_path):
    """Appendix D.2: repair by margin sign, out-of-fold AUROC with and without the probe, database losses (Llama-8B-IT)."""
    pytest.importorskip("sklearn")
    _run(SCRIPTS / "breakpoint/forcing_checks.py", *M6, "--dataset", DATASET, "--out", tmp_path / "fc.json")
    d = json.loads((tmp_path / "fc.json").read_text())
    assert d["forced_omissions"] == 1077
    assert d["repair_by_margin"] == {"nonnegative": [787, 998], "negative": [13, 79]}
    pa = d["probe_adds_to_margin"]
    assert [round(pa[k]["auroc"], 3) for k in ("margin", "margin + probe", "probe", "checkpoint only")] == [0.863, 0.863, 0.709, 0.710]
    assert [round(x, 3) for x in pa["margin + probe minus margin"]["auroc"]] == [0.001, -0.003, 0.004]
    s = d["database"]["llama8b"]["STRUCTURE"]
    assert (s["omissions"], s["lost"], s["gained"], round(s["change"], 3)) == (25, 9, 1, -0.32)


def test_forcing_checks_on_a_small_work_directory(tmp_path):
    """A smoke-sized run: margin split and database counts are reported; cross-validation is skipped, not failed."""
    for f in ("breakpoint/forcing_checks.py", "breakpoint/s53_strict.py", "scorer.py"):
        (tmp_path / "scripts" / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy(SCRIPTS / f, tmp_path / "scripts" / f)
    arm = lambda ex, db: {"exec": ex, "db_equiv": db}
    rows = [{"seed": 1, "t": 0, "slot": "area", "phenotype": "OMISSION_ONLY", "profile": "DEPLOYMENT", "gold": {"area": "north"}, "z_final": 2.0, "S_post": .9,
             "arms": {"NATIVE": arm({}, 0), "FORCE_SLOT": arm({"area": "north"}, 1)}},
            {"seed": 2, "t": 0, "slot": "internet", "phenotype": "OMISSION_ONLY", "profile": "BINDING", "gold": {"internet": "yes"}, "z_final": -3.0, "S_post": .8,
             "arms": {"NATIVE": arm({}, 1), "FORCE_SLOT": arm({"internet": "free wifi"}, 0)}},
            {"seed": 2, "t": 1, "slot": "area", "phenotype": "OMISSION_ONLY", "profile": "BINDING", "gold": {"area": "dontcare"}, "z_final": -3.0, "S_post": .8,
             "arms": {"NATIVE": arm({}, 1), "FORCE_SLOT": arm({}, 1)}}]            # dontcare: not an omission
    d = tmp_path / "results/section53/full/m"; d.mkdir(parents=True)
    (d / "s53_omex_shard0of1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    _run(tmp_path / "scripts/breakpoint/forcing_checks.py", "m", "--out", tmp_path / "fc.json")
    r = json.loads((tmp_path / "fc.json").read_text())
    assert r["forced_omissions"] == 2 and r["repair_by_margin"] == {"nonnegative": [1, 1], "negative": [1, 1]}   # free wifi is a listed variant of yes
    assert "skipped" in r["probe_adds_to_margin"]
    assert r["database"]["m"]["BINDING"] == {"omissions": 1, "repaired": 1, "lost": 1, "gained": 0, "change": -1.0}
