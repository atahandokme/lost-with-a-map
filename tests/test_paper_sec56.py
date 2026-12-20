"""Sections 5 and 6: step tables, input placement, repair criteria and helpers. CPU only, no model.

Tests that need the dataset's manifests run when LOSTMAP_DATASET points at a local copy; otherwise
they are skipped.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from lostmap import figures
from lostmap.paper import closed_loop_inputs as I
from lostmap.paper import section5, section6

SCRIPTS = Path(section5.__file__).parent / "scripts"
DATASET = os.environ.get("LOSTMAP_DATASET")
needs_dataset = pytest.mark.skipif(not (DATASET and Path(DATASET).is_dir()), reason="set LOSTMAP_DATASET to a local copy")


@pytest.mark.parametrize("mod", [section5, section6])
def test_steps_are_well_formed(mod):
    names = [s["name"] for s in mod.STEPS]
    assert len(names) == len(set(names))
    for s in mod.STEPS:
        assert (SCRIPTS / s["script"]).exists(), s["script"]
        for mode in s.get("modes", ("smoke", "full")):
            args = [a.format(model="qwen7b") for a in s[mode]]          # what the launcher does
            assert all("{model}" not in a for a in args)
        for key in ("makes", "makes_smoke", "makes_full", "needs"):
            for m in s.get(key) or []:
                assert "{shard}" not in m.format(model="qwen7b")


@pytest.mark.parametrize("mod", [section5, section6])
def test_modes_and_outputs(mod):
    for s in mod.STEPS:
        assert set(s.get("modes", ("smoke", "full"))) <= {"smoke", "full"}
        for mode in s.get("modes", ("smoke", "full")):
            assert s.get(mode) is not None and isinstance(s.get(f"makes_{mode}", s.get("makes", [])), list)
    assert all(s["script"] != "skip_step.py" for s in mod.STEPS)


def test_paraphrase_steps_are_optional_and_cache_only():
    para = [s for s in section6.STEPS if s["name"].startswith("paraphrase_")]
    assert para and all(s.get("optional") for s in para)
    runs = [s for s in para if "smoke" in s.get("modes", ("smoke", "full"))]
    assert runs and all("cache" in s["smoke"] and "cache" in s["full"] for s in runs)
    assert not any("api" in s.get(m, []) for s in section6.STEPS for m in ("smoke", "full"))


def test_run_lists_without_mutating_steps():
    import copy
    from lostmap import run
    before = copy.deepcopy([section5.STEPS, section6.STEPS])
    for n in (5, 6):
        for mode in ("smoke", "full"):
            run.run_section(n, preset="qwen7b", mode=mode, dry_run=True)
    assert [section5.STEPS, section6.STEPS] == before


def test_table1_arm_ids_match_the_table_builder():
    ids = {s["makes_full"][0].split("/")[-2] for s in section6.STEPS
           if s["name"] in ("base", "sac_c", "sac_p", "sac_b", "oracle", "pdst_k0", "pdst_k5", "pdst_k10", "t5dst")}
    assert ids == set(figures.ARM_NAMES)
    para = {s["makes_full"][0].split("/")[-2] for s in section6.STEPS if s["name"] in ("paraphrase_base", "paraphrase_sac_p")}
    assert para and not para & set(figures.ARM_NAMES)                    # never counted in Table 1


@needs_dataset
def test_goal_lists_from_the_dataset(tmp_path):
    I.place_database(tmp_path)
    assert I.place_goal_lists(tmp_path, DATASET)
    m6 = json.loads((tmp_path / "results/section6/MANIFEST_S6.json").read_text())
    assert (len(m6["s6test"]), len(m6["s6dev"])) == (1000, 1000)
    assert m6["hash"] == {"s6dev": I.LOGGED["s6dev"], "s6test": I.LOGGED["s6test"]}
    assert len(json.loads((tmp_path / "results/section6/MANIFEST_S6_DEV500.json").read_text())["dev500"]) == 500
    sb = json.loads((tmp_path / "results/source_binding_v2/MANIFESTS.json").read_text())
    assert (len(sb["test500"]), len(sb["dev"]), len(sb["test3000"])) == (500, 420, 3000)
    assert not set(sb["dev"]) & set(m6["s6test"] + m6["s6dev"]) and not set(sb["test500"]) & set(m6["s6test"])
    assert I.place_goal_lists(tmp_path, DATASET) == []                   # existing files are kept


@needs_dataset
def _copy(tmp, *names):
    for n in names:
        (tmp / "scripts" / n).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SCRIPTS / n, tmp / "scripts" / n)


def test_strict_and_listed_repair_criteria(tmp_path):
    _copy(tmp_path, "breakpoint/s53_strict.py", "scorer.py")
    rows = [  # one Structure omission repaired only under the listed-variant criterion, one Deployment repaired under both
        {"seed": 1, "t": 0, "slot": "internet", "phenotype": "OMISSION_ONLY", "profile": "STRUCTURE", "gold": {"internet": "yes"},
         "arms": {"FORCE_SLOT": {"exec": {"internet": "free wifi"}}}},
        {"seed": 2, "t": 0, "slot": "area", "phenotype": "OMISSION_ONLY", "profile": "DEPLOYMENT", "gold": {"area": "north"},
         "arms": {"FORCE_SLOT": {"exec": {"area": "north"}}}},
        {"seed": 3, "t": 0, "slot": "area", "phenotype": "OMISSION_ONLY", "profile": "DEPLOYMENT", "gold": {"area": "dontcare"},
         "arms": {"FORCE_SLOT": {"exec": {}}}},                          # not an omission: dontcare is no constraint
    ]
    d = tmp_path / "results/section53/full/m"; d.mkdir(parents=True)
    (d / "s53_omex_shard0of1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out.json"
    subprocess.run([sys.executable, str(tmp_path / "scripts/breakpoint/s53_strict.py"), "m", "--out", str(out)], check=True, capture_output=True)
    rep = json.loads(out.read_text())["per_model"]["m"]["repairs"]
    assert rep["STRUCTURE"] == {"omissions": 1, "listed": 1, "strict": 0}
    assert rep["DEPLOYMENT"] == {"omissions": 1, "listed": 1, "strict": 1}


def test_run_shards_skips_existing_outputs(tmp_path):
    _copy(tmp_path, "run_shards.py")
    (tmp_path / "scripts/touch.py").write_text("import sys, pathlib; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])\n")
    (tmp_path / "s1.txt").write_text("kept")
    cmd = [sys.executable, str(tmp_path / "scripts/run_shards.py"), "--script", "touch.py", "--nshard", "3", "--out", str(tmp_path / "s{shard}.txt"),
           "--", str(tmp_path / "s{shard}.txt"), "{shard}of{nshard}"]
    subprocess.run(cmd, check=True, capture_output=True)
    assert [(tmp_path / f"s{i}.txt").read_text() for i in range(3)] == ["0of3", "kept", "2of3"]


def test_place_file_never_overwrites(tmp_path):
    _copy(tmp_path, "place_file.py")
    (tmp_path / "a").write_text("new"); (tmp_path / "b").write_text("old")
    r = subprocess.run([sys.executable, str(tmp_path / "scripts/place_file.py"), str(tmp_path / "a"), str(tmp_path / "b")], capture_output=True, text=True)
    assert r.returncode != 0 and (tmp_path / "b").read_text() == "old"


def test_every_packaged_script_parses():
    import ast
    bad = []
    for f in sorted(SCRIPTS.rglob("*.py")):
        try:
            ast.parse(f.read_text())
        except SyntaxError as err:
            bad.append(f"{f.relative_to(SCRIPTS)}: {err}")
    assert not bad, bad
