"""Sections 3 and 4 runners: step definitions, shard runner, hash check and smoke world (CPU, no model)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from lostmap import registry
from lostmap.paper import section3, section4

SCRIPTS = Path(section3.__file__).parent / "scripts"


@pytest.mark.parametrize("mod", [section3, section4])
def test_steps_resolve_for_every_registry_model(mod):
    names = [s["name"] for s in mod.STEPS]
    assert len(names) == len(set(names))
    for s in mod.STEPS:
        assert (SCRIPTS / s["script"]).exists(), s["script"]
        for model in registry.models():
            for key in ("smoke", "full", "needs", "makes"):
                for item in s.get(key, []):
                    text = item.format(model=model)
                    assert "{" not in text and "}" not in text, (s["name"], key, text)
                    if text.startswith("scripts/"):
                        assert (SCRIPTS / text[len("scripts/"):]).exists(), text


def test_layers_and_partition_follow_the_registry():
    for model, entry in registry.models().items():
        v = section3._values(model)
        assert v["layer"] == entry["analysis_layer"]
        assert v["patch_layer"] == round(0.18 * entry["layers"])
        assert set(section3.PARTITION[model]) == {"extract", "emit", "sgd", "blocking", "substitution", "pairs", "lags"}
    assert section3._values("qwen7b")["patch_layer"] == 5


def test_full_commands_use_the_paper_partition():
    step = next(s for s in section3.STEPS if s["name"] == "extract")
    args = [a.format(model="qwen7b") for a in step["full"]]
    assert args[:4] == ["--nshard", "8", "--shards", "0,1,2,3,4,5,6,7"]
    step = next(s for s in section4.STEPS if s["name"] == "blocking")
    args = [a.format(model="olmo7b") for a in step["full"]]
    assert args[:2] == ["--nshard", "8"] and "--limit" not in args
    smoke = [a.format(model="qwen7b") for a in step["smoke"]]
    assert smoke[:4] == ["--nshard", "4", "--shards", "0"] and smoke[-2:] == ["--limit", "24"]


def test_shard_runner_runs_and_skips(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text("import sys, pathlib\n"
                     "i = sys.argv[sys.argv.index('--shard') + 1]\n"
                     "pathlib.Path(sys.argv[1].replace('@', i)).write_text(' '.join(sys.argv[2:]))\n")
    (tmp_path / "out_1").write_text("done before")
    r = subprocess.run([sys.executable, str(SCRIPTS / "shards.py"), "--nshard", "3", "--shards", "0,1,2",
                        "--skip-if-exists", str(tmp_path / "out_@SHARD@"), "--", str(probe), str(tmp_path / "out_@")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "out_0").read_text() == "--shard 0 --nshard 3"
    assert (tmp_path / "out_1").read_text() == "done before"
    assert (tmp_path / "out_2").read_text() == "--shard 2 --nshard 3"


def test_hash_check(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("abc")
    good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    ok = subprocess.run([sys.executable, str(SCRIPTS / "hashcheck.py"), str(f), good], capture_output=True, text=True)
    assert ok.returncode == 0
    bad = subprocess.run([sys.executable, str(SCRIPTS / "hashcheck.py"), str(f), "0" * 64], capture_output=True, text=True)
    assert bad.returncode != 0 and "MISMATCH" in bad.stdout


def test_smoke_world_keeps_frozen_order(tmp_path):
    dat = tmp_path / "bs1_belief_state"
    (dat / "feat").mkdir(parents=True)
    rows = [{"step_id": f"{d}#{k}", "dialogue": d, "split": s, "k": k}
            for s, ds in (("train", ["A", "B", "C", "D"]), ("dev", ["E", "F"]), ("test", ["G"])) for d in ds for k in range(2)]
    (dat / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    frozen = {s: [r["step_id"] for r in reversed(rows) if r["split"] == s] for s in ("train", "dev", "test")}
    for s, ids in frozen.items():
        (dat / "feat" / f"{s}_ids.json").write_text(json.dumps(ids))
    env = {"LWAM_DATA": str(tmp_path), "PATH": "/usr/bin:/bin"}
    check = subprocess.run([sys.executable, str(SCRIPTS / "smoke_world.py"), "--check"], env=env, capture_output=True, text=True)
    assert check.returncode == 0, check.stderr
    r = subprocess.run([sys.executable, str(SCRIPTS / "smoke_world.py"), "--train", "2", "--dev", "1", "--test", "1"],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    kept = json.loads((dat / "feat" / "train_ids.json").read_text())
    assert len(kept) == 4 and kept == [i for i in frozen["train"] if i in kept]
    assert (dat / "steps.full.jsonl").exists()


def test_mode_guard_refuses_mixing(tmp_path):
    section3._mode_guard(tmp_path, "smoke")
    section3._mode_guard(tmp_path, "smoke")
    with pytest.raises(SystemExit):
        section3._mode_guard(tmp_path, "full")


def test_readout_tables_counts_and_blocking(tmp_path):
    script = SCRIPTS / "binding" / "readout_tables.py"
    rows = []
    for i in range(8):
        rows.append({"item_id": f"bind-test-{i // 2:04d}-{'ab'[i % 2]}", "pair_id": f"bind-test-{i // 2:04d}",
                     "cue_family": "correction" if i < 4 else "temporal", "recency_congruent": i % 2 == 1,
                     "readout_correct": i in (0, 1, 4)})
    rd = tmp_path / "readout.jsonl"
    rd.write_text("".join(json.dumps(r) + "\n" for r in rows))
    mb = tmp_path / "items_scored.jsonl"
    mb.write_text("".join(json.dumps({"item_id": r["item_id"], "correct": i in (0, 2, 3, 5)}) + "\n" for i, r in enumerate(rows)))
    out = tmp_path / "out.json"
    r = subprocess.run([sys.executable, str(script), "--readout", str(rd), "--behavior", str(mb), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text())
    assert d["readout"]["correction"] == {"n": 4, "k": 2, "acc": 0.5, "wilson95": d["readout"]["correction"]["wilson95"]}
    assert d["readout"]["correction_incongruent"]["n"] == 2
    j = d["joint"]["overall"]
    assert (j["rd_ok_mb_ok"], j["rd_ok_mb_wrong"], j["rd_wrong_mb_ok"], j["rd_wrong_mb_wrong"]) == (1, 2, 3, 2)
    assert j["P_mb_ok_given_rd_wrong"] == 3 / 5 and d["scope"] == "complete"
    missing = subprocess.run([sys.executable, str(script), "--readout", str(rd), "--behavior", str(tmp_path / "none.jsonl"),
                              "--out", str(out)], capture_output=True, text=True)
    assert missing.returncode != 0 and "lostmap binding" in missing.stderr
    step = next(s for s in section3.STEPS if s["name"] == "binding_joint")
    assert section3.STEPS[-2] is step                                       # binding_repeats, which needs the same file, is last
    assert "binding/Qwen-7B-IT/items_scored.jsonl" in [n.format(model="qwen7b") for n in step["needs"]]
