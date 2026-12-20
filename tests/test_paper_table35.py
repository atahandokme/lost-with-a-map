"""Table 35 (controller rescue by omission profile): population and frozen bootstrap.

The profile step writes one row per missing slot of every omission-only turn. Rows whose reference value is
dontcare are not omissions under the corrected scorer and must not enter Table 35.
"""
import importlib.util
import json
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "lostmap/paper/scripts/breakpoint/rescue_summary.py"


def _module():
    spec = importlib.util.spec_from_file_location("rescue_summary", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RS = _module()


def _event(seed, t, slot, profile, gold):
    return {"seed": seed, "t": t, "slot": slot, "profile": profile, "gold": {slot: gold}}


def _rescue(seed, t, slot, profile, rescued):
    return {"seed": seed, "t": t, "slot": slot, "profile": profile, "rescued": rescued}


def test_dontcare_reference_rows_are_not_omissions():
    events = [_event(1, 0, "area", "DEPLOYMENT", "north"), _event(1, 0, "food", "DEPLOYMENT", "dontcare"),
              _event(2, 1, "parking", "BINDING", "yes")]
    rescue = [_rescue(1, 0, "area", "DEPLOYMENT", 1), _rescue(1, 0, "food", "DEPLOYMENT", 1), _rescue(2, 1, "parking", "BINDING", 0)]
    kept = RS.eligible(events, rescue)
    assert [(r["seed"], r["slot"]) for r in kept] == [(1, "area"), (2, "parking")]


def test_rescue_rows_must_follow_the_events():
    with pytest.raises(AssertionError):
        RS.eligible([_event(1, 0, "area", "DEPLOYMENT", "north")], [_rescue(1, 0, "food", "DEPLOYMENT", 1)])


DATASET = os.environ.get("LOSTMAP_DATASET")


@pytest.mark.skipif(not DATASET or not Path(DATASET).is_dir(), reason="set LOSTMAP_DATASET to a local copy of the dataset")
def test_table35_from_the_released_rows_and_frozen_order():
    import pyarrow.parquet as pq

    frozen = json.loads((Path(DATASET) / "manifests/table35_bootstrap.json").read_text())
    rows = pq.read_table(Path(DATASET) / "omission_profiles/diagnostics.parquet").to_pylist()
    assert len(rows) == 1241
    by_model = {m: [{"seed": r["goal_id"], "t": r["turn"], "slot": r["slot"], "profile": r["profile"].upper(),
                     "rescued": int(bool(r["sac_restored"]))} for r in rows if r["model"] == m]
                for m in frozen["checkpoint_order"]}
    for m, rs in by_model.items():
        assert sorted({r["seed"] for r in rs if r["profile"] in ("BINDING", "DEPLOYMENT")}) == frozen["within_checkpoint_goal_order"][m]
    assert sorted({str(r["seed"]) for rs in by_model.values() for r in rs if r["profile"] in ("BINDING", "DEPLOYMENT")}) == frozen["shared_goal_order"]
    res = RS.table35(by_model)["pooled"]
    want = frozen["expected"]
    assert (res["BINDING"]["rescued"], res["BINDING"]["n"]) == (26, 66) == (want["binding"]["rescued"], want["binding"]["n"])
    assert (res["DEPLOYMENT"]["rescued"], res["DEPLOYMENT"]["n"]) == (584, 635)
    assert round(res["DEPLOYMENT"]["rate"], 3) == 0.920 and round(res["D-B"][0], 3) == 0.526
    close = lambda a, b: all(abs(x - y) < 1e-6 for x, y in zip(a, b))
    assert close(res["D-B"][1:], want["deployment_minus_binding"]["ci95_goals_within_checkpoints"])
    assert close(res["D-B_shared_goal"][1:], want["deployment_minus_binding"]["ci95_shared_goals"])
    assert [round(x, 3) for x in res["D-B"][1:]] == [0.331, 0.678] and [round(x, 3) for x in res["D-B_shared_goal"][1:]] == [0.309, 0.678]


def test_strict_eligibility_drops_turns_whose_stated_values_are_not_exact():
    """The sensitivity of Appendix D.2: a turn stays only if every stated draft value equals the reference exactly."""
    events = [dict(_event(1, 0, "area", "DEPLOYMENT", "north"), gold={"area": "north", "internet": "yes"}, emitted_vals={"internet": "yes"}),
              dict(_event(2, 0, "area", "BINDING", "south"), gold={"area": "south", "internet": "yes"}, emitted_vals={"internet": "free wifi"})]
    rescue = [_rescue(1, 0, "area", "DEPLOYMENT", 1), _rescue(2, 0, "area", "BINDING", 0)]
    assert [r["seed"] for r in RS.eligible(events, rescue)] == [1, 2]
    assert [r["seed"] for r in RS.eligible(events, rescue, strict=True)] == [1]


@pytest.mark.skipif(not DATASET or not Path(DATASET).is_dir(), reason="set LOSTMAP_DATASET to a local copy of the dataset")
def test_table24_and_25_from_the_released_rows_and_frozen_order():
    """Every slot-forcing cell of Tables 24 and 25, rebuilt with the frame of s53_analyze.py and the frozen goal order."""
    import collections
    import numpy as np
    import pyarrow.parquet as pq

    frozen = json.loads((Path(DATASET) / "manifests/slot_forcing_bootstrap.json").read_text())
    rows = pq.read_table(Path(DATASET) / "omission_profiles/diagnostics.parquet").to_pylist()
    name = {"STRUCTURE": "Structure", "AMBIGUOUS": "Ambiguous", "BINDING": "Binding", "DEPLOYMENT": "Deployment"}
    pct = lambda o: (float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5)))
    for m, cells in frozen["goal_order"].items():
        rng, kept = np.random.default_rng(frozen["seed"]), {}
        for p in frozen["cell_order"]:
            d = [r for r in rows if r["model"] == m and r["profile"] == name[p] and r["forcing_available"]]
            by = collections.defaultdict(list)
            for r in d:
                by[r["goal_id"]].append(int(r["forcing_repaired"]))
            arr = [np.array(by[g], float) for g in cells[p]]
            draws = [np.concatenate([arr[i] for i in rng.integers(0, len(arr), len(arr))]).mean() for _ in range(frozen["draws"])]
            want = frozen["expected"][m][p]
            assert len(d) == want["n"] and abs(np.mean([v for g in by for v in by[g]]) - want["repair"]) < 1e-6
            assert all(abs(x - y) < 1e-6 for x, y in zip(pct(draws), want["ci95"])), (m, p)
            kept[p] = by
        goals = sorted(set(kept["DEPLOYMENT"]) | set(kept["STRUCTURE"]))
        diffs = []
        for _ in range(frozen["draws"]):
            idx = rng.integers(0, len(goals), len(goals))
            a = [v for i in idx for v in kept["DEPLOYMENT"].get(goals[i], [])]
            b = [v for i in idx for v in kept["STRUCTURE"].get(goals[i], [])]
            if a and b:
                diffs.append(np.mean(a) - np.mean(b))
        assert all(abs(x - y) < 1e-6 for x, y in zip(pct(diffs), frozen["expected"][m]["DEPLOYMENT-STRUCTURE"]["ci95"])), m
    q7 = frozen["expected"]["qwen7b"]["BINDING"]
    assert (q7["n"], q7["goals"], [round(x, 3) for x in q7["ci95"]]) == (24, 13, [0.077, 0.4])        # Table 24
