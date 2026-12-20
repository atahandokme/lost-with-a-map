"""Inputs of the simulator-based experiments (Sections 5 and 6), placed in a work directory.

Everything here is written only when it is missing, so files a user placed by hand are kept.

* The MultiWOZ hotel, restaurant and attraction tables, from the copy shipped with the package.
* The goal lists, rebuilt from the dataset's ``manifests/simulator_goals.parquet`` in the exact
  form the experiment code reads (``results/phase5/universe``, ``results/section6/MANIFEST_S6*.json``,
  ``results/source_binding_v2/MANIFESTS.json``). Each list is checked against the hash recorded for
  it in ``manifests/goal_generator.json`` or against the hash the paper's runs logged.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

PACKAGE_DB = Path(__file__).resolve().parents[1] / "assets" / "multiwoz_db"
# Hashes the paper's runs recorded for the goal lists (sha256 of json.dumps of the id list).
LOGGED = {"s6test": "b1d3ff1ca00fa2e7d8c89eb1d9f146002e6994fdf097b6c6f715e6358b910cb6",
          "s6dev": "1cbfb0094b3929424ba76b0abe3dc6d708e2a615ca8474d368897fe0ff7ae70c",
          "test500": "4e402e323673731a9c8ac83d55d516d0158680925fdaab79f139614d302062b9",
          "test3000": "8f08f626a4b2472a5c1c7534b208fabbe2995423fccaf88709531fad62dcbce3"}


def _h(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def _write(path: Path, obj):
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return True


def place_database(work: Path):
    """Copy the package's tables into the work directory unless MultiWOZ was linked there (then its own db/ is used
    and nothing is written into the linked folder)."""
    dst = work / "data" / "raw" / "multiwoz22" / "db"
    if any(p.is_symlink() for p in (dst, dst.parent)):
        return
    dst.mkdir(parents=True, exist_ok=True)
    for f in PACKAGE_DB.glob("*_db.json"):
        if not (dst / f.name).exists():
            shutil.copy2(f, dst / f.name)


def place_goal_lists(work: Path, data=None):
    """Write the goal lists from the dataset manifest if they are not in the work directory yet."""
    targets = [work / "results/phase5/universe/universe_3000.json", work / "results/phase5/universe/universe_6000.json",
               work / "results/section6/universe_8000_positions_6000_7999.json", work / "results/section6/MANIFEST_S6.json",
               work / "results/section6/MANIFEST_S6_DEV500.json", work / "results/source_binding_v2/MANIFESTS.json"]
    if all(t.exists() for t in targets):
        return []
    import pyarrow.parquet as pq
    from lostmap import data as D

    rows = sorted(pq.read_table(D.file("manifests/simulator_goals.parquet", data)).to_pylist(), key=lambda r: r["position"])
    gen = json.loads(D.file("manifests/goal_generator.json", data).read_text())
    goal = lambda r: {"seed": r["goal_id"], "domain": r["domain"], "info": {c["slot"]: c["value"] for c in r["constraints"]},
                      "reqt": list(r["requests"])}
    ids = [r["goal_id"] for r in rows]
    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == gen["expected_sha256"]["goal_ids_in_order"], "goal order differs from the generator record"
    written = []
    for n in (3000, 6000):
        g = [goal(r) for r in rows[:n]]
        if n == 6000:
            assert _h([x["seed"] for x in g]) == gen["expected_sha256"]["positions_0_5999_file_hash_field"]
        if _write(work / f"results/phase5/universe/universe_{n}.json", {"n": n, "hash": _h([x["seed"] for x in g]), "goals": g}):
            written.append(f"universe_{n}")
    pool = [goal(r) for r in rows[6000:8000]]
    uh = _h([x["seed"] for x in pool]); assert uh == gen["expected_sha256"]["positions_6000_7999_file_hash_field"]
    if _write(work / "results/section6/universe_8000_positions_6000_7999.json", {"n": 2000, "enumeration_positions": [6000, 7999], "hash": uh, "goals": pool}):
        written.append("controller pool")
    test = [r["goal_id"] for r in sorted((r for r in rows if r["controller_test1000"]), key=lambda r: r["controller_test1000_order"])]
    dev = sorted(r["goal_id"] for r in rows if r["controller_dev1000"])
    assert (_h(test), _h(dev)) == (LOGGED["s6test"], LOGGED["s6dev"]), "controller goal lists differ from the paper's"
    if _write(work / "results/section6/MANIFEST_S6.json", {
            "meta": {"experiment": "section6", "s6dev_rule": "sorted(default_rng(20260919).permutation(pool seeds)[:1000])",
                     "s6test_rule": "the other 1000 pool goals, in the order of the paper's runs",
                     "universe_file": "results/section6/universe_8000_positions_6000_7999.json", "universe_hash": uh},
            "s6dev": dev, "s6test": test, "hash": {"s6dev": _h(dev), "s6test": _h(test)}}):
        written.append("MANIFEST_S6")
    dev500 = sorted(r["goal_id"] for r in rows if r["controller_dev500"])
    if _write(work / "results/section6/MANIFEST_S6_DEV500.json", {
            "meta": {"rule": "sorted(default_rng(20260920).permutation(s6dev)[:500])", "parent": "results/section6/MANIFEST_S6.json",
                     "parent_s6dev_hash": _h(dev)}, "dev500": dev500, "hash": _h(dev500)}):
        written.append("MANIFEST_S6_DEV500")
    t500 = sorted(r["goal_id"] for r in rows if r["profile_goal"]); t3000 = sorted(r["goal_id"] for r in rows if r["stale_replay_3000"])
    sim_dev = sorted(r["goal_id"] for r in rows if r["simulator_development"])
    assert (_h(t500), _h(t3000)) == (LOGGED["test500"], LOGGED["test3000"]), "profile goal lists differ from the paper's"
    # dev: the 420 simulator development goals the paper used (the paper's run took them as shards 0-9 of 32
    # of a 1,327-goal list whose other goals were never run); one shard over these 420 gives the same goals.
    if _write(work / "results/source_binding_v2/MANIFESTS.json", {
            "meta": {"experiment": "source_binding_v2", "universe": "results/phase5/universe/universe_6000.json",
                     "dev_rule": "the 420 simulator development goals (positions 3,000 to 5,999)",
                     "test500_rule": "default_rng(20260918).permutation(test3000)[:500]"},
            "dev": sim_dev, "test3000": t3000, "test500": t500,
            "hash": {"dev": _h(sim_dev), "test3000": _h(t3000), "test500": _h(t500)}}):
        written.append("MANIFESTS (source_binding_v2)")
    return written
