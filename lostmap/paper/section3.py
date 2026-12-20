"""Section 3: accessibility of conversational state (Figure 2, Tables 7 to 15).

``python -m lostmap run --section 3 --preset qwen7b --smoke`` runs every step below on a small
world; ``--full`` runs the paper-scale versions (explicit opt-in, GPU hours). Run Section 3 before
Section 4 in the same work directory: Section 4 reads its turn records, hidden states, labels,
full-dimensional decoder and SGD events. Use separate work directories for smoke and full runs;
``prepare`` refuses to mix them.

Inputs (``INPUTS``)
-------------------
Upstream corpora, which you download yourself and point to with environment variables:

* ``LOSTMAP_MULTIWOZ22``: MultiWOZ 2.2, either the folder with ``train/``, ``dev/``, ``test/``,
  ``dialog_acts.json``, ``schema.json`` and ``db/``, or a clone of the official MultiWOZ repository
  (``data/MultiWOZ_2.2`` plus ``db/``).
* ``LOSTMAP_EMOWOZ``: the EmoWOZ release folder with ``emowoz-multiwoz.json`` and
  ``data-split.json`` (the paper uses its dialogue-level split).
* ``LOSTMAP_SGD``: Schema-Guided Dialogue in ConvLab-3's unified format, a folder with
  ``data/dialogues.json`` and ``data/ontology.json``.

The rebuilt files are checked against the paper's: ``steps.jsonl`` (71,462 turns) sha256
``dc7463404d6e1e41...``, ``sgd_v1_records.json`` ``1805c4db7ff2a745...``, ``sgd4_shared_v1.json``
(812 events) ``104cf9f0a9464e50...``. From the dataset (``--data`` or ``LOSTMAP_DATASET``):

* ``binding_pairs/{dev,test}.parquet``, rewritten as the item files the readout scripts read and
  checked byte for byte against the frozen files;
* ``manifests/multiwoz_turn_order.parquet``: the frozen order of the turns of each split (row
  order of the label and feature arrays);
* ``manifests/sgd_subsample.json``: the 20,000 fit and 5,000 validation SGD records that define
  the update-event universe.

Steps
-----
``{layer}`` is the checkpoint's analysis layer (Table 2). Full runs use the paper's shard
partition of each checkpoint (``PARTITION``), so that row order and random draws match.

=====================  ==========================================  ===========================================
step                   reproduces                                  full run
=====================  ==========================================  ===========================================
turns                  MultiWOZ 2.2 turn records (all sections)    71,462 user turns: 56,728 train, 7,371 dev,
                                                                    7,363 test (8,432 / 999 / 999 dialogues)
turn_order             frozen row order; smoke world                order check; smoke keeps 240 train and 80 dev
                                                                    dialogues
labels                 label arrays of the structural probes       31 slots, 6 domains, 39 requests (train vocab)
extract                hidden states at every value mention and     all turns, layers of the depth grid
                       at the decision site (plain prompt)
materialize            features at the analysis layer, frozen order
bases                  supervised, PCA, shuffled-label projections
structural             Table 7 (rank 32), Table 8 (rank sweep),     44 decoder fits: full state, ZB/PCA/ZBSHUF at
                       Figure 2a                                    r = 1 ... 256, 8 random rank-32 subspaces;
                                                                    fit on 56,728 train turns, scored on 7,371 dev
value_probes           Table 9, Figure 2b (top)                     4,887 dev instances, 3,255 non-default
                                                                    (882 dialogues); probes per position
value_table            Table 9 gap and paired 95% interval          2,000 dialogue resamples, seed 954100
emission_extract       states at "domain: {dom}; {slot}:"          the same instances, train and dev
emission_probe         Table 10                                     separate probe per position, same instances
sgd_records            SGD turn records                             345,464 records, 22,803 dialogues
sgd_events             SGD update events                            812 events (686 dialogues)
sgd_hashcheck          rebuilt SGD inputs equal the paper's
sgd_extract            states at both mentions and the decision     762 events with all three sites
                       site
sgd_probe              Table 11, Figure 2b (bottom)                 458 events fit, 304 evaluate (dialogue split)
binding_readout        current-binding readout fit and selection    1,188 dev items (594 pairs)
binding_test           Table 12 (overall, incongruent) and          960 test items (480 pairs); the nonlinear
                       Table 13; per-item readout correctness       readouts were reported for four checkpoints
binding_strata         Table 12, all columns (correction family     342 correction items, 171 of them
                       and its incongruent half), Wilson 95%        recency-incongruent
binding_joint          Table 14 readout x behavior counts and       the 960 test items; needs
                       P(behavior correct | readout wrong)          ``<work>/binding/{name}/items_scored.jsonl``
binding_repeats        Table 15: pair accuracy when the target      the same queries; no model call
                       slot is repeated (reported, conflicting
                       pairs removed, first or last occurrence)
=====================  ==========================================  ===========================================

``binding_joint`` and ``binding_repeats`` read model behavior from ``python -m lostmap binding --model
{model} --output <work>/binding/{name}`` ({name} is the registry name, e.g. Qwen-7B-IT; with the
default ``--work outputs`` the default output of ``lostmap binding`` is already in place). Without
that file ``binding_joint`` is reported as blocked and the section stops there, after every other step
(``binding_repeats`` then runs once the file exists).

Outputs are under ``results/`` and ``data/`` of the work directory, e.g.
``results/belief_v2/structural_{model}.json``, ``results/belief_v2/e3_paired_per_instance/``,
``paired_localization_summary.json``, ``results/diag/E3_EMIT_{model}.json``,
``results/belief_v2/sgd/sgd4a_{model}.json``, ``results/diag/mlp_readout_{model}.json``.
Binding behavior (Table 14, Figure 2c) is ``python -m lostmap binding``. Smoke numbers check that
the pipeline runs; they are not the paper's.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .. import registry

# Paper's shard partition per checkpoint: hidden-state extraction, emission extraction, SGD
# extraction, blocking, substitution, matched pairs and lags.
PARTITION = {
    "qwen7b": dict(extract=8, emit=4, sgd=4, blocking=4, substitution=4, pairs=3, lags=4),
    "llama8b": dict(extract=8, emit=4, sgd=4, blocking=4, substitution=4, pairs=3, lags=4),
    "mistral7b": dict(extract=8, emit=4, sgd=4, blocking=4, substitution=4, pairs=1, lags=4),
    "olmo7b": dict(extract=8, emit=4, sgd=4, blocking=8, substitution=8, pairs=1, lags=4),
    "mistral24b": dict(extract=4, emit=2, sgd=4, blocking=1, substitution=1, pairs=1, lags=1),
    "olmo32b": dict(extract=4, emit=2, sgd=4, blocking=1, substitution=1, pairs=1, lags=1),
    "qwen72b": dict(extract=4, emit=2, sgd=4, blocking=1, substitution=1, pairs=1, lags=1),
    "llama70b": dict(extract=4, emit=2, sgd=4, blocking=1, substitution=1, pairs=1, lags=1),
}
FROZEN = {
    "steps": "dc7463404d6e1e4195b87fad0f37056763772f28873e810e7ac48524ad854e09",
    "sgd_records": "1805c4db7ff2a74503df30a562a39e23cb478118c992020e9e93c4ed1995b2a0",
    "sgd_events": "104cf9f0a9464e50efccc0ba69fb9a329ab925455eb7dd93c75e240b5093494a",
    "binding_dev": "062e28e6183386e5d67e430282ee6f022bf894d9bc732c135176190c62a2897c",
    "binding_test": "cfa265a289712eeb9191844cf1e1566853f96046c9a2c93a36234995b0b66145",
}


def _values(model):
    e = registry.models()[model]
    n = int(e["layers"])
    part = PARTITION.get(model, dict(extract=1, emit=1, sgd=1, blocking=1, substitution=1, pairs=1, lags=1))
    shards = {f"{k}_shards": ",".join(str(i) for i in range(v)) for k, v in part.items()}
    return dict(model=model, name=e["name"], layer=e["analysis_layer"], patch_layer=round(0.18 * n),
                **{f"{k}_n": v for k, v in part.items()}, **shards)


class F(str):
    """An argument or path whose ``{model}`` placeholder also fills the checkpoint's display name
    (``{name}``, as used by ``lostmap binding``), analysis layer (``{layer}``), patch layer
    (``{patch_layer}``) and shard partition (``{extract_n}``, ``{extract_shards}``, ...)."""

    def format(self, model=None, **kw):
        return str.format(self, **_values(model))


def f(*items):
    return [F(x) for x in items]


def shards(kind, skip, *cmd, smoke_shards="0"):
    """Arguments of shards.py: (full, smoke) lists for one sharded script."""
    full = f("--nshard", "{%s_n}" % kind, "--shards", "{%s_shards}" % kind, "--skip-if-exists", skip, "--", *cmd)
    smoke = f("--nshard", "{%s_n}" % kind, "--shards", smoke_shards, "--skip-if-exists", skip, "--", *cmd)
    return full, smoke


INPUTS = {
    "data/raw/multiwoz22": "MultiWOZ 2.2 ($LOSTMAP_MULTIWOZ22), linked",
    "data/raw/emowoz": "EmoWOZ ($LOSTMAP_EMOWOZ), linked",
    "data/sgd/data": "SGD, ConvLab-3 unified format ($LOSTMAP_SGD), linked",
    "data/bs1_belief_state/feat/{split}_ids.json": "dataset manifests/multiwoz_turn_order.parquet",
    "data/sgd/sgd_v1_subsample.json": "dataset manifests/sgd_subsample.json",
    "results/binding/binding_items_{dev,test}.jsonl": "dataset binding_pairs/{dev,test}.parquet",
}

E_FULL, E_SMOKE = shards("extract", "data/belief_v2/{model}/pre_shard@SHARD@.npz",
                         "scripts/run_belief_b4_extract.py", "--mentions", "--pre", "--v2", "--model", "{model}")
M_FULL, M_SMOKE = shards("emit", "data/belief_v2/{model}/emit_k3_shard@SHARD@of{emit_n}.npz",
                         "scripts/diag/e3_emit_extract.py", "--model", "{model}")
S_FULL, S_SMOKE = shards("sgd", "data/sgd/sgd4s_vec_{model}_shard@SHARD@.npz",
                         "scripts/v2_sgd4_run.py", "--model", "{model}")
SMOKE_EXTRACT = f("--nshard", "1", "--shards", "0", "--skip-if-exists", "data/belief_v2/{model}/pre_shard@SHARD@.npz",
                  "--", "scripts/run_belief_b4_extract.py", "--mentions", "--pre", "--v2", "--model", "{model}")
SMOKE_EMIT = f("--nshard", "1", "--shards", "0", "--skip-if-exists", "data/belief_v2/{model}/emit_k3_shard@SHARD@of1.npz",
               "--", "scripts/diag/e3_emit_extract.py", "--model", "{model}")
FEAT = "data/belief_v2/{model}/feat/train_h_L{layer}.npy"

STEPS = [
    dict(name="turns", script="run_bs1_belief_state.py", paper="MultiWOZ 2.2 turn records",
         smoke=f("--stage", "build"), full=f("--stage", "build"),
         needs=f("data/raw/multiwoz22/schema.json", "data/raw/emowoz/data-split.json"),
         makes=f("data/bs1_belief_state/steps.jsonl")),
    dict(name="turn_order", script="smoke_world.py", paper="frozen turn order",
         smoke=f("--train", "240", "--dev", "80"), full=f("--check"),
         needs=f("data/bs1_belief_state/steps.jsonl", "data/bs1_belief_state/feat/train_ids.json"), makes=[]),
    dict(name="labels", script="v2_e1_anatomy.py", paper="labels of the structural probes",
         smoke=f("--labels", "--model", "{model}"), full=f("--labels", "--model", "{model}"),
         needs=f("data/bs1_belief_state/steps.jsonl"), makes=f("data/belief/labels.npz")),
    dict(name="extract", script="shards.py", paper="hidden states, plain prompt",
         smoke=SMOKE_EXTRACT, full=E_FULL, needs=f("data/bs1_belief_state/steps.jsonl"), makes=[]),
    dict(name="materialize", script="v2_materialize.py", paper="features at the analysis layer",
         smoke=f("--model", "{model}", "--layer", "{layer}"), full=f("--model", "{model}", "--layer", "{layer}"),
         needs=f("data/belief_v2/{model}/pre_shard0.npz"), makes=f(FEAT)),
    dict(name="bases", script="v2_e1_anatomy.py", paper="projection bases",
         smoke=f("--bases", "--layer", "{layer}", "--model", "{model}"),
         full=f("--bases", "--layer", "{layer}", "--model", "{model}"),
         needs=f(FEAT, "data/belief/labels.npz"), makes=f("data/belief_v2/{model}/bases/bases_L{layer}.npz")),
    dict(name="structural", script="v2_e1_sweep.py", paper="Tables 7 and 8, Figure 2a",
         smoke=f("--model", "{model}", "--layer", "{layer}", "--smoke"), full=f("--model", "{model}", "--layer", "{layer}"),
         needs=f("data/belief_v2/{model}/bases/bases_L{layer}.npz"), makes=f("results/belief_v2/structural_{model}.json")),
    dict(name="value_probes", script="v2_e3_paired_localization.py", paper="Table 9, Figure 2b",
         smoke=f("--model", "{model}", "--out", "results/belief_v2/e3_paired_per_instance/e3_paired_{model}.json",
                 "--min-instances", "20,5"),
         full=f("--model", "{model}", "--out", "results/belief_v2/e3_paired_per_instance/e3_paired_{model}.json"),
         needs=f("data/belief_v2/{model}/mentions_shard0.npz", "data/belief/labels.npz"),
         makes=f("results/belief_v2/e3_paired_per_instance/e3_paired_{model}.json")),
    dict(name="value_table", script="v2_e3_paired_analyze.py", paper="Table 9 gap and interval",
         smoke=f("results/belief_v2/e3_paired_per_instance/e3_paired_{model}.json"),
         full=f("results/belief_v2/e3_paired_per_instance/e3_paired_{model}.json"),
         needs=f("results/belief_v2/e3_paired_per_instance/e3_paired_{model}.json"), makes=[]),
    dict(name="emission_extract", script="shards.py", paper="states at the emission position",
         smoke=SMOKE_EMIT, full=M_FULL, needs=f("data/belief_v2/{model}/pre_shard0.npz"), makes=[]),
    dict(name="emission_probe", script="diag/e3_emit_probe.py", paper="Table 10",
         smoke=f("--model", "{model}", "--min-instances", "20,5"), full=f("--model", "{model}"),
         needs=f("data/belief/labels.npz"), makes=f("results/diag/E3_EMIT_{model}.json")),
    dict(name="sgd_records", script="v2_sgd_build.py", paper="SGD turn records",
         smoke=[], full=[], needs=f("data/sgd/data/dialogues.json"), makes=f("data/sgd/sgd_v1_records.json")),
    dict(name="sgd_events", script="v2_sgd4_build.py", paper="SGD update events",
         smoke=[], full=[], needs=f("data/sgd/sgd_v1_records.json", "data/sgd/sgd_v1_subsample.json"),
         makes=f("data/sgd/sgd4_shared_v1.json")),
    dict(name="sgd_hashcheck", script="hashcheck.py", paper="SGD inputs equal the paper's",
         smoke=f("data/sgd/sgd_v1_records.json", FROZEN["sgd_records"], "data/sgd/sgd4_shared_v1.json", FROZEN["sgd_events"]),
         full=f("data/sgd/sgd_v1_records.json", FROZEN["sgd_records"], "data/sgd/sgd4_shared_v1.json", FROZEN["sgd_events"]),
         needs=f("data/sgd/sgd4_shared_v1.json"), makes=[]),
    dict(name="sgd_extract", script="shards.py", paper="SGD hidden states",
         smoke=S_SMOKE, full=S_FULL, needs=f("data/sgd/sgd4_shared_v1.json"), makes=[]),
    dict(name="sgd_probe", script="v2_sgd4a.py", paper="Table 11, Figure 2b",
         smoke=f("--model", "{model}"), full=f("--model", "{model}"),
         needs=f("data/sgd/sgd4s_vec_{model}_shard0.npz"), makes=f("results/belief_v2/sgd/sgd4a_{model}.json")),
    dict(name="binding_readout", script="binding/dev_readout.py", paper="current-binding readout (fit, selection)",
         smoke=f("--model", "{model}"), full=f("--model", "{model}"),
         needs=f("results/binding/binding_items_dev.jsonl"), makes=f("results/binding/readout/readout_{model}.npz")),
    dict(name="binding_test", script="diag/mlp_readout.py", paper="Tables 12 (overall, incongruent) and 13",
         smoke=f("--model", "{model}", "--limit", "120", "--per-item", "results/binding/readout_items_{model}.jsonl"),
         full=f("--model", "{model}", "--per-item", "results/binding/readout_items_{model}.jsonl"),
         needs=f("results/binding/readout/readout_{model}.npz", "results/binding/binding_items_test.jsonl"),
         makes=f("results/diag/mlp_readout_{model}.json", "results/binding/readout_items_{model}.jsonl")),
    dict(name="binding_strata", script="binding/readout_tables.py", paper="Table 12 (all columns)",
         smoke=f("--readout", "results/binding/readout_items_{model}.jsonl", "--out", "results/binding/readout_tables_{model}.json"),
         full=f("--readout", "results/binding/readout_items_{model}.jsonl", "--out", "results/binding/readout_tables_{model}.json"),
         needs=f("results/binding/readout_items_{model}.jsonl"), makes=[]),
    # Last step of the section: it needs the output of `python -m lostmap binding` and blocks without it.
    dict(name="binding_joint", script="binding/readout_tables.py", paper="Table 14 (readout x behavior counts)",
         smoke=f("--readout", "results/binding/readout_items_{model}.jsonl", "--behavior", "binding/{name}/items_scored.jsonl",
                 "--out", "results/binding/readout_behavior_{model}.json"),
         full=f("--readout", "results/binding/readout_items_{model}.jsonl", "--behavior", "binding/{name}/items_scored.jsonl",
                "--out", "results/binding/readout_behavior_{model}.json"),
         needs=f("results/binding/readout_items_{model}.jsonl", "binding/{name}/items_scored.jsonl"), makes=[],
         hint=F("run `python -m lostmap binding --model {model} --output <work>/binding/{name}` first "
                "(with the default --work outputs, the default output of `lostmap binding` is already there)")),
    dict(name="binding_repeats", script="binding/repeated_slot.py", paper="Table 15 (repeated target slot)",
         smoke=f("--items", "results/binding/binding_items_test.jsonl", "--behavior", "binding/{name}/items_scored.jsonl",
                 "--out", "results/binding/repeated_slot_{model}.json"),
         full=f("--items", "results/binding/binding_items_test.jsonl", "--behavior", "binding/{name}/items_scored.jsonl",
                "--out", "results/binding/repeated_slot_{model}.json"),
         needs=f("results/binding/binding_items_test.jsonl", "binding/{name}/items_scored.jsonl"),
         makes=f("results/binding/repeated_slot_{model}.json"),
         hint=F("run `python -m lostmap binding --model {model} --output <work>/binding/{name}` first")),
]


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _link(target, link):
    link = Path(link)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        return
    link.symlink_to(Path(target).resolve())


def _dataset_file(relative, data):
    from .. import data as D
    try:
        return D.file(relative, data)
    except (FileNotFoundError, SystemExit) as err:
        print(f"  dataset file {relative} unavailable: {err}")
    except Exception as err:                       # Hub errors: report and let the step block
        print(f"  dataset file {relative} unavailable: {type(err).__name__}: {err}")
    return None


def _binding_lines(rows):
    """The frozen item files, rebuilt from the dataset rows (key order and JSON spacing as frozen)."""
    out = []
    for r in rows:
        out.append(json.dumps({
            "split": r["split"], "condition": "COMMIT", "slotkey": f"{r['domain']}-{r['slot']}",
            "domain": r["domain"], "slot": r["slot"], "template": r["template"], "cue_family": r["cue_family"],
            "member": r["member"], "cue": r["closing_cue"], "v1": r["candidates"][0], "v2": r["candidates"][1],
            "current": r["correct_value"], "stale": r["other_value"], "current_position": r["correct_position"],
            "recency_congruent": r["recency_congruent"], "text": r["dialogue"]}))
    return "\n".join(out)


def place_upstream(work, corpora=("multiwoz22", "emowoz", "sgd")):
    """Link the user's own copies of the upstream corpora into the work directory (read only by the steps).
    MultiWOZ 2.2 from $LOSTMAP_MULTIWOZ22, EmoWOZ from $LOSTMAP_EMOWOZ, SGD from $LOSTMAP_SGD."""
    work = Path(work)
    mw = os.environ.get("LOSTMAP_MULTIWOZ22")
    if "multiwoz22" in corpora and mw:
        root = Path(mw)
        src = root / "data" / "MultiWOZ_2.2" if (root / "data" / "MultiWOZ_2.2").is_dir() else root
        db = root / "db" if (root / "db").is_dir() else src / "db"
        for name in ("train", "dev", "test", "dialog_acts.json", "schema.json"):
            _link(src / name, work / "data/raw/multiwoz22" / name)
        _link(db, work / "data/raw/multiwoz22/db")
    elif "multiwoz22" in corpora and not (work / "data/raw/multiwoz22").exists():
        print("  LOSTMAP_MULTIWOZ22 is not set: MultiWOZ steps will be blocked")
    ew = os.environ.get("LOSTMAP_EMOWOZ")
    if "emowoz" in corpora and ew:
        for name in ("emowoz-multiwoz.json", "data-split.json"):
            _link(Path(ew) / name, work / "data/raw/emowoz" / name)
    elif "emowoz" in corpora and not (work / "data/raw/emowoz").exists():
        print("  LOSTMAP_EMOWOZ is not set: MultiWOZ steps will be blocked")
    sgd = os.environ.get("LOSTMAP_SGD")
    if "sgd" in corpora and sgd:
        _link(Path(sgd) / "data", work / "data/sgd/data")
    elif "sgd" in corpora and not (work / "data/sgd/data").exists():
        print("  LOSTMAP_SGD is not set: SGD steps will be blocked")


def _mode_guard(work, mode):
    marker = work / ".lostmap_mode"
    if marker.exists() and marker.read_text().strip() != mode:
        raise SystemExit(f"{work} holds a {marker.read_text().strip()} run; use a separate --work for the {mode} run "
                         "(smoke and full outputs share file names).")
    marker.write_text(mode + "\n")


def prepare(work, data, mode):
    """Place the inputs of Sections 3 and 4 in the work directory. Missing inputs are reported here
    and block the steps that need them."""
    work = Path(work)
    _mode_guard(work, mode)
    for d in ("results/belief_v2/e3_paired_per_instance", "results/belief_v2/sgd", "results/diag",
              "results/binding/readout", "data/belief", "data/bs1_belief_state/feat", "data/sgd"):
        (work / d).mkdir(parents=True, exist_ok=True)

    place_upstream(work)

    if data or os.environ.get("LOSTMAP_DATASET"):
        feat = work / "data/bs1_belief_state/feat"

        order = _dataset_file("manifests/multiwoz_turn_order.parquet", data)
        if order is not None:
            import pyarrow.parquet as pq
            rows = pq.read_table(order).to_pylist()
            for split in ("train", "dev", "test"):
                ids = [r["step_id"] for r in sorted((r for r in rows if r["split"] == split), key=lambda r: r["position"])]
                (feat / f"{split}_ids.json").write_text(json.dumps(ids))
        sub = _dataset_file("manifests/sgd_subsample.json", data)
        if sub is not None and not (work / "data/sgd/sgd_v1_subsample.json").exists():
            (work / "data/sgd/sgd_v1_subsample.json").write_bytes(Path(sub).read_bytes())
        for split in ("dev", "test"):
            target = work / f"results/binding/binding_items_{split}.jsonl"
            if target.exists():
                continue
            pf = _dataset_file(f"binding_pairs/{split}.parquet", data)
            if pf is None:
                continue
            import pyarrow.parquet as pq
            target.write_text(_binding_lines(pq.read_table(pf).to_pylist()))
            if _sha(target) != FROZEN[f"binding_{split}"]:
                target.unlink()
                raise SystemExit(f"binding_pairs/{split}.parquet does not rebuild the frozen item file")
    else:
        print("  no dataset location (--data or LOSTMAP_DATASET): manifest inputs will be missing")
