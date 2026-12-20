# Lost with a Map

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-1f6feb)](https://arxiv.org/abs/2609.33883) [![arXiv](https://img.shields.io/badge/arXiv-2609.33883-b31b1b)](https://arxiv.org/abs/2609.33883) [![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-lost--with--a--map-ffcc4d)](https://huggingface.co/datasets/atahandokme/lost-with-a-map)

**Accepted at ICLR 2027.** Paper: [arXiv:2609.33883](https://arxiv.org/abs/2609.33883). Data: [huggingface.co/datasets/atahandokme/lost-with-a-map](https://huggingface.co/datasets/atahandokme/lost-with-a-map).

![Figure 1: a model omits a Wi-Fi requirement from its query, although a probe on its hidden state reads the slot as active and the model writes "yes" when given the field name. The State-Action Controller restores the field.](figures/figure1.png)

A language model agent can leave a user's constraint out of its search query and still produce the right value when it is given only the missing field name. This repository holds the code for measuring that *state-action gap* (what a model can recover from a conversation against what it acts on) and for the State-Action Controller (SAC), which edits the query with a linear probe and the user's own words.

**Author.** Atahan Dokme (this code and the companion dataset).
**Paper.** Atahan Dokme and Larry Heck. [*Lost with a Map: Conversational State and Behavioral Reliability in Language Models.*](https://arxiv.org/abs/2609.33883) ICLR 2027.
**Data.** The companion dataset [atahandokme/lost-with-a-map](https://huggingface.co/datasets/atahandokme/lost-with-a-map) on the Hugging Face Hub (binding pairs, validity pairs, SGD update events, omission profiles, and the manifests needed to rebuild every population). This release is pinned to dataset commit [`51e96498`](https://huggingface.co/datasets/atahandokme/lost-with-a-map/tree/51e964986e4a565ab7865becabf3d3c80babddd8): set `LOSTMAP_DATASET=atahandokme/lost-with-a-map` and `LOSTMAP_DATASET_REVISION=51e964986e4a565ab7865becabf3d3c80babddd8`.

## Install

From the root of a clone of this repository:

```bash
python -m pip install -e .                  # scoring, controller, demo, evaluation from a predictions file
python -m pip install -e ".[model]"         # adds torch and transformers, to run a checkpoint
```

For the experiments of Sections 3 to 6, install the exact versions of the paper's runs and then the experiment extras (this includes the runtime packages of ConvLab-3):

```bash
python -m pip install -r requirements-tested.txt
python -m pip install -e ".[experiments]"
```

Python 3.10 or newer. The core install has four small dependencies and no deep-learning stack. The paper's numbers are reproduced with the versions in `requirements-tested.txt`; newer releases of torch and transformers change a few greedy generations.

## Two short examples

### 1. The hotel example, offline

```bash
python -m lostmap demo --offline
```

This replays the case of Figure 1 on CPU. The model outputs are recorded from Qwen-7B-IT and are labelled `[recorded]`; parsing, scoring, the profile rule and the controller run when you call the command.

```text
   [recorded] draft query      domain: hotel; stars: 4
              exact 0   missing: internet, type
   [recorded] slot probabilities at the decision site: internet 0.843, type 0.891
   [recorded] value margin for internet given its key: +15.00   -> profile: Deployment
   [recorded] slot forcing     domain: hotel; stars: 4; internet:  ->  domain: hotel; stars: 4; internet: yes
              internet repaired: yes   exact 0   still missing: type
   [computed]  SAC-P edit      adds type, internet; deletes nothing
              executed        domain: hotel; type: hotel; internet: yes; stars: 4
              exact 1   database equivalent 1 (3 hotels)
```

The draft leaves out two constraints. Supplying the field name `internet:` makes the model write `yes`, but the query is still incomplete. The controller, which sees only the draft, the user's lines and the probe's probabilities, restores both fields.

### 2. Does a model follow a corrected preference?

Each *pair* has two dialogues with the same history and the same two candidate values. Only the last user line differs, and it decides which value is current:

```text
   User: We would prefer food chinese if possible.
   System: I understand, let me check.
   User: Then again, food german might be better for us.
   System: That is noted as well.
   closing cue A: "My opening note is the one."   expected food: chinese
   closing cue B: "My closing note is the one."   expected food: german
```

The model is asked for a search query, never "which value is current?". An item is correct only if the query states the current value and not the other candidate. A pair is correct only if both of its dialogues are correct, so a model that always picks the same candidate scores zero.

Try the scorer without a model, on the one-pair fixture and a recorded predictions file:

```bash
python -m lostmap binding --fixture --predictions lostmap/fixtures/binding_predictions_qwen7b.jsonl
python -m lostmap binding --fixture --predictions lostmap/fixtures/binding_predictions_example.jsonl
```

The first file holds Qwen-7B-IT's recorded queries and prints pair accuracy 0.000 (both queries list both candidates). The second is a predictions file written by hand to show the format and prints 1.000. This is fixture scoring: one pair, not the test.

## The first real experiment: the binding test on your model

Point the package at a copy of the dataset, then run a checkpoint from the Hub or from disk:

```bash
export LOSTMAP_DATASET=atahandokme/lost-with-a-map                         # the Hub dataset, or a local copy
export LOSTMAP_DATASET_REVISION=51e964986e4a565ab7865becabf3d3c80babddd8   # the dataset commit of this release
python -m lostmap binding --model Qwen/Qwen2.5-7B-Instruct --limit-pairs 8     # a quick partial run
python -m lostmap binding --model /path/to/local-checkpoint --split test       # the full test
python -m lostmap binding --predictions predictions.jsonl --split test         # score your own generations
```

* The full test has **480 pairs (960 dialogues)**. One greedy generation of at most 40 tokens per dialogue; the full test took about five minutes with Qwen-7B-IT on one 48 GB GPU.
* Options: `--revision`, `--dtype` (default `bfloat16`), `--device`, `--limit-pairs` (complete pairs only), `--data`, `--data-revision`, `--output`, `--seed` (bootstrap interval).
* Output in `outputs/binding/<model>/` (`outputs/binding/<file name>/` when scoring a predictions file): `predictions.jsonl` (item id and raw query), `items_scored.jsonl` (one outcome per dialogue: `current_only`, `other_only`, `both`, `neither`) and `summary.json` (item accuracy, pair accuracy with a 95% interval over pairs, number of queries that list both candidates, and whether the run covers the full split).
* A predictions file is JSON lines with two fields, `{"item_id": "bind-test-0000-a", "query": "domain: restaurant; food: chinese"}`. For the full test, duplicate, unknown and missing ids are rejected.
* The model sees the dialogue and the search instruction (prompt v1 of the paper). Labels and metadata never enter the prompt.

Scores for a new model are whatever that model produces; nothing here promises a number. For reference, the paper reports pair accuracy from .027 (Qwen-7B-IT) to .721 (Llama-70B-IT) on the eight checkpoints of `configs/models.yaml`, and with the versions of `requirements-tested.txt` a fresh run of the full test with Qwen-7B-IT returns the paper's scores exactly (item accuracy .434, pair accuracy .027). Newer torch and transformers releases change a few greedy generations, and the scores with them.

## Experiments by section

Each section of the paper is one command. `--smoke` (the default) runs a small Qwen-7B-IT example on one GPU (on one A40 the smoke runs of Sections 3, 4, 5 and 6 took about 8, 6, 13 and 12 minutes); `--full` is the paper-scale run and must be asked for explicitly. `--list` prints every step and its exact command without running anything.

| Paper | What it reproduces | Command |
|---|---|---|
| Section 3, Figure 2 | Structural probes and rank controls, exact values at mention, decision site and emission position, SGD updates, current-binding readouts | `python -m lostmap run --section 3 --preset qwen7b --smoke` |
| Section 4, Figure 3a-b | Blocking and substituting earlier mentions, matched current/superseded pairs, SGD lags and the fixed cohort | `python -m lostmap run --section 4 --preset qwen7b --smoke` |
| Section 5, Figure 3c | Closed-loop Base LM histories, omission profiles, slot forcing under both repair criteria, stale-value replay with controls | `python -m lostmap run --section 5 --preset qwen7b --smoke` |
| Section 6, Figure 4, Table 1 | Base LM, SAC-C/P/B, Prompted DST (0, 5, 10 examples), T5-DST, Oracle Query; controller ablations; human-authored replay | `python -m lostmap run --section 6 --preset qwen7b --smoke` |

Run Section 3 before Section 4 in the same work directory, and Section 5 before Section 6. Every run writes only inside its work directory (`--work`, default `outputs`), skips steps whose outputs already exist, and can be resumed with the same command. `--force` reruns a step whose outputs exist only where the step can overwrite them: sharded steps keep their finished shards and several scripts refuse to overwrite their outputs, so to rerun those, start a new `--work` directory. Use separate work directories for smoke and full runs. A smoke run checks the pipeline on a few dialogues; its numbers are not comparable with the paper.

The experiments need inputs that this repository does not redistribute:

| Input | Needed by | How to provide it |
|---|---|---|
| MultiWOZ 2.2 (official repository) | Sections 3, 4, 5, 6 | `export LOSTMAP_MULTIWOZ22=/path/to/multiwoz` (a clone, or the `MultiWOZ_2.2` folder with `db/`) |
| EmoWOZ (CC BY-NC 4.0; download it yourself) | Sections 3, 5, 6 (turn records) | `export LOSTMAP_EMOWOZ=/path/to/emowoz` (folder with `emowoz-multiwoz.json`, `data-split.json`) |
| Schema-Guided Dialogue, ConvLab-3 unified format | Sections 3, 4 | `export LOSTMAP_SGD=/path/to/sgd` (folder with `data/dialogues.json`, `data/ontology.json`) |
| ConvLab-3 at commit `49503995689a6e80c5f09e83162a6f6c2c2ac8fb` | Sections 3 (SGD steps), 4, 5, 6 | `export CONVLAB_SRC=/path/to/ConvLab-3`; its runtime packages come with `.[experiments]` (do not `pip install` ConvLab-3: it pins old torch and transformers) |
| Helper models: ConvLab-3's BERT NLU (`ConvLab/bert-base-nlu`, built on `bert-base-uncased`), `t5-small`, `sentence-transformers/all-mpnet-base-v2` | Sections 5, 6 | fetched from the Hub on first use; the revisions of the paper's runs are listed under `auxiliary` in `configs/models.yaml` |
| The companion dataset | all sections | `--data atahandokme/lost-with-a-map` (or a local copy) or `export LOSTMAP_DATASET=...`, pinned with `export LOSTMAP_DATASET_REVISION=51e964986e4a565ab7865becabf3d3c80babddd8` (manifests, goal lists, binding items) |
| Model weights | all sections | fetched from the Hub on first use at the pinned revision, or a local copy (see below) |

These commands fetch them at the revisions the paper used (checked: the files have the checksums of the reported runs):

```bash
git clone https://github.com/budzianowski/multiwoz.git
git -C multiwoz checkout fe0c8e65cfcd8462bd33c86e35f21addc84ca82b
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/ConvLab/ConvLab-3.git     # two large files of an unrelated dataset are unavailable upstream
git -C ConvLab-3 checkout 49503995689a6e80c5f09e83162a6f6c2c2ac8fb
unzip -q ConvLab-3/data/unified_datasets/sgd/data.zip -d sgd
mkdir emowoz && for f in emowoz-multiwoz.json data-split.json; do curl -L -o emowoz/$f https://zenodo.org/record/6506504/files/$f; done
export LOSTMAP_MULTIWOZ22=$PWD/multiwoz LOSTMAP_SGD=$PWD/sgd LOSTMAP_EMOWOZ=$PWD/emowoz CONVLAB_SRC=$PWD/ConvLab-3
```

The rebuilt turn records, SGD records and update events are checked against the paper's checksums before anything is run on them.

## Figures and the main table

```bash
python -m pip install -e ".[figures]"
python -m lostmap figures --from paper                    # saved summaries of the paper's runs
python -m lostmap figures --from runs --input outputs/    # results you computed
```

`--from paper` draws Figures 2 and 3 and prints Table 1 from `figures/data/*.json`. Those files hold a few aggregate numbers per figure, exported from the paper's runs, with their intervals. They are for quick rendering and for checking your own numbers; no inference or scoring code reads them. `--from runs` rebuilds Table 1 from closed-loop logs and redraws the panels whose results are present, and lists what is missing. Figures 1 and 4 are diagrams: `figures/figure1.{pdf,svg}` and `figures/figure4.{pdf,svg}`.

## What each score measures

| Score | Meaning |
|---|---|
| Item accuracy, pair accuracy | Binding test. Item: the query states the current value and not the other candidate. Pair: both dialogues of the pair are correct. |
| Exact-query accuracy | The executed query names the goal domain and states exactly the reference constraints. `dontcare` is no constraint and is removed from both sides; `free` means `yes` for hotel parking and internet. Averaged over each goal's own search turns, then over goals. |
| Database equivalence | The query and the reference return the same, non-empty set of entities. |
| Slot F1 | Slot-value pairs pooled over turns; a wrong value counts as one false positive and one false negative. |
| Task success | Terminal success of the simulated dialogue, per goal. Only closed-loop runs have it; a replay on fixed histories cannot measure it. |
| Preservation, repair, destructive edits | Draft against executed query on the same turn: correct drafts kept correct, incorrect drafts made correct, correct drafts made incorrect (per goal). |
| Omission profile | For one missing slot: Structure, Ambiguous, Binding or Deployment, from the probe's probability and the value margin (Appendix D.1). A diagnostic of observed failures, not a label of mechanism. |

Means over checkpoints weight the checkpoints equally. Table 1 averages five checkpoints (Qwen-7B-IT, Llama-8B-IT, Mistral-7B-IT, OLMo-7B-IT, OLMo-32B-IT); no missing arm is imputed.

## Models and hardware

`configs/models.yaml` is the one registry of checkpoints: the eight instruction-tuned models of the paper with the Hub revision used for the reported runs, the analysis layer, the probe layer, and which analyses exist for each. `--preset` and `--model` accept its keys (`qwen7b`, `llama8b`, `mistral7b`, `olmo7b`, `olmo32b`, `mistral24b`, `qwen72b`, `llama70b`).

| Checkpoints | Cards used in the paper (bfloat16) |
|---|---|
| Qwen-7B-IT, Llama-8B-IT, Mistral-7B-IT, OLMo-7B-IT | one 48 GB GPU |
| Mistral-24B-IT, OLMo-32B-IT | two 48 GB GPUs |
| Qwen-72B-IT, Llama-70B-IT | four 48 GB GPUs |

Not every analysis exists for every checkpoint. Readouts and interventions cover all eight; omission profiles cover seven (not Mistral-24B-IT); slot forcing covers six (not Llama-70B-IT); the complete closed-loop comparison of Table 1 covers five.

**Weights you already have.** Nothing is downloaded silently: a checkpoint is fetched only when a command that needs it names it. To use a local copy, pass its directory (`--model /path/to/checkpoint`) or set `LOSTMAP_MODEL_PATH_QWEN7B=/path/to/checkpoint` (the registry key in upper case) so that `--preset qwen7b` resolves to it. A local copy must have the shape of its registry entry (number of layers and hidden size, read from its `config.json`), and a Hugging Face cache folder must hold the entry's model; a cache folder of a registry model is recognised as that model. A plain directory of another model with the same shape cannot be detected this way, so keep such copies under their own registry entry; the probes of Sections 5 and 6 refuse weights other than those they were fit on. `HF_HUB_OFFLINE=1` keeps the Hub client offline. Other locations are set the same way, without editing code: `LOSTMAP_DATASET` (dataset copy or Hub id), `LOSTMAP_DATASET_REVISION`, `--work` (everything a run writes) and `CONVLAB_SRC` (a ConvLab-3 checkout).

## Using another model

* **Behavioral evaluation** needs only generation. `python -m lostmap binding --model ...` works with any decoder-only chat checkpoint that `transformers` can load, and `--predictions` works with outputs from anywhere.
* **Probes and interventions** need model internals. `lostmap/lm.py` documents the adapter contract: chat formatting, character-to-token spans, the decision site, hidden states by layer, an attention mask over chosen key positions, and a patch on one residual-stream layer. `tests/test_lm.py` checks on a small checkpoint that the mask and the patch really apply. Architectures without a plain stack of decoder blocks are refused with an error.
* **Registering a model** for the experiments: copy `configs/`, add an entry to `models.yaml` with the same fields as the paper's checkpoints (Hub id, revision, number of layers, hidden size, analysis layer, probe layer, margin threshold, cards, coverage), and set `LOSTMAP_CONFIGS` to the copy. `--preset <key>` then runs every section with that entry; the analysis layers are read from the registry.
* **A new backbone needs its own probes and calibration.** Probe parameters are never shared between models: the probe file written by Section 5 records the checkpoint it was fit on (registry key, weights, revision, hidden size), every step that loads a probe checks it against the model being run, and `lostmap.probes.SlotPresenceProbe.check_model` refuses a mismatched checkpoint or a probe without that record. Fit and calibrate with the Section 5 steps, then run the controller.
* The eight registry checkpoints are the tested backbones. Results from any other model are your own measurements; label them as such.

## Full runs

A full run is started per checkpoint and section: `python -m lostmap run --section N --preset KEY --full --work runs/KEY`. Use `--list` first to see every command. Full runs follow the paper's shard partition, so row order and random draws match the reported runs. GPU time of the full runs was not re-measured for this release.

| Section | Samples per checkpoint in a full run | Main outputs (in the work directory) |
|---|---|---|
| 3 | 71,462 MultiWOZ user turns (56,728 train, 7,371 development, 7,363 test). Structural probes: fit on 56,728 train turns, scored on 7,371 development turns, 44 fits over ranks 1 to 256. Exact values: 4,887 instances, 3,255 non-default (882 dialogues). SGD: 812 events, 762 usable (458 fit, 304 evaluation). Binding readout: 1,188 development items, 960 test items. | `results/belief_v2/structural_<model>.json`, `paired_localization_summary.json`, `results/diag/E3_EMIT_<model>.json`, `results/belief_v2/sgd/sgd4a_<model>.json`, `results/diag/mlp_readout_<model>.json`, Table 12 and Table 14 strata |
| 4 | Blocking: 1,200 instances drawn, 1,186 to 1,195 complete. Substitution: 678 to 839 complete. Matched pairs: 214 pairs, two conditions, five masking arms. Lags: 812 events; 727, 532, 498, 428 and 334 at lags 0 to 4; fixed cohort of 333. | `results/belief_v2/e4_summary.json`, `e5_summary.json`, `results/phase4/fixed_orientation/`, `results/causal_dynamics_v1/CD_SUMMARY_anchor_user_introduced_<model>.json`, `results/causal_dynamics_v1/fixed_cohort/` |
| 5 | 500 profile goals (Base LM dialogues), 420 simulator development goals for calibration, 22,083 probe-training and 2,441 development sites. Slot forcing on every omission-only slot. Stale-value replay on 3,000 goals (6,000 for Qwen-7B-IT and Llama-8B-IT), five masking arms. | `data/breakpoint_v2/probes/<model>.npz`, `results/breakpoint_v2/CALIBRATION_<model>.json`, `results/breakpoint_v2/EVENTS_<model>.jsonl`, `results/section53/S53_SUMMARY_full_<model>.json`, `results/section53/S53_STRICT_<model>.json`, `results/phase5/replay/` |
| 6 | 1,000 test goals per arm (nine arms), 500 development goals for the operating points and ablations. T5-DST: trained on the same 22,083 sites, epoch chosen on 5,605 development turns. Human-authored replay: 4,490 turns from 911 test dialogues. | `results/section6/runs/<model>/<arm>/test1000_shard*.json`, `results/section6/selector_attribution/`, `results/section6/realtext/` |

Then `python -m lostmap figures --from runs --input runs/` rebuilds Table 1 from the closed-loop logs and redraws Figures 2 and 3 for every checkpoint whose results are complete, listing what is missing for the others. Table 1 averages the five checkpoints of `closed_loop_panel` in `configs/models.yaml`.

**The binding test inside Section 3.** The readout-versus-behavior counts (Table 14) need the model's own queries. Run `python -m lostmap binding --model KEY --output <work>/binding/<name>` first, where `<name>` is the model name in `configs/models.yaml` (for example `Qwen-7B-IT`); with the default work directory `outputs`, the default output of `lostmap binding` is already in the right place.

**The probe of Sections 5 and 6.** Every checkpoint gets its own slot-presence probe: Section 5 fits and calibrates it, and Section 6 reads it from the same work directory. A smoke run fits a probe on a small sample, which checks the pipeline but is not a usable probe. No probe weights are distributed, and every step that loads a probe refuses one fit on another checkpoint.

**Rewritten user turns (Section 6.4).** The paraphrased closed-loop runs are off by default. No rewrites are distributed. `closed_loop.py --paraphrase api` calls the external rewriting model (`gpt-4o-mini-2024-07-18`, temperature 0) and needs `OPENAI_API_KEY`; it writes each rewrite to a local cache, and `LOSTMAP_PARAPHRASE=cache` then replays runs from that cache. The API is a paid service, and nothing in this package calls it unless you ask. A rewrite that fails the faithfulness check twice falls back to the template utterance.

## Appendix analyses

The appendix tables and checks below are steps of the section runs, so `--list` shows their commands. Two of them read only the released dataset and need neither a GPU nor a model.

| Paper | How to run it | Reads |
|---|---|---|
| Table 15, repeated target slot in the binding test | Section 3 step `binding_repeats` (after `python -m lostmap binding`) | the model's binding queries |
| Appendix C.2, repeated target slot in the matched pairs | Section 4 step `pairs_repeated_key` | the matched-pair runs |
| Appendix D.1, ties at the profile thresholds | `python lostmap/paper/scripts/breakpoint/profile_boundaries.py qwen7b llama8b mistral7b olmo7b olmo32b qwen72b llama70b --dataset DIR` (or Section 5 step `profile_boundaries`) | the dataset's `omission_profiles` |
| Appendix D.2, margin and probe (AUROC), repair by margin sign, database losses | `python lostmap/paper/scripts/breakpoint/forcing_checks.py qwen7b llama8b mistral7b olmo7b olmo32b qwen72b --dataset DIR` (or Section 5 step `forcing_checks`; needs scikit-learn) | the dataset's `omission_profiles` |
| Table 41, causes of inexact SAC-P queries on human-authored text | Section 6 step `failure_causes` | the human-authored replay of the text selectors |
| Table 43, multi-domain turns | optional Section 6 steps, run in this order: `python -m lostmap run --section 6 --full --preset qwen7b --only md_population md_states_train md_states_dev md_states_test md_fit md_text_fit md_select md_eval md_t5_data md_t5_train md_t5_decode md_pdst_k0 md_pdst_k10 md_report`; `md_pdst_k10` also needs the Section 6 steps `retrieval_pool` and `retrieval_embeddings`. The table pools two checkpoints, so run both presets with the same `--work`, then run `python scripts/multidomain/md_report.py qwen7b llama8b` inside that work directory | Section 5 calibration and turn records; GPU for the states, PDST-MD and T5-DST-MD |

With `--dataset`, the two scripts write their JSON to the current directory. Without it they read the work directory of a section run, so a new model's own profiles and forcing results can be checked the same way. The D.2 cross-validation uses the paper's goal-to-fold assignment, which is frozen in `forcing_checks.py`. `GroupKFold` breaks ties between goals of equal size by numpy's sort, and that order differs between numpy versions and CPUs. The multi-domain populations are checked against the paper's checksums. The multi-domain GPU steps are the largest optional runs, and their GPU time was not re-measured for this release.

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest
```

The tests run on CPU without a model. They cover the parser, the corrected scorer, strict pair scoring, the controller's thresholds and safeguards, the ordered profile rule, the Figure 1 case and the appendix analyses above (with `LOSTMAP_DATASET` set, the D.1 and D.2 checks are run against the paper's numbers). `tests/test_lm.py` checks that an attention mask and a residual patch really apply; it runs when `LOSTMAP_TEST_MODEL` names a small local checkpoint.

## Citation

```bibtex
@article{dokme2026lost,
  title={Lost with a Map: Conversational State and Behavioral Reliability in Language Models},
  author={Dokme, Atahan and Heck, Larry},
  journal={arXiv preprint arXiv:2609.33883},
  year={2026},
  note={Accepted at ICLR 2027}
}
```

Code by Atahan Dokme, released under the MIT License; copyright Atahan Dokme and Larry Heck. Third-party data and tools keep their own terms; see `THIRD_PARTY_NOTICES.md`.
