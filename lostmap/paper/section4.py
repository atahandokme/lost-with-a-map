"""Section 4: earlier mentions remain influential after an update (Figure 3a-b, Tables 16 to 22).

``python -m lostmap run --section 4 --preset qwen7b --smoke`` runs every step below on a few
instances; ``--full`` runs the paper-scale versions (explicit opt-in). Run Section 3 first in the
same work directory: blocking and substitution read its turn records, labels, hidden states and
full-dimensional decoder, and the lag analysis reads its SGD update events. Inputs are placed by
``section3.prepare`` (see that module); nothing else is needed.

Three scoring modes are kept apart, as in the paper:

* confirmation line (blocking, substitution): ``System: To confirm, the {domain} {slot phrase} you
  asked for is`` after the dialogue; the next token is scored over the first tokens of the slot's
  candidate values (plain prompt);
* teacher-forced log-probability of each complete value after ``domain: {dom}; area: {a}; {slot}:``
  (matched pairs, graded) or after the SGD question (lags);
* greedy queries parsed by the query parser (matched pairs, binary outcomes; search prompt v1,
  ``LIG_QUERY_PROMPT=v1``).

=====================  ==========================================  ===========================================
step                   reproduces                                  full run
=====================  ==========================================  ===========================================
blocking               Table 16 (attention to the original span     1,200 sampled dev instances, 1,186 to 1,195
                       blocked; same-turn, other-turn, random      complete per checkpoint; 4 shards for the
                       controls; structural agreement)             7B/8B models (8 for OLMo-7B-IT)
blocking_score         Table 16 contrasts                          dialogue bootstrap, 2,000, seed 954100
substitution           Table 17 (counterfactual span patched at    678 to 839 instances per checkpoint; patch
                       the second layer of the depth grid;         layer {patch_layer}
                       random, other-slot, neighbor controls)
substitution_score     Table 17 contrasts
pairs_<arm>            matched current/superseded pairs, five       214 pairs x 2 conditions per arm: unmasked,
                       arms                                        target, current, other-slot, random mask
pairs_validity         Table 19 D_validity (random-span control)    pair bootstrap, 2,000, seed 954100
pairs_fixed_outcome    Table 18 (graded), Table 19 D', Table 20
pairs_repeated_key     Appendix C.2: queries that repeat the        at most 2 of 428 queries per checkpoint in the
                       target slot with both candidates             three contrast arms
lags                   SGD lags, single-anchor masking              812 events; paired n 727, 532, 498, 428,
                                                                    334 at lags 0 to 4
lags_summary           Table 21, Figure 3b                          dialogue-clustered bootstrap
lags_fixed_cohort      Table 22                                    333 events with every lag
lags_restatements      Section 4.3 restatement counts by source
=====================  ==========================================  ===========================================

Reproducibility notes. The blocking and substitution controls draw their spans from one random
stream per shard, so the paper's control numbers are reproduced exactly only with the paper's
shard partition (``section3.PARTITION``); target conditions do not depend on it. Matched pairs
and lags do not depend on the partition. Smoke runs use the first instances of shard 0 of the
paper's partition.

Outputs: ``results/belief_v2/e4_summary.json``, ``results/belief_v2/e5_summary.json``,
``results/phase4/validity_did/VALIDITY_DID_TABLE.json``,
``results/phase4/fixed_orientation/fixed_orientation.json``,
``results/causal_dynamics_v1/CD_SUMMARY_anchor_user_introduced_{model}.json``,
``results/causal_dynamics_v1/fixed_cohort/{results.md,restatement_source.json}``.
"""
from __future__ import annotations

from .section3 import F, f, prepare  # noqa: F401  (prepare is shared with Section 3)

ARMS = ("BASE", "TARGET_MASK", "CURRENT_MASK", "UNRELATED_MASK", "RANDOM_MASK")
SEC3 = f("data/bs1_belief_state/steps.jsonl", "data/belief/labels.npz", "data/belief_v2/{model}/pre_shard0.npz",
         "data/belief_v2/{model}/mentions_shard0.npz", "data/belief_v2/{model}/bases/dec_{model}_FULL_r0_L{layer}.npz")
INPUTS = {"Section 3 outputs": "run section 3 first in the same work directory"}


def _sharded(kind, out, script, *args, smoke_extra=()):
    full = f("--nshard", "{%s_n}" % kind, "--shards", "{%s_shards}" % kind, "--skip-if-exists", out, "--",
             script, *args)
    smoke = f("--nshard", "{%s_n}" % kind, "--shards", "0", "--skip-if-exists", out, "--", script, *args, *smoke_extra)
    return full, smoke


B_FULL, B_SMOKE = _sharded("blocking", "results/belief_v2/e4_lookback_{model}_L{layer}_shard@SHARD@.json",
                           "scripts/v2_e4_lookback.py", "--model", "{model}", "--n", "1200", smoke_extra=("--limit", "24"))
S_FULL, S_SMOKE = _sharded("substitution", "results/belief_v2/e5_substitution_{model}_L{patch_layer}_shard@SHARD@.json",
                           "scripts/v2_e5_substitution.py", "--model", "{model}", "--n", "1200", smoke_extra=("--limit", "24"))

STEPS = [
    dict(name="blocking", script="shards.py", paper="Table 16", smoke=B_SMOKE, full=B_FULL, needs=SEC3, makes=[]),
    dict(name="blocking_score", script="v2_e4_score.py", paper="Table 16 contrasts",
         smoke=f("--models", "{model}"), full=f("--models", "{model}"),
         needs=f("results/belief_v2/e4_lookback_{model}_L{layer}_shard0.json"), makes=[]),
    dict(name="substitution", script="shards.py", paper="Table 17", smoke=S_SMOKE, full=S_FULL, needs=SEC3, makes=[]),
    dict(name="substitution_score", script="v2_e5_score.py", paper="Table 17 contrasts",
         smoke=f("--models", "{model}"), full=f("--models", "{model}"),
         needs=f("results/belief_v2/e5_substitution_{model}_L{patch_layer}_shard0.json"), makes=[]),
]
for arm in ARMS:
    out = "results/phase4/stale_source/p4_{model}_%s_shard@SHARD@of{pairs_n}.json" % arm
    smoke_out = "results/phase4/stale_source/p4_{model}_%s_shard@SHARD@of27.json" % arm
    STEPS.append(dict(
        name=f"pairs_{arm.lower()}", script="shards.py", paper="Tables 18 to 20 (matched pairs)",
        smoke=f("--nshard", "27", "--shards", "0", "--skip-if-exists", smoke_out, "--",
                "scripts/phase4/p4_run.py", "--model", "{model}", "--arm", arm),
        full=f("--nshard", "{pairs_n}", "--shards", "{pairs_shards}", "--skip-if-exists", out, "--",
               "scripts/phase4/p4_run.py", "--model", "{model}", "--arm", arm),
        env={"LIG_QUERY_PROMPT": "v1"}, needs=f("data/raw/multiwoz22/db/hotel_db.json"), makes=[]))
STEPS += [
    dict(name="pairs_validity", script="phase4/p4_validity_did.py", paper="Table 19 (D_validity)",
         smoke=f("--models", "{model}"), full=f("--models", "{model}"), env={"LIG_QUERY_PROMPT": "v1"},
         needs=[], makes=[]),
    dict(name="pairs_fixed_outcome", script="phase4/p4_fixed_orientation.py", paper="Tables 18, 19 (D') and 20",
         smoke=f("--models", "{model}"), full=f("--models", "{model}"), needs=[], makes=[]),
    dict(name="pairs_repeated_key", script="phase4/repeated_key_check.py", paper="Appendix C.2 (repeated target slot in matched pairs)",
         smoke=f("--models", "{model}", "--out", "results/phase4/REPEATED_KEY_{model}.json"),
         full=f("--models", "{model}", "--out", "results/phase4/REPEATED_KEY_{model}.json"),
         needs=[], makes=f("results/phase4/REPEATED_KEY_{model}.json")),
    dict(name="lags", script="shards.py", paper="Table 21 (SGD lags)",
         smoke=f("--nshard", "1", "--shards", "0", "--skip-if-exists",
                 "results/causal_dynamics_v1/anchor/{model}/cda_{model}_shard@SHARD@of1.jsonl", "--",
                 "scripts/causal_dynamics/cd_run_anchor.py", "--model", "{model}", "--limit", "20", "--subdir", "anchor"),
         full=f("--nshard", "{lags_n}", "--shards", "{lags_shards}", "--skip-if-exists",
                "results/causal_dynamics_v1/anchor/{model}/cda_{model}_shard@SHARD@of{lags_n}.jsonl", "--",
                "scripts/causal_dynamics/cd_run_anchor.py", "--model", "{model}"),
         needs=f("data/sgd/sgd4_shared_v1.json", "data/sgd/data/dialogues.json"), makes=[]),
    dict(name="lags_summary", script="causal_dynamics/cd_analyze.py", paper="Table 21, Figure 3b",
         smoke=f("{model}", "--variant", "anchor"), full=f("{model}", "--variant", "anchor"), needs=[], makes=[]),
    dict(name="lags_fixed_cohort", script="causal_dynamics/cd_fixed_cohort.py", paper="Table 22",
         smoke=f("--models", "{model}"), full=f("--models", "{model}"), needs=[], makes=[]),
    dict(name="lags_restatements", script="causal_dynamics/cd_restatement_source.py", paper="Section 4.3 restatement counts",
         smoke=f("--models", "{model}"), full=f("--models", "{model}"), needs=f("data/sgd/data/dialogues.json"), makes=[]),
]
