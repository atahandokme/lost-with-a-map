"""Section 5: natural failures of the Base LM (Figure 3c, Tables 23 to 27, Appendix D).

What the steps reproduce, in order. ``{model}`` is the preset (a registry key). Counts are those of
a full run of one checkpoint; the paper's panel and its totals are given where they differ.

A. Base LM histories on the 500 profile goals (Appendix A.2, Table 4)
   profile_histories     source_binding_v2/sb_e2e.py, closed loop with search prompt v2, Base LM arm.
                         Full: 500 goals in 8 shards -> results/source_binding_v2/e2e/{model}/test500/
                         BASE_a0_b0_shard{0..7}of8.json. Smoke: 5 goals of shard 2 (goals 991063,
                         991351, 991689, 992164, 992451; the last is the Figure 1 goal).
   phenotypes            breakpoint/bp_phenotypes.py: per search turn the defect families (omission,
                         extra, stale value, ...) and the omission-only turns.
                         -> results/breakpoint_v2/PHENOTYPES_{model}.jsonl

B. Slot-presence probe of the checkpoint and its calibration (Section 6.1, Table 5)
   multiwoz_turns        run_bs1_belief_state.py --stage build: one record per MultiWOZ 2.2 user turn
                         from the upstream MultiWOZ 2.2 and EmoWOZ files (71,462 turns; sha256 checked).
   probe_sites_train/dev breakpoint/bp_extract_recorded.py: decision-site states (search prompt v2, all
                         layers) and the model's own query on the 22,083 training and 2,441 development
                         sites. Smoke: the first 40 of each.
   probe_fit             breakpoint/bp_fit.py: per layer, eight logistic slot heads (and domain,
                         request and emitted-slot heads), L2 chosen on the development sites.
                         Smoke (--sample): fits the 40-site sample into data/breakpoint_v2/smoke/probes.
   calibration_histories sb_e2e.py on the 420 simulator development goals (smoke: 4 goals).
   calibration_sites     breakpoint/bp_extract_sim.py --split dev: decision-site states and value margins.
   calibration           breakpoint/bp_analyze.py calibrate: layer by pooled AUROC, Platt map, tau_z.
                         -> results/breakpoint_v2/CALIBRATION_{model}.json (smoke: .../smoke/...).
   use_smoke_probe       smoke only: the sample probe and its calibration become the run's probe, so the
                         later steps run end to end. A pipeline check: it is not a usable probe.
   Every checkpoint gets its own probe and calibration; another model's parameters are never reused.
   A full run skips every fitting step whose product (probe or calibration file) already exists, and
   the sharded steps resume shard by shard.

C. Omission profiles and slot forcing (Section 5.2, Tables 23 to 26)
   profile_sites         bp_extract_sim.py --split test500: replays every stored search turn, asserts
                         the replayed user turns and the regenerated draft equal the stored ones, stores
                         the decision-site state and the conditional value margins.
   profiles              bp_analyze.py apply: one profile per missing slot on omission-only turns
                         (rule of Appendix D.1: p >= .70 active, p <= .30 inactive, margin vs tau_z).
                         -> results/breakpoint_v2/EVENTS_{model}.jsonl. Paper: 1,241 omissions over seven
                         checkpoints (192 Structure, 348 Ambiguous, 66 Binding, 635 Deployment).
   profile_boundaries    breakpoint/profile_boundaries.py: ties at the rule's thresholds (Appendix D.1: no posterior
                         at exactly .70 or .30, no margin at +-tau_z, the two zero margins labeled by the posterior,
                         every Binding and Deployment omission above p = .70). Pooled: pass the seven checkpoints.
   slot_forcing          breakpoint/s53_run.py --family omex: draft + "; {slot}:", at most 12 new tokens.
                         -> results/section53/full/{model}/s53_omex_shard0of1.jsonl. Paper: 1,077 forced
                         omissions over six checkpoints (no Llama-70B-IT run).
   forcing_summary       breakpoint/s53_analyze.py: repair by profile, listed-variant criterion.
   forcing_criteria      breakpoint/s53_strict.py: repairs under the listed-variant and the strict
                         criterion with denominators, and the profile differences with goal-clustered
                         intervals (Tables 24 to 26). -> results/section53/S53_STRICT_{model}.json. The paper's
                         pooled rows need the six checkpoints: s53_strict.py qwen7b llama8b mistral7b olmo7b
                         olmo32b qwen72b (shared goals and, in differences_within_checkpoints, goals resampled
                         within each checkpoint).
   forcing_checks        breakpoint/forcing_checks.py: repair by margin sign, whether the probe adds to the margin
                         (out-of-fold AUROC, grouped by goal), database equivalence lost and gained per profile
                         (Appendix D.2). The paper's numbers need the six checkpoints: forcing_checks.py qwen7b llama8b
                         mistral7b olmo7b olmo32b qwen72b (.789 and .165 by margin sign; AUROC .863, .863, .709, .710).
   forcing_strict_eligibility  optional: the same with --eligibility strict, the sensitivity of Appendix D.2
                         (only turns whose stated draft values equal the reference exactly; rescue_summary.py
                         takes the same option).
   omission_rescue       breakpoint/omission_rescue.py: the frozen SAC-P replayed offline on every omission
                         (logged draft, the turn's window, the stored decision-site state); rescued when the
                         controller's query holds the slot with its current value (Section 6.3, Table 35).
                         -> results/breakpoint_v2/RESCUE_{model}_per_event.json
   rescue_summary        breakpoint/rescue_summary.py: rescue by profile with goal-clustered intervals for
                         the preset. The paper's pooled row (Deployment 584/635 = .920, Binding 26/66 = .394,
                         difference +.526) needs the seven checkpoints in the paper's order:
                         rescue_summary.py qwen7b llama8b mistral7b olmo7b olmo32b qwen72b llama70b

D. Masking superseded evidence in natural errors (Section 5.1, Table 27; search prompt v1)
   stale_discovery       phase5/p5_discover.py: Base LM run with full trajectory capture on goal
                         positions 0 to 2,999, update events with located source spans.
                         Smoke: 6 goals (shard 499 of 500, includes goal 1001709 of Appendix F.3).
   stale_discovery_6000  full only: positions 3,000 to 5,999 (the paper ran this rung for Qwen-7B-IT
                         and Llama-8B-IT only; Table 4).
   stale_replay_<ARM>    phase5/p5_replay.py: the stored prefixes with the superseded mention, the current
                         mention, an unrelated value or a random span masked (and the unmasked BASE).
   stale_summary         phase5/p5b_analyze.py: repair and break rates. Paper: 17/28 (Qwen-7B-IT) and
                         47/121 (Llama-8B-IT); masking current mentions breaks 624/692 and 592/702.

Released diagnostics: the dataset's omission_profiles configuration holds the paper's profiles and
forcing results for seven checkpoints; analyse them without running anything here. The two checks of
Appendix D run on it directly (no GPU, no model):
   python lostmap/paper/scripts/breakpoint/profile_boundaries.py qwen7b llama8b mistral7b olmo7b olmo32b qwen72b llama70b --dataset DIR
   python lostmap/paper/scripts/breakpoint/forcing_checks.py qwen7b llama8b mistral7b olmo7b olmo32b qwen72b --dataset DIR
A new model's own errors come from parts A, C and D above.
"""
from __future__ import annotations

import os
from pathlib import Path

from . import closed_loop_inputs as I
from .section3 import place_upstream

V2, V1 = {"LIG_QUERY_PROMPT": "v2"}, {"LIG_QUERY_PROMPT": "v1"}
SB = "source_binding_v2/sb_e2e.py"
E2E = "results/source_binding_v2/e2e/{model}"
SMOKE_E2E = "results/source_binding_v2/smoke/{model}"
SHARDS = lambda script, n, out, *args, only=None: (["--script", script, "--nshard", str(n)] + (["--only", *map(str, only)] if only else [])
                                                   + ["--out", out, "--", *args])
PROBE = ["data/breakpoint_v2/probes/{model}.npz", "results/breakpoint_v2/CALIBRATION_{model}.json"]
MASKS = ("BASE", "STALE_MASK", "CURRENT_MASK", "UNRELATED_MASK", "RANDOM_MASK")

STEPS = [
    # A. Base LM histories on the profile goals
    {"name": "profile_histories", "script": "run_shards.py", "env": V2, "paper": "Base LM histories, 500 profile goals",
     "smoke": SHARDS(SB, 8, SMOKE_E2E + "/test500/BASE_a0_b0_shard{shard}of{nshard}_limit40.json",
                     "--model", "{model}", "--arm", "BASE", "--split", "test500", "--shard", "{shard}", "--nshard", "{nshard}", "--limit", "40", only=[2]),
     "full": SHARDS(SB, 8, E2E + "/test500/BASE_a0_b0_shard{shard}of{nshard}.json",
                    "--model", "{model}", "--arm", "BASE", "--split", "test500", "--shard", "{shard}", "--nshard", "{nshard}"),
     "makes_smoke": [SMOKE_E2E + "/test500/BASE_a0_b0_shard2of8_limit40.json"],
     "makes_full": [E2E + f"/test500/BASE_a0_b0_shard{i}of8.json" for i in range(8)]},
    {"name": "place_profile_histories", "script": "place_file.py", "modes": ("smoke",), "paper": "smoke: the 5 histories stand in for shard 2",
     "smoke": [SMOKE_E2E + "/test500/BASE_a0_b0_shard2of8_limit40.json", E2E + "/test500/BASE_a0_b0_shard2of8.json"], "full": [],
     "makes_smoke": [E2E + "/test500/BASE_a0_b0_shard2of8.json"]},
    {"name": "phenotypes", "script": "breakpoint/bp_phenotypes.py", "env": V2, "paper": "omission-only turns",
     "smoke": ["{model}", "--allow-partial"], "full": ["{model}"], "makes": ["results/breakpoint_v2/PHENOTYPES_{model}.jsonl"]},
    # B. Probe of this checkpoint
    {"name": "multiwoz_turns", "script": "run_bs1_belief_state.py", "paper": "MultiWOZ 2.2 turn records (upstream data)",
     "smoke": ["--stage", "build"], "full": ["--stage", "build"], "makes": ["data/bs1_belief_state/steps.jsonl"]},
    {"name": "probe_sites_train", "script": "run_shards.py", "env": V2, "paper": "22,083 probe-training sites",
     "smoke": ["--script", "breakpoint/bp_extract_recorded.py", "--nshard", "1", "--out", "data/breakpoint_v2/smoke/{model}/rec_train_shard{shard}of{nshard}.json",
               "--", "--model", "{model}", "--split", "train", "--limit", "40"],
     "full": SHARDS("breakpoint/bp_extract_recorded.py", 8, "data/breakpoint_v2/recorded/{model}/rec_train_shard{shard}of{nshard}.json",
                    "--model", "{model}", "--split", "train", "--shard", "{shard}", "--nshard", "{nshard}"),
     "needs": ["data/bs1_belief_state/steps.jsonl"],
     "makes_smoke": ["data/breakpoint_v2/smoke/{model}/rec_train_shard0of1.json"],
     "makes_full": PROBE[:1]},
    {"name": "probe_sites_dev", "script": "run_shards.py", "env": V2, "paper": "2,441 development sites (L2 selection)",
     "smoke": ["--script", "breakpoint/bp_extract_recorded.py", "--nshard", "1", "--out", "data/breakpoint_v2/smoke/{model}/rec_dev_shard{shard}of{nshard}.json",
               "--", "--model", "{model}", "--split", "dev", "--limit", "40"],
     "full": SHARDS("breakpoint/bp_extract_recorded.py", 2, "data/breakpoint_v2/recorded/{model}/rec_dev_shard{shard}of{nshard}.json",
                    "--model", "{model}", "--split", "dev", "--shard", "{shard}", "--nshard", "{nshard}"),
     "needs": ["data/bs1_belief_state/steps.jsonl"],
     "makes_smoke": ["data/breakpoint_v2/smoke/{model}/rec_dev_shard0of1.json"],
     "makes_full": PROBE[:1]},
    {"name": "probe_fit", "script": "breakpoint/bp_fit.py", "env": V2, "paper": "slot-presence probe (Table 5)",
     "smoke": ["--model", "{model}", "--sample"], "full": ["--model", "{model}"],
     "makes_smoke": ["data/breakpoint_v2/smoke/probes/{model}.npz"], "makes_full": PROBE[:1]},
    {"name": "calibration_histories", "script": "run_shards.py", "env": V2, "paper": "Base LM histories, 420 simulator development goals",
     "smoke": SHARDS(SB, 1, SMOKE_E2E + "/dev/BASE_a0_b0_shard{shard}of{nshard}_limit4.json",
                     "--model", "{model}", "--arm", "BASE", "--split", "dev", "--shard", "{shard}", "--nshard", "{nshard}", "--limit", "4"),
     "full": SHARDS(SB, 4, E2E + "/dev/BASE_a0_b0_shard{shard}of{nshard}.json",
                    "--model", "{model}", "--arm", "BASE", "--split", "dev", "--shard", "{shard}", "--nshard", "{nshard}"),
     "makes_smoke": [SMOKE_E2E + "/dev/BASE_a0_b0_shard0of1_limit4.json"],
     "makes_full": PROBE[1:]},
    {"name": "place_calibration_histories", "script": "place_file.py", "modes": ("smoke",), "paper": "smoke: 4 histories stand in for the 420",
     "smoke": [SMOKE_E2E + "/dev/BASE_a0_b0_shard0of1_limit4.json", E2E + "/dev/BASE_a0_b0_shard0of1.json"], "full": [],
     "makes_smoke": [E2E + "/dev/BASE_a0_b0_shard0of1.json"]},
    {"name": "calibration_sites", "script": "run_shards.py", "env": V2, "paper": "simulator development turns (calibration)",
     "smoke": ["--script", "breakpoint/bp_extract_sim.py", "--nshard", "1", "--out", "data/breakpoint_v2/sim/{model}/sim_dev_shard{shard}of{nshard}.json",
               "--", "--model", "{model}", "--split", "dev"],
     "full": SHARDS("breakpoint/bp_extract_sim.py", 4, "data/breakpoint_v2/sim/{model}/sim_dev_shard{shard}of{nshard}.json",
                    "--model", "{model}", "--split", "dev", "--shard", "{shard}", "--nshard", "{nshard}"),
     "makes_smoke": ["data/breakpoint_v2/sim/{model}/sim_dev_shard0of1.json"],
     "makes_full": PROBE[1:]},
    {"name": "calibration", "script": "breakpoint/bp_analyze.py", "env": V2, "paper": "decision layer, Platt map, tau_z",
     "smoke": ["calibrate", "--model", "{model}", "--sample"], "full": ["calibrate", "--model", "{model}"],
     "makes_smoke": ["results/breakpoint_v2/smoke/CALIBRATION_{model}.json"], "makes_full": PROBE[1:]},
    {"name": "use_smoke_probe", "script": "place_file.py", "modes": ("smoke",), "paper": "smoke: the sample probe stands in for the fitted one",
     "smoke": ["data/breakpoint_v2/smoke/probes/{model}.npz", PROBE[0],
               "data/breakpoint_v2/smoke/probes/{model}.json", "data/breakpoint_v2/probes/{model}.json",   # its checkpoint record
               "results/breakpoint_v2/smoke/CALIBRATION_{model}.json", PROBE[1]], "full": [],
     "makes_smoke": PROBE},
    # C. Profiles and slot forcing
    {"name": "profile_sites", "script": "run_shards.py", "env": V2, "paper": "decision sites and margins of the profile goals",
     "smoke": ["--script", "breakpoint/bp_extract_sim.py", "--nshard", "1", "--out", "data/breakpoint_v2/sim/{model}/sim_test500_shard{shard}of{nshard}.json",
               "--", "--model", "{model}", "--split", "test500"],
     "full": SHARDS("breakpoint/bp_extract_sim.py", 8, "data/breakpoint_v2/sim/{model}/sim_test500_shard{shard}of{nshard}.json",
                    "--model", "{model}", "--split", "test500", "--shard", "{shard}", "--nshard", "{nshard}"),
     "makes_smoke": ["data/breakpoint_v2/sim/{model}/sim_test500_shard0of1.json"],
     "makes_full": [f"data/breakpoint_v2/sim/{{model}}/sim_test500_shard{i}of8.json" for i in range(8)]},
    {"name": "profiles", "script": "breakpoint/bp_analyze.py", "env": V2, "paper": "omission profiles (Table 23, Figure 3c)",
     "smoke": ["apply", "--model", "{model}"], "full": ["apply", "--model", "{model}"], "needs": PROBE,
     "makes": ["results/breakpoint_v2/EVENTS_{model}.jsonl"]},
    {"name": "profile_boundaries", "script": "breakpoint/profile_boundaries.py", "paper": "ties at the profile thresholds (Appendix D.1)",
     "smoke": ["{model}", "--out", "results/breakpoint_v2/PROFILE_BOUNDARIES_{model}.json"], "full": ["{model}", "--out", "results/breakpoint_v2/PROFILE_BOUNDARIES_{model}.json"],
     "needs": ["results/breakpoint_v2/EVENTS_{model}.jsonl", "results/breakpoint_v2/CALIBRATION_{model}.json"],
     "makes": ["results/breakpoint_v2/PROFILE_BOUNDARIES_{model}.json"]},
    {"name": "slot_forcing", "script": "breakpoint/s53_run.py", "env": V2, "paper": "slot forcing (Table 24)",
     "smoke": ["--model", "{model}", "--family", "omex"], "full": ["--model", "{model}", "--family", "omex"],
     "makes": ["results/section53/full/{model}/s53_omex_shard0of1.jsonl"]},
    {"name": "forcing_summary", "script": "breakpoint/s53_analyze.py", "env": V2, "paper": "repair by profile (Tables 24, 25)",
     "smoke": ["full", "{model}"], "full": ["full", "{model}"], "makes": ["results/section53/S53_SUMMARY_full_{model}.json"]},
    {"name": "forcing_criteria", "script": "breakpoint/s53_strict.py", "paper": "both repair criteria (Table 26)",
     "smoke": ["{model}", "--out", "results/section53/S53_STRICT_{model}.json"], "full": ["{model}", "--out", "results/section53/S53_STRICT_{model}.json"],
     "makes": ["results/section53/S53_STRICT_{model}.json"]},
    {"name": "forcing_checks", "script": "breakpoint/forcing_checks.py", "paper": "margin, probe and database checks of slot forcing (Appendix D.2)",
     "smoke": ["{model}", "--out", "results/section53/FORCING_CHECKS_{model}.json"], "full": ["{model}", "--out", "results/section53/FORCING_CHECKS_{model}.json"],
     "needs": ["results/section53/full/{model}/s53_omex_shard0of1.jsonl"], "makes": ["results/section53/FORCING_CHECKS_{model}.json"]},
    {"name": "forcing_strict_eligibility", "script": "breakpoint/s53_strict.py", "optional": True,
     "paper": "Appendix D.2 sensitivity: only turns whose stated values equal the reference exactly",
     "smoke": ["{model}", "--eligibility", "strict", "--out", "results/section53/S53_STRICT_ELIGIBILITY_{model}.json"],
     "full": ["{model}", "--eligibility", "strict", "--out", "results/section53/S53_STRICT_ELIGIBILITY_{model}.json"],
     "makes": ["results/section53/S53_STRICT_ELIGIBILITY_{model}.json"]},
    {"name": "omission_rescue", "script": "breakpoint/omission_rescue.py", "env": V2, "paper": "controller rescue per omission (Table 35)",
     "smoke": ["--model", "{model}"], "full": ["--model", "{model}"], "needs": PROBE + ["results/breakpoint_v2/EVENTS_{model}.jsonl"],
     "makes": ["results/breakpoint_v2/RESCUE_{model}_per_event.json"]},
    {"name": "rescue_summary", "script": "breakpoint/rescue_summary.py", "paper": "rescue rates and intervals (Table 35, Section 6.3)",
     "smoke": ["{model}", "--out", "results/breakpoint_v2/RESCUE_SUMMARY_{model}.json"], "full": ["{model}", "--out", "results/breakpoint_v2/RESCUE_SUMMARY_{model}.json"],
     "makes": ["results/breakpoint_v2/RESCUE_SUMMARY_{model}.json"]},
    # D. Stale-value replay (search prompt v1)
    {"name": "stale_discovery", "script": "run_shards.py", "env": V1, "paper": "natural stale-value errors, goal positions 0 to 2,999",
     "smoke": SHARDS("phase5/p5_discover.py", 500, "results/phase5/discovery/p5disc_{model}_n3000_shard{shard}of{nshard}.json",
                     "--model", "{model}", "--ngoals", "3000", "--shard", "{shard}", "--nshard", "{nshard}", only=[499]),
     "full": SHARDS("phase5/p5_discover.py", 10, "results/phase5/discovery/p5disc_{model}_n3000_shard{shard}of{nshard}.json",
                    "--model", "{model}", "--ngoals", "3000", "--shard", "{shard}", "--nshard", "{nshard}"),
     "makes_smoke": ["results/phase5/discovery/p5disc_{model}_n3000_shard499of500.json"],
     "makes_full": [f"results/phase5/discovery/p5disc_{{model}}_n3000_shard{i}of10.json" for i in range(10)]},
    {"name": "stale_discovery_6000", "script": "run_shards.py", "env": V1, "modes": ("full",), "paper": "goal positions 3,000 to 5,999 (paper: Qwen-7B-IT, Llama-8B-IT)",
     "smoke": [], "full": SHARDS("phase5/p5_discover.py", 10, "results/phase5/discovery/p5disc_{model}_n6000_s3000_shard{shard}of{nshard}.json",
                                 "--model", "{model}", "--ngoals", "6000", "--start", "3000", "--shard", "{shard}", "--nshard", "{nshard}"),
     "makes_full": [f"results/phase5/discovery/p5disc_{{model}}_n6000_s3000_shard{i}of10.json" for i in range(10)]},
] + [
    {"name": f"stale_replay_{arm.lower()}", "script": "phase5/p5_replay.py", "env": V1, "paper": f"masking arm {arm} (Table 27)",
     "smoke": ["--model", "{model}", "--arm", arm], "full": ["--model", "{model}", "--arm", arm],
     "makes": [f"results/phase5/replay/p5rep_{{model}}_{arm}_shard0of1.json"]} for arm in MASKS
] + [
    {"name": "stale_summary", "script": "phase5/p5b_analyze.py", "paper": "repair and break rates (Table 27)",
     "smoke": ["{model}"], "full": ["{model}"]},
]


def _escape_shard_placeholders(steps):
    """The launcher fills {model} with str.format; run_shards.py fills {shard} and {nshard} itself."""
    for s in steps:
        for mode in ("smoke", "full"):
            s[mode] = [a.replace("{shard}", "{{shard}}").replace("{nshard}", "{{nshard}}") for a in s[mode]]


_escape_shard_placeholders(STEPS)

INPUTS = {
    "data/raw/multiwoz22/db/*_db.json": "MultiWOZ 2.2 database tables, shipped with the package (lostmap/assets)",
    "results/phase5/universe/universe_{3000,6000}.json": "dataset manifests/simulator_goals.parquet (positions 0 to 5,999)",
    "results/source_binding_v2/MANIFESTS.json": "dataset manifests/simulator_goals.parquet (profile_goal, simulator_development, stale_replay_3000)",
    "data/breakpoint_v2/probes/{model}.npz, results/breakpoint_v2/CALIBRATION_{model}.json":
        "fitted by probe_fit and calibration (smoke runs: the sample probe, placed by use_smoke_probe)",
    "data/raw/multiwoz22/ (dialogues, schema.json, dialog_acts.json), data/raw/emowoz/":
        "upstream MultiWOZ 2.2 and EmoWOZ releases, linked from $LOSTMAP_MULTIWOZ22 and $LOSTMAP_EMOWOZ; read by multiwoz_turns only",
    "ConvLab-3": "CONVLAB_SRC, a checkout at commit 49503995689a6e80c5f09e83162a6f6c2c2ac8fb (its runtime packages come with `.[experiments]`); its BERT NLU (built on bert-base-uncased) is downloaded on first use",
}


def prepare(work, data, mode, preset="qwen7b"):
    """Place the database and the goal lists. The probe and its calibration are fitted by this section's steps."""
    work = Path(work)
    I.place_database(work)
    place_upstream(work, ("multiwoz22", "emowoz"))          # MultiWOZ 2.2 and EmoWOZ for the turn records
    data = data or os.environ.get("LOSTMAP_DATASET")
    if data:
        written = I.place_goal_lists(work, data)
        if written:
            print("placed goal lists:", ", ".join(written))
    elif not (work / "results/source_binding_v2/MANIFESTS.json").exists():
        raise SystemExit("Pass --data (the dataset directory or Hub id) or set LOSTMAP_DATASET: the goal lists come from its manifests.")
