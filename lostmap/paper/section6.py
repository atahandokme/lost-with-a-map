"""Section 6: the State-Action Controller and its baselines (Figure 4, Table 1, Appendix E).

What the steps reproduce, in order. ``{model}`` is the preset. Full runs use the paper's goal lists:
TEST1000 (1,000 held-out goals in 32 shards) for Table 1 and DEV500 (500 development goals) for the
development comparisons. Smoke runs use the first 2 goals of shard 0 of 32 (TEST1000 goals 1035487 and
1035999 for every arm; DEV500 goals 1035585 and 1036575 for the development steps).

A. Table 1 arms (section6/closed_loop.py; one runner, one --arm per method; search prompt v2)
   base                  Base LM: the draft is executed.
   sac_c / sac_p / sac_b SAC at (.90,.30), (.70,.50), (.50,.50); needs the checkpoint's slot-presence
                         probe and calibration (Section 5 steps probe_fit and calibration; run
                         Section 5 first in the same work directory). No extra model call.
   oracle                Oracle Query (reference state of the draft's domain; a privileged reference).
   pdst_k0               Prompted DST, zero-shot: one more call per decision (96 new tokens).
   retrieval_pool        section6/icdst_build_pool.py: the 56,728 MultiWOZ 2.2 training turns with their
                         states; the retriever keeps the 33,692 whose executable state covers exactly
                         one of the three domains and draws exemplars of the draft's domain.
   retrieval_embeddings  section6/icdst_embed_pool.py: all-mpnet-base-v2 keys of the pool.
   pdst_k5 / pdst_k10    Prompted DST with 5 or 10 retrieved exemplars.
   t5_corpus             t5dst/build_data.py: MultiWOZ 2.2 states in the query format.
   t5_matched_corpus     t5dst/build_matched.py: the 22,083 probe-training sites (sha256 7fb4ec0f...)
                         and the 5,605 selection turns (sha256 117c95f3...).
   t5_train              t5dst/train_t5dst_matched.py: T5-small, 5 epochs, selection by validation
                         joint-goal accuracy (the paper selected epoch 5, JGA .5260). Smoke: 64 training
                         and 32 validation rows, one epoch, into data/t5dst_smoke (proves the path only).
   t5dst                 T5-DST arm with the selected epoch of the trained tracker.
   edit_composition      section6/edit_composition.py: what SAC-P changes (deletions, illegal deletions,
                         additions, replacements on goal-domain drafts) and the legality-only rescoring of
                         the Base LM drafts (Table 34). For the five-model totals of the paper (21,591
                         edits; exact .355 -> .500) pass the five checkpoints' runs to the script directly.
   table1_stats          full only: section6/panel5_stats.py, Table 1 levels and the paired contrasts of
                         Table 37 (needs all five panel checkpoints). Table 1 itself:
                         python -m lostmap figures --from runs --input WORK.

B. Development comparisons (Appendix E.1, E.2; DEV500)
   dev_base              Base LM on DEV500 with decision-layer states saved (--save-states).
   dev_sac_c/p/b         full only: the three operating points on DEV500 (Table 28; the paper used
                         Qwen-7B-IT and Llama-8B-IT).
   dev_sac_c_noprotect   SAC at (.90,.30) without the evidence veto (Table 29).
   selector_attribution  section6/selector_attribution_replay.py: offline replay of the DEV500 Base turns
                         with the selector replaced (resolver only, observable text, shuffled, rate-matched
                         random; 1,000 draws each in the paper, 3 in the smoke) (Table 30).

C. Human-authored dialogues (Section 6.4, Table 40; fixed histories, no task success)
   human_population      section6/realtext_build.py: 4,490 MultiWOZ 2.2 test turns with one executable
                         domain and at least one constraint.
   human_replay          section6/realtext_replay.py --baselines 0: Base LM draft and SAC-P edit per turn.
                         Smoke: the first 5 turns.
   human_summary         section6/realtext_summary.py: exact-query accuracy, database equivalence, broken
                         correct drafts and edited turns with dialogue-clustered intervals (Table 40). The
                         paper's row averages the five panel checkpoints: pass them all to the script
                         (exact .184 -> .353, database equivalence .268 -> .430, broken .0107).

E. Text selectors (Section 6.3 "the probe also outperforms trained TF-IDF and encoder classifiers"; Tables 31 to 33).
   Uses the probe's training sites (Section 5 multiwoz_turns), its calibration turns (Section 5 calibration_histories and
   calibration_sites: run Section 5 in the same work directory first), the Base LM runs and the human-authored population.
   text_windows          section6/text_windows.py: the windows of the 22,083 training and 2,441 development sites, the
                         simulator development turns, the TEST1000 Base LM turns and the 4,490 human-authored turns.
   text_encode           section6/text_encode.py (GPU): all-mpnet-base-v2 embeddings of every window set.
   text_t5               section6/t5_presence.py (GPU): the slots the trained T5-DST predicts for each window.
   text_states_test/e11  section6/decision_states.py (GPU): decision-layer states of the logged turns (the regenerated
                         draft is checked against the logged one).
   text_fit_bow/enc      section6/text_fit.py: tf-idf and encoder classifiers, L2 chosen on the development sites, Platt
                         map on the probe's calibration turns.
   text_replay_test/e11  section6/text_replay.py: the same .70/.50 controller with p from the probe, each classifier or
                         T5 presence, on identical drafts and windows.
   text_report           section6/text_report.py: Tables 31 to 33 (Qwen-7B-IT TEST1000 exact .737 probe, .699 tf-idf,
                         .693 encoder, .725 T5 presence; human-authored .368, .346, .339, .408).
   failure_causes        section6/failure_causes.py: primary cause of each SAC-P query that stays inexact on the
                         human-authored turns (Table 41; Qwen-7B-IT 2,839 inexact, (ii) .415).
   Smoke runs use the 5 smoke TEST1000 turns and the first 20 human-authored turns for the GPU parts.

F. Latency (Section 6.3, Table 39). Optional step `latency` (run it by name): the first 300 logged TEST1000 decisions, batch
   size 1, one GPU; Base LM draft, SAC-P overhead and added memory (plus the text selectors and T5 presence when their files
   exist). Hardware-dependent; not expected to equal the paper's 5.1 ms / 6.5 ms and 8 MB.

D. Naturalized user language (Section 6.4, Table 42). Optional steps: run them by name, e.g.
   python -m lostmap run --section 6 --smoke --only paraphrase_base paraphrase_sac_p
   paraphrase_base / paraphrase_sac_p
                         closed_loop.py --paraphrase cache: every simulated user turn is replaced by its
                         rewrite from a local cache (results/section6/paraphrase/PARAPHRASE_CACHE.jsonl).
                         No rewrites are distributed: the cache is written by an explicit
                         `closed_loop.py --paraphrase api` run with OPENAI_API_KEY (a paid service, never
                         started here), which rewrites with gpt-4o-mini-2024-07-18 at temperature 0 under
                         a faithfulness gate (every act value must survive; one retry; otherwise the
                         template is kept, an empty cache entry). A turn without a cached rewrite stops
                         the run; no external call is made in cache mode.
   paraphrase_stats      full only, opt-in: section6/paraphrase_report.py, template against naturalized gains
                         paired by goal (Table 42; needs runs and runs_paraphrase of the five checkpoints).

G. Multi-domain turns (Appendix E.6, Table 43; fixed prefix, no execution). Optional steps (multidomain/*.py); run them by
   name, in this order: md_population md_states_train md_states_dev md_states_test md_fit md_text_fit md_select md_eval
   md_t5_data md_t5_train md_t5_decode md_pdst_k0 md_pdst_k10 md_report. They need the Section 5 calibration (decision
   layer) and turn records in the same work directory; md_pdst_k10 also needs retrieval_pool and retrieval_embeddings.
   md_population         every turn with an executable constraint: train 46,809, dev 6,219, test 6,176 (1,686
                         multi-domain); checked against the paper's checksums. Smoke: 40/20/10 dialogues.
   md_states_<split>     (GPU) decision-layer states of the Base-MD prompt (one query line per domain); dev and test
                         also generate the Base-MD draft (8 train, 4 dev, 4 test shards as in the paper).
   md_fit / md_text_fit  SAC-MD readout heads (domain, domain-qualified slots) and the SAC-MD-Text bag-of-words heads,
                         L2 by dev loss, Platt map on dev.
   md_select             domain thresholds on dev only (paper: Qwen-7B-IT SAC-MD (.6, .02), Text (.7, .02);
                         Llama-8B-IT (.7, .02), (.9, .02)).
   md_eval               Base-MD, SAC-MD, SAC-MD-Text on the test turns.
   md_t5_data/train/decode  T5-DST-MD: t5-small trained on the full multi-domain state (46,805 examples; the
                         trainer of t5_train, epoch by validation joint goal accuracy), decoded on the test turns.
   md_pdst_k0 / k10      (GPU) PDST-MD, zero-shot and with 10 retrieved exemplars (3 shards).
   md_report             Table 43 and the contrasts; the paper's table: md_report.py qwen7b llama8b
                         (SAC-MD minus Base-MD +.078 and +.091; minus SAC-MD-Text +.011 and +.022).
"""
from __future__ import annotations

import os
from pathlib import Path

from . import closed_loop_inputs as I
from .section3 import place_upstream

V2 = {"LIG_QUERY_PROMPT": "v2"}
CL = "section6/closed_loop.py"
LSX = {"sac_c": ("LSX__R-CUE__D-30__V-HIST__P-EV", [".90", ".30"]), "sac_p": ("LSX__R-CUE__A-70__D-50__V-HIST__P-EV", [".70", ".50"]),
       "sac_b": ("LSX__R-CUE__A-50__D-50__V-HIST__P-EV", [".50", ".50"])}
PROBE = ["data/breakpoint_v2/probes/{model}.npz", "results/breakpoint_v2/CALIBRATION_{model}.json"]


def arm_step(name, arm_id, arm_args, paper, split="test1000", needs=(), modes=("smoke", "full"), optional=False, smoke_extra=(), full_extra=()):
    """One closed-loop arm: smoke = 2 goals of shard 0 of 32, full = all 32 shards (resumable)."""
    sub = "_paraphrase" if arm_id.endswith("__PARAPHRASE") else ""
    common = ["--model", "{model}", "--split", split, "--shard", "{shard}", "--nshard", "{nshard}", *arm_args]
    smoke_out = f"results/section6/smoke{sub}/{{model}}/{arm_id}/{split}_shard{{shard}}of{{nshard}}.json"
    full_out = f"results/section6/runs{sub}/{{model}}/{arm_id}/{split}_shard{{shard}}of{{nshard}}.json"
    return {"name": name, "script": "run_shards.py", "env": V2, "paper": paper, "needs": list(needs), "modes": modes, "optional": optional,
            "smoke": ["--script", CL, "--nshard", "32", "--only", "0", "--out", smoke_out, "--", *common, "--smoke", "2", *smoke_extra],
            "full": ["--script", CL, "--nshard", "32", "--out", full_out, "--", *common, *full_extra],
            "makes_smoke": [smoke_out.format(shard=0, nshard=32, model="{model}")],
            "makes_full": [full_out.format(shard=i, nshard=32, model="{model}") for i in range(32)]}


MDS = "results/multidomain"


def md_states(split, n, draft):
    out = "data/multidomain/{model}/" + split + "_shard{shard}of{nshard}.json"
    cmd = ["--", "--model", "{model}", "--split", split, "--shard", "{shard}", "--nshard", "{nshard}"] + (["--draft"] if draft else [])
    return {"name": f"md_states_{split}", "script": "run_shards.py", "env": V2, "optional": True, "paper": f"Table 43: Base-MD states{' and drafts' if draft else ''}, {split} (GPU)",
            "needs": [MDS + f"/md_{split}.jsonl", "results/breakpoint_v2/CALIBRATION_{model}.json"],
            "smoke": ["--script", "multidomain/md_extract.py", "--nshard", "1", "--out", out] + cmd,
            "full": ["--script", "multidomain/md_extract.py", "--nshard", str(n), "--out", out] + cmd,
            "makes_smoke": [f"data/multidomain/{{model}}/{split}_shard0of1.json"],
            "makes_full": [f"data/multidomain/{{model}}/{split}_shard{i}of{n}.json" for i in range(n)]}


def md_pdst(k):
    out = MDS + "/pdst/{model}_k" + str(k) + "/test_shard{shard}of{nshard}.json"
    cmd = ["--", "--model", "{model}", "--k", str(k), "--shard", "{shard}", "--nshard", "{nshard}"]
    return {"name": f"md_pdst_k{k}", "script": "run_shards.py", "env": V2, "optional": True, "paper": f"Table 43: PDST-MD, k = {k} (GPU)",
            "needs": [MDS + "/md_test.jsonl"] + (["results/section6/icdst/ICDST_POOL_train.json", "data/section6/icdst/all_mpnet_base_v2/train_emb.npy"] if k else []),
            "smoke": ["--script", "multidomain/md_pdst.py", "--nshard", "1", "--out", out] + cmd,
            "full": ["--script", "multidomain/md_pdst.py", "--nshard", "3", "--out", out] + cmd,
            "makes_smoke": [MDS + f"/pdst/{{model}}_k{k}/test_shard0of1.json"],
            "makes_full": [MDS + f"/pdst/{{model}}_k{k}/test_shard{i}of3.json" for i in range(3)]}


MD_STEPS = [
    {"name": "md_population", "script": "multidomain/md_population.py", "env": V2, "optional": True, "paper": "Table 43: turn populations",
     "smoke": ["--smoke"], "full": [], "needs": ["data/bs1_belief_state/steps.jsonl"], "makes": [MDS + "/md_test.jsonl"]},
    md_states("train", 8, False), md_states("dev", 4, True), md_states("test", 4, True),
    {"name": "md_fit", "script": "multidomain/md_fit.py", "env": V2, "optional": True, "paper": "Table 43: SAC-MD readout heads",
     "smoke": ["--model", "{model}"], "full": ["--model", "{model}"], "makes": [MDS + "/readouts/{model}.json"]},
    {"name": "md_text_fit", "script": "multidomain/md_text_fit.py", "env": V2, "optional": True, "paper": "Table 43: SAC-MD-Text heads",
     "smoke": [], "full": [], "needs": [MDS + "/md_train.jsonl"], "makes": [MDS + "/readouts/text_md.json"]},
    {"name": "md_select", "script": "multidomain/md_select.py", "env": V2, "optional": True, "paper": "Table 43: domain thresholds on dev",
     "smoke": ["--model", "{model}"], "full": ["--model", "{model}"], "needs": [MDS + "/readouts/{model}.json", MDS + "/readouts/text_md.json"],
     "makes": [MDS + "/selection/{model}.json"]},
    {"name": "md_eval", "script": "multidomain/md_eval.py", "env": V2, "optional": True, "paper": "Table 43: Base-MD, SAC-MD, SAC-MD-Text",
     "smoke": ["--model", "{model}"], "full": ["--model", "{model}"], "needs": [MDS + "/selection/{model}.json"], "makes": [MDS + "/eval/{model}.json"]},
    {"name": "md_t5_data", "script": "multidomain/md_t5_data.py", "env": V2, "optional": True, "paper": "Table 43: T5-DST-MD training data",
     "smoke": [], "full": [], "needs": [MDS + "/md_train.jsonl"], "makes": ["data/t5dst_md/train.jsonl"]},
    {"name": "md_t5_train", "script": "t5dst/train_t5dst_matched.py", "optional": True, "paper": "Table 43: T5-DST-MD (t5-small, epoch by validation JGA)",
     "smoke": ["--data", "data/t5dst_md", "--out", "data/t5dst_md_smoke", "--epochs", "1", "--limit_train", "64", "--limit_val", "32", "--smoke"],
     "full": ["--data", "data/t5dst_md", "--out", "data/t5dst_md_model"], "needs": ["data/t5dst_md/train.jsonl"],
     "makes_smoke": ["data/t5dst_md_smoke/SELECTION.json"], "makes_full": ["data/t5dst_md_model/SELECTION.json"]},
    {"name": "md_t5_decode", "script": "multidomain/md_t5_decode.py", "env": V2, "optional": True, "paper": "Table 43: T5-DST-MD on the test turns",
     "smoke": ["--tracker", "data/t5dst_md_smoke"], "full": ["--tracker", "data/t5dst_md_model"], "makes": [MDS + "/t5dst_md_test.json"]},
    md_pdst(0), md_pdst(10),
    {"name": "md_report", "script": "multidomain/md_report.py", "env": V2, "optional": True, "paper": "Table 43 and its contrasts",
     "smoke": ["{model}", "--out", MDS + "/TABLE43_{model}.json"], "full": ["{model}", "--out", MDS + "/TABLE43_{model}.json"],
     "needs": [MDS + "/md_test.jsonl"], "makes": [MDS + "/TABLE43_{model}.json"]},
]

STEPS = [
    arm_step("base", "BASE", ["--arm", "base"], "Table 1, Base LM"),
    *[arm_step(k, v[0], ["--arm", "sac", "--tau-add", v[1][0], "--tau-del", v[1][1]], f"Table 1, {k.upper().replace('_', '-')}", needs=PROBE) for k, v in LSX.items()],
    arm_step("oracle", "ORACLE_QUERY", ["--arm", "oracle"], "Table 1, Oracle Query"),
    arm_step("pdst_k0", "PROMPTED_DST_slots", ["--arm", "pdst", "--fewshot", "0"], "Table 1, Prompted DST (0-shot)"),
    {"name": "retrieval_pool", "script": "section6/icdst_build_pool.py", "paper": "exemplar pool (33,692 single-domain turns)",
     "smoke": ["train"], "full": ["train"], "needs": ["data/bs1_belief_state/steps.jsonl"], "makes": ["results/section6/icdst/ICDST_POOL_train.json"]},
    {"name": "retrieval_embeddings", "script": "section6/icdst_embed_pool.py", "paper": "exemplar keys (all-mpnet-base-v2)",
     "smoke": ["--split", "train"], "full": ["--split", "train"], "makes": ["data/section6/icdst/all_mpnet_base_v2/train_emb.npy"]},
    arm_step("pdst_k5", "PROMPTED_DST_fewshot5", ["--arm", "pdst", "--fewshot", "5"], "Table 1, Prompted DST (k=5)"),
    arm_step("pdst_k10", "PROMPTED_DST_fewshot", ["--arm", "pdst", "--fewshot", "10"], "Table 1, Prompted DST (k=10)"),
    {"name": "t5_corpus", "env": V2, "script": "t5dst/build_data.py", "paper": "MultiWOZ 2.2 states in query format (upstream data)",
     "smoke": [], "full": [], "makes": ["data/t5dst_sft/train.jsonl", "data/t5dst_sft/validation.jsonl"]},
    {"name": "t5_matched_corpus", "script": "t5dst/build_matched.py", "paper": "22,083 matched training sites, 5,605 selection turns",
     "smoke": [], "full": [], "needs": ["data/bs1_belief_state/steps.jsonl", "data/t5dst_sft/train.jsonl"], "makes": ["data/t5dst_sft_turnmatched/train.jsonl"]},
    {"name": "t5_train", "script": "t5dst/train_t5dst_matched.py", "paper": "supervision-matched T5-DST",
     "smoke": ["--data", "data/t5dst_sft_turnmatched", "--out", "data/t5dst_smoke", "--epochs", "1", "--limit_train", "64", "--limit_val", "32", "--smoke"],
     "full": ["--data", "data/t5dst_sft_turnmatched", "--out", "data/t5dst_TURNMATCHED"],
     "needs": ["data/t5dst_sft_turnmatched/train.jsonl"],
     "makes_smoke": ["data/t5dst_smoke/SELECTION.json"], "makes_full": ["data/t5dst_TURNMATCHED/SELECTION.json"]},
    arm_step("t5dst", "SUPERVISED_DST_T5", ["--arm", "t5dst"], "Table 1, T5-DST", smoke_extra=["--t5", "data/t5dst_smoke"]),
    {"name": "edit_composition", "script": "section6/edit_composition.py", "paper": "edit composition, legality-only rescoring (Table 34)",
     "smoke": ["--base", "results/section6/smoke/{model}/BASE/test1000_shard*.json", "--sac", "results/section6/smoke/{model}/LSX__R-CUE__A-70__D-50__V-HIST__P-EV/test1000_shard*.json",
               "--out", "results/section6/EDIT_COMPOSITION_smoke_{model}.json"],
     "full": ["--base", "results/section6/runs/{model}/BASE/test1000_shard*.json", "--sac", "results/section6/runs/{model}/LSX__R-CUE__A-70__D-50__V-HIST__P-EV/test1000_shard*.json",
              "--out", "results/section6/EDIT_COMPOSITION_{model}.json"],
     "makes_smoke": ["results/section6/EDIT_COMPOSITION_smoke_{model}.json"], "makes_full": ["results/section6/EDIT_COMPOSITION_{model}.json"]},
    {"name": "table1_stats", "script": "section6/panel5_stats.py", "modes": ("full",), "paper": "Table 1 levels, paired contrasts (Table 37)",
     "smoke": [], "full": []},
    # B. development comparisons
    arm_step("dev_base", "BASE", ["--arm", "base", "--save-states"], "DEV500 Base LM with states (Appendix E.2)", split="dev500", needs=PROBE),
    *[arm_step(f"dev_{k}", v[0], ["--arm", "sac", "--tau-add", v[1][0], "--tau-del", v[1][1]], "Table 28", split="dev500", needs=PROBE, modes=("full",))
      for k, v in LSX.items()],
    arm_step("dev_sac_c_noprotect", "SAC_add90_del30_noprotect", ["--arm", "sac", "--tau-add", ".90", "--tau-del", ".30", "--no-protect"],
             "Table 29, evidence protection off", split="dev500", needs=PROBE),
    {"name": "selector_attribution", "script": "section6/selector_attribution_replay.py", "env": V2, "paper": "Table 30",
     "smoke": ["--models", "{model}", "--smoke", "--nperm", "3"], "full": ["--models", "{model}", "--nperm", "1000"], "needs": PROBE,
     "makes_smoke": ["results/section6/selector_attribution_smoke/SELECTOR_ATTRIBUTION.json"],
     "makes_full": ["results/section6/selector_attribution/SELECTOR_ATTRIBUTION.json"]},
    # C. human-authored dialogues
    {"name": "human_population", "script": "section6/realtext_build.py", "env": V2, "paper": "4,490 human-authored test turns",
     "smoke": [], "full": [], "needs": ["data/bs1_belief_state/steps.jsonl"], "makes": ["results/section6/realtext/REALTEXT_POPULATION.json"]},
    {"name": "human_replay", "script": "section6/realtext_replay.py", "env": V2, "paper": "Table 40", "needs": PROBE,
     "smoke": ["--model", "{model}", "--baselines", "0", "--limit", "5"], "full": ["--model", "{model}", "--baselines", "0"],
     "makes": ["results/section6/realtext/{model}/BASE_SAC/realtext_shard0of1.json"]},
    {"name": "human_summary", "script": "section6/realtext_summary.py", "env": V2, "paper": "Table 40, Section 6.4",
     "smoke": ["{model}", "--out", "results/section6/realtext/REALTEXT_SUMMARY_{model}.json"], "full": ["{model}", "--out", "results/section6/realtext/REALTEXT_SUMMARY_{model}.json"],
     "makes": ["results/section6/realtext/REALTEXT_SUMMARY_{model}.json"]},
    # E. text selectors
    {"name": "text_windows", "script": "section6/text_windows.py", "env": V2, "paper": "text selector windows (Tables 31 to 33)",
     "smoke": ["--models", "{model}", "--runs", "results/section6/smoke"], "full": ["--models", "{model}"],
     "needs": ["data/bs1_belief_state/steps.jsonl", "results/section6/realtext/REALTEXT_POPULATION.json"],
     "makes": ["results/section6/text_selectors/texts_train.jsonl", "results/section6/text_selectors/texts_test_{model}.jsonl", "results/section6/text_selectors/texts_e11.jsonl"]},
    {"name": "text_encode", "script": "section6/text_encode.py", "paper": "encoder features (GPU)", "smoke": [], "full": [],
     "makes": ["results/section6/text_selectors/enc_train.npy", "results/section6/text_selectors/enc_e11.npy"]},
    {"name": "text_t5", "script": "section6/t5_presence.py", "env": V2, "paper": "T5 presence (GPU)",
     "smoke": ["--sets", "test_{model}", "e11", "--t5", "data/t5dst_smoke", "--limit", "20"], "full": ["--sets", "test_{model}", "e11"],
     "makes": ["results/section6/text_selectors/t5_test_{model}.json", "results/section6/text_selectors/t5_e11.json"]},
    {"name": "text_states_test", "script": "run_shards.py", "env": V2, "paper": "decision-layer states of the TEST1000 Base LM turns (GPU)", "needs": PROBE,
     "smoke": ["--script", "section6/decision_states.py", "--nshard", "1", "--out", "results/section6/text_selectors/states_test_{model}_shard{shard}of{nshard}.json",
               "--", "--model", "{model}", "--pop", "test"],
     "full": ["--script", "section6/decision_states.py", "--nshard", "4", "--out", "results/section6/text_selectors/states_test_{model}_shard{shard}of{nshard}.json",
              "--", "--model", "{model}", "--pop", "test", "--shard", "{shard}", "--nshard", "{nshard}"],
     "makes_smoke": ["results/section6/text_selectors/states_test_{model}_shard0of1.json"],
     "makes_full": [f"results/section6/text_selectors/states_test_{{model}}_shard{i}of4.json" for i in range(4)]},
    {"name": "text_states_e11", "script": "run_shards.py", "env": V2, "paper": "decision-layer states of the human-authored turns (GPU)", "needs": PROBE,
     "smoke": ["--script", "section6/decision_states.py", "--nshard", "1", "--out", "results/section6/text_selectors/states_e11_{model}_shard{shard}of{nshard}.json",
               "--", "--model", "{model}", "--pop", "e11", "--limit", "20"],
     "full": ["--script", "section6/decision_states.py", "--nshard", "4", "--out", "results/section6/text_selectors/states_e11_{model}_shard{shard}of{nshard}.json",
              "--", "--model", "{model}", "--pop", "e11", "--shard", "{shard}", "--nshard", "{nshard}"],
     "makes_smoke": ["results/section6/text_selectors/states_e11_{model}_shard0of1.json"],
     "makes_full": [f"results/section6/text_selectors/states_e11_{{model}}_shard{i}of4.json" for i in range(4)]},
    {"name": "text_fit_bow", "script": "section6/text_fit.py", "env": V2, "paper": "tf-idf selector", "smoke": ["--sel", "bow"], "full": ["--sel", "bow"],
     "makes": ["results/section6/text_selectors/sel_bow.json"]},
    {"name": "text_fit_enc", "script": "section6/text_fit.py", "env": V2, "paper": "encoder selector", "smoke": ["--sel", "enc"], "full": ["--sel", "enc"],
     "makes": ["results/section6/text_selectors/sel_enc.json"]},
    {"name": "text_replay_test", "script": "section6/text_replay.py", "env": V2, "paper": "Tables 31, 32 (TEST1000 fixed prefix)", "needs": PROBE,
     "smoke": ["--model", "{model}", "--pop", "test", "--runs", "results/section6/smoke"], "full": ["--model", "{model}", "--pop", "test"],
     "makes": ["results/section6/text_selectors/replay_test_{model}.json"]},
    {"name": "text_replay_e11", "script": "section6/text_replay.py", "env": V2, "paper": "Tables 31, 32 (human-authored turns)", "needs": PROBE,
     "smoke": ["--model", "{model}", "--pop", "e11"], "full": ["--model", "{model}", "--pop", "e11"],
     "makes": ["results/section6/text_selectors/replay_e11_{model}.json"]},
    {"name": "text_report", "script": "section6/text_report.py", "paper": "Tables 31 to 33", "smoke": ["{model}"], "full": ["{model}"],
     "makes": ["results/section6/text_selectors/TEXT_SELECTORS.json"]},
    {"name": "failure_causes", "script": "section6/failure_causes.py", "env": V2, "paper": "Table 41 (causes of inexact SAC-P queries, human-authored turns)",
     "smoke": ["{model}", "--out", "results/section6/text_selectors/FAILURE_CAUSES_{model}.json"],
     "full": ["{model}", "--out", "results/section6/text_selectors/FAILURE_CAUSES_{model}.json"],
     "needs": ["results/section6/text_selectors/replay_e11_{model}.json", "results/section6/text_selectors/texts_e11.jsonl"],
     "makes": ["results/section6/text_selectors/FAILURE_CAUSES_{model}.json"]},
    # F. latency (optional; GPU)
    {"name": "latency", "script": "section6/latency.py", "env": V2, "optional": True, "needs": PROBE, "paper": "Table 39 (optional)",
     "smoke": ["--model", "{model}", "--n", "5", "--runs", "results/section6/smoke"], "full": ["--model", "{model}", "--n", "300"],
     "makes": ["results/section6/LATENCY_{model}.json"]},
    # D. naturalized user language (opt-in)
    arm_step("paraphrase_base", "BASE__PARAPHRASE", ["--arm", "base", "--paraphrase", "cache"], "Table 42, Base LM (opt-in)", optional=True,
             needs=["results/section6/paraphrase/PARAPHRASE_CACHE.jsonl"]),
    arm_step("paraphrase_sac_p", "LSX__R-CUE__A-70__D-50__V-HIST__P-EV__PARAPHRASE", ["--arm", "sac", "--tau-add", ".70", "--tau-del", ".50", "--paraphrase", "cache"],
             "Table 42, SAC-P (opt-in)", optional=True, needs=["results/section6/paraphrase/PARAPHRASE_CACHE.jsonl"] + PROBE),
    {"name": "paraphrase_stats", "script": "section6/paraphrase_report.py", "modes": ("full",), "optional": True, "paper": "Table 42 statistics (opt-in)",
     "smoke": [], "full": []},
    # G. multi-domain turns (optional)
    *MD_STEPS,
]


def _escape_shard_placeholders(steps):
    """The launcher fills {model} with str.format; run_shards.py fills {shard} and {nshard} itself."""
    for s in steps:
        for mode in ("smoke", "full"):
            s[mode] = [a.replace("{shard}", "{{shard}}").replace("{nshard}", "{{nshard}}") for a in s[mode]]


_escape_shard_placeholders(STEPS)

for _s in STEPS:          # the probe of the checkpoint comes from Section 5 in the same work directory
    if PROBE[0] in _s.get("needs", []):
        _s.setdefault("hint", "run `python -m lostmap run --section 5 --preset {model}` first in the same work directory: "
                              "it fits and calibrates the probe of the checkpoint")

INPUTS = {
    "data/raw/multiwoz22/db/*_db.json": "MultiWOZ 2.2 database tables, shipped with the package (lostmap/assets)",
    "results/section6/MANIFEST_S6.json, MANIFEST_S6_DEV500.json, universe_8000_positions_6000_7999.json":
        "dataset manifests/simulator_goals.parquet (controller pool, DEV1000, DEV500, TEST1000 in run order)",
    "data/breakpoint_v2/probes/{model}.npz, results/breakpoint_v2/CALIBRATION_{model}.json":
        "Section 5 steps probe_fit and calibration, in the same work directory",
    "data/bs1_belief_state/steps.jsonl": "Section 5 step multiwoz_turns (upstream MultiWOZ 2.2 and EmoWOZ)",
    "data/raw/multiwoz22/{train,dev,test}/dialogues_*.json": "upstream MultiWOZ 2.2 (t5_corpus)",
    "results/section6/paraphrase/PARAPHRASE_CACHE.jsonl": "a local rewrite cache written by `closed_loop.py --paraphrase api` (opt-in, paid API); no rewrites are distributed",
    "ConvLab-3": "CONVLAB_SRC, a checkout at commit 49503995689a6e80c5f09e83162a6f6c2c2ac8fb (its runtime packages come with `.[experiments]`); its BERT NLU (built on bert-base-uncased) is downloaded on first use",
}


def prepare(work, data, mode, preset="qwen7b"):
    """Place the database and the goal lists. The probe comes from Section 5 in the same work directory."""
    work = Path(work)
    I.place_database(work)
    place_upstream(work, ("multiwoz22", "emowoz"))          # MultiWOZ 2.2 and EmoWOZ for the turn records
    data = data or os.environ.get("LOSTMAP_DATASET")
    if data:
        written = I.place_goal_lists(work, data)
        if written:
            print("placed goal lists:", ", ".join(written))
    elif not (work / "results/section6/MANIFEST_S6.json").exists():
        raise SystemExit("Pass --data (the dataset directory or Hub id) or set LOSTMAP_DATASET: the goal lists come from its manifests.")
