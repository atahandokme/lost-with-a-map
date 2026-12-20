"""Collect the values of Figures 2 and 3 from your own runs (``python -m lostmap figures --from runs``).

``--input`` is one work directory of ``python -m lostmap run`` or a directory that contains
several (for example one per checkpoint). Every result file below it is read; a checkpoint is
drawn when all of its values for a figure are present, and every missing input is listed. No
value is ever taken from the saved summaries in ``figures/data``.

Where each value comes from (paths relative to a work directory):

Figure 2
  (a) results/belief_v2/structural_<model>.json        rank32.{slot_presence,requests,domains}.{ZB,PCA,ZBSHUF,FULL}
  (b) paired_localization_summary.json                 [entry for <model>].paired.{mention,pre}
      results/belief_v2/sgd/sgd4a_<model>.json         sites.{old_site,new_site,pre_prefers_new}.acc
  (c) results/diag/mlp_readout_<model>.json            families["LINEAR-frozen"].{test_acc,wilson95}
      outputs/binding/<name>/summary.json              pair_accuracy, pair_accuracy_ci95 (python -m lostmap binding)
Figure 3
  (a) results/phase4/fixed_orientation/*.json          models.<model>.graded.{Delta_target_cur,Delta_target_sup,sup_minus_cur_target}
  (b) results/causal_dynamics_v1/CD_SUMMARY_anchor_user_introduced_*.json   <model>.<lag>.{C_old,C_new}.mean
  (c) results/breakpoint_v2/EVENTS_<model>.jsonl         share of each profile among omission-only rows whose
                                                       reference value is a real constraint (not dontcare)
      results/section53/S53_SUMMARY_full_<model>.json  <model>.OMISSION_ONLY.<PROFILE>.FORCE_SLOT.{rep,lo,hi} and
                                                       <model>.OMISSION_ONLY.profile_effect.{delta,lo,hi}
  The intervals are read from the files, never recomputed: they depend on the order of the
  bootstrap draws in the Section 5 analysis.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import registry

STRUCT = {"Slot": "slot_presence", "Request": "requests", "Domain": "domains"}
ARMS = {"sup": "ZB", "pca": "PCA", "shf": "ZBSHUF", "full": "FULL"}


def _json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _find(root: Path, pattern):
    return sorted(p for p in root.rglob(pattern) if p.is_file())


def _first(root, pattern):
    found = _find(root, pattern)
    return _json(found[-1]) if found else None


def _modes(root: Path):
    """Run modes recorded by the launcher (smoke or full) for each section and checkpoint."""
    out = {}
    for p in _find(root, "run_section*_*.json"):
        s = _json(p) or {}
        if "section" in s and "preset" in s:
            out.setdefault(s["preset"], set()).add(s.get("mode"))
    return out


def _binding_summaries(root: Path):
    """``lostmap binding`` summaries of the test split, keyed by registry model."""
    by_hub = {e["hub_id"]: k for k, e in registry.models().items()}
    out = {}
    for p in _find(root, "summary.json"):
        s = _json(p) or {}
        if s.get("split") != "test" or "pair_accuracy" not in s:
            continue
        if s.get("complete") is False:            # a --limit-pairs run is not a test-split result
            continue
        key = (s.get("registry_key") or by_hub.get(s.get("model")) or registry.key_of(s.get("model") or "")
               or next((k for k, e in registry.models().items() if e["name"] == p.parent.name), None))
        if key:
            out[key] = s
    return out


def _paired_localization(root: Path):
    out = {}
    for p in _find(root, "paired_localization_summary.json"):
        for entry in _json(p) or []:
            if isinstance(entry, dict) and "model" in entry and "paired" in entry:
                out[entry["model"]] = entry["paired"]
    return out


def figure2_from_runs(root):
    root = Path(root)
    loc, binding, values, models, missing = _paired_localization(root), _binding_summaries(root), {}, [], []
    rows = {}
    for key in registry.models():
        need = []
        st = _first(root, f"structural_{key}.json")
        sg = _first(root, f"sgd4a_{key}.json")
        rd = _first(root, f"mlp_readout_{key}.json")
        if not st:
            need.append(f"structural_{key}.json (Section 3, step structural)")
        if key not in loc:
            need.append("paired_localization_summary.json (Section 3, step value_table)")
        if not sg:
            need.append(f"sgd4a_{key}.json (Section 3, step sgd_probe)")
        if not rd:
            need.append(f"mlp_readout_{key}.json (Section 3, step binding_test)")
        if key not in binding:
            need.append("binding summary on the test split (python -m lostmap binding)")
        if need:
            missing.append(f"{key}: " + "; ".join(need))
            continue
        lin = rd["families"]["LINEAR-frozen"]
        b = binding[key]
        rows[key] = {
            "struct": {panel: {short: st["rank32"][name][arm] for short, arm in ARMS.items()} for panel, name in STRUCT.items()},
            "mention": loc[key]["mention"], "pre": loc[key]["pre"],
            "sgd": {"old": sg["sites"]["old_site"]["acc"], "new": sg["sites"]["new_site"]["acc"],
                    "pre_new": sg["sites"]["pre_prefers_new"]["acc"]},
            "pre_current": lin["test_acc"], "pre_current_lo": lin["wilson95"][0], "pre_current_hi": lin["wilson95"][1],
            "switchpair": b["pair_accuracy"], "switchpair_lo": b["pair_accuracy_ci95"][0], "switchpair_hi": b["pair_accuracy_ci95"][1],
        }
        models.append(key)
    if not models:
        return None, missing
    values = {"struct": {panel: {short: [rows[m]["struct"][panel][short] for m in models] for short in ARMS} for panel in STRUCT},
              "sgd": {k: [rows[m]["sgd"][k] for m in models] for k in ("old", "new", "pre_new")}}
    for k in ("mention", "pre", "pre_current", "pre_current_lo", "pre_current_hi", "switchpair", "switchpair_lo", "switchpair_hi"):
        values[k] = [rows[m][k] for m in models]
    return _package("Figure 2", models, values, root), missing


PROFILE_ORDER = ("Structure", "Binding", "Deployment", "Ambiguous")
FORCE_SERIES = ("qwen7b", "llama8b")          # the per-profile repair panel shows these two


def _profile_shares(path):
    counts, n = {p: 0 for p in PROFILE_ORDER}, 0
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        gold = e.get("gold") if isinstance(e.get("gold"), dict) else {}
        if e.get("phenotype") != "OMISSION_ONLY" or gold.get(e.get("slot")) == "dontcare":
            continue
        n += 1
        label = str(e.get("profile", "")).capitalize()
        if label in counts:
            counts[label] += 1
    return {p: counts[p] / n for p in PROFILE_ORDER} if n else None


def _figure3_panel_c(root: Path, models):
    """Panel (c) from Section 5 outputs; returns (values or None, missing)."""
    entries, prof, forcing, missing = registry.models(), {}, {}, []
    for key, e in entries.items():
        if not e["coverage"].get("profiles"):
            continue
        events = _find(root, f"EVENTS_{key}.jsonl")
        shares = _profile_shares(events[-1]) if events else None
        if shares:
            prof[key] = shares
        else:
            missing.append(f"{key}: EVENTS_{key}.jsonl (Section 5, step profiles)")
        if e["coverage"].get("forcing"):
            summary = _first(root, f"S53_SUMMARY_full_{key}.json")
            block = ((summary or {}).get(key) or {}).get("OMISSION_ONLY")
            if block:
                forcing[key] = block
            else:
                missing.append(f"{key}: S53_SUMMARY_full_{key}.json (Section 5, step forcing_summary)")
    if not prof or not forcing:
        return None, missing or ["Figure 3c: Section 5 outputs (omission profiles and slot forcing)"]
    abbrev = lambda k: entries[k]["abbrev"]
    nan = float("nan")
    # A small run can have no omission of some profile, and then no Deployment minus Structure
    # effect: those cells are drawn as gaps and listed, never filled in.
    for k in forcing:
        for p in PROFILE_ORDER:
            if not (forcing[k].get(p.upper()) or {}).get("FORCE_SLOT"):
                missing.append(f"{k}: no {p} omissions in this run (Figure 3c shows a gap)")
        if not forcing[k].get("profile_effect"):
            missing.append(f"{k}: no Deployment minus Structure effect in this run (Figure 3c shows a gap)")
    force_cell = lambda k, p, field: ((forcing[k].get(p.upper()) or {}).get("FORCE_SLOT") or {}).get(field, nan)
    effect = lambda k, field: (forcing[k].get("profile_effect") or {}).get(field, nan)
    values = {
        "prof_models": [abbrev(k) for k in prof],
        "prof": {p: [prof[k][p] for k in prof] for p in PROFILE_ORDER},
        "force_order": list(PROFILE_ORDER),
        "force": {abbrev(k): {short: [force_cell(k, p, field) for p in PROFILE_ORDER]
                              for short, field in (("r", "rep"), ("lo", "lo"), ("hi", "hi"))}
                  for k in FORCE_SERIES if k in forcing},
        "ds_models": [abbrev(k) for k in forcing],
        "ds": [effect(k, "delta") for k in forcing],
        "ds_lo": [effect(k, "lo") for k in forcing],
        "ds_hi": [effect(k, "hi") for k in forcing],
    }
    return values, missing


def figure3_from_runs(root):
    root = Path(root)
    graded = {}
    for p in _find(root, "*.json"):
        if p.parent.name == "fixed_orientation":
            graded.update(((_json(p) or {}).get("models") or {}))
    lags = {}
    for p in _find(root, "CD_SUMMARY_anchor_user_introduced_*.json"):
        lags.update(_json(p) or {})
    rows, models, missing = {}, [], []
    for key in registry.models():
        need = []
        g = (graded.get(key) or {}).get("graded")
        if not g:
            need.append("fixed_orientation.json (Section 4, step pairs_fixed_outcome)")
        if key not in lags or not all(str(t) in lags[key] for t in range(5)):
            need.append("CD_SUMMARY_anchor_user_introduced (Section 4, step lags_summary)")
        if need:
            missing.append(f"{key}: " + "; ".join(need))
            continue
        rows[key] = {"cur": g["Delta_target_cur"][0], "cur_lo": g["Delta_target_cur"][1], "cur_hi": g["Delta_target_cur"][2],
                     "sup": g["Delta_target_sup"][0], "sup_lo": g["Delta_target_sup"][1], "sup_hi": g["Delta_target_sup"][2],
                     "diff": g["sup_minus_cur_target"][0],
                     "c_old": [lags[key][str(t)]["C_old"]["mean"] for t in range(5)],
                     "c_new": [lags[key][str(t)]["C_new"]["mean"] for t in range(5)]}
        models.append(key)
    if not models:
        return None, missing
    values = {k: [rows[m][k] for m in models] for k in rows[models[0]]}
    panel_c, need_c = _figure3_panel_c(root, models)
    if panel_c is None:
        return None, missing + need_c
    values.update(panel_c)
    return _package("Figure 3", models, values, root), missing + need_c


def _package(figure, models, values, root):
    entries = registry.models()
    modes = _modes(root)
    smoke = sorted(m for m in models if "smoke" in modes.get(m, set()))
    data = {"figure": figure, "models": [entries[m]["abbrev"] for m in models], "model_keys": models, "values": values,
            "source": "your runs"}
    if smoke:
        data["note"] = (f"includes smoke runs ({', '.join(smoke)}): small samples that check the pipeline; "
                        "the numbers are not comparable with the paper")
    return data


def _draw(number):
    def draw(data, out):
        from . import figures_paper

        getattr(figures_paper, f"figure{number}")(data, out)
    return draw


FIGURES = [(2, figure2_from_runs, _draw(2)), (3, figure3_from_runs, _draw(3))]
