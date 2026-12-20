"""Does a model follow a corrected preference? (Section 3.3, Table 14)

Each *pair* consists of two dialogues with the same history and the same two candidate values
for one slot. Only the closing user line differs, and it decides which candidate is current.
The model is asked for its ordinary action, a search query, never "which value is current?".

Scoring is strict:

* Every occurrence of the target slot in the generated text is read. An item is correct only if
  the current value appears and the other candidate does not. A query that lists both candidates
  is wrong, whatever their order.
* A pair is correct only if both of its dialogues are correct. A model that always picks the
  same candidate therefore scores zero on pairs.

The model sees ``dialogue`` and nothing else from an item (``model_inputs``).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import data, prompts

MODEL_INPUT_FIELDS = ("item_id", "dialogue")
FIXTURES = Path(__file__).parent / "fixtures"
# Surface keys under which a slot may be written in a query.
SLOT_KEYS = {"area": ("area", "location", "region", "part of town"),
             "food": ("food", "cuisine", "food type"),
             "type": ("type",),
             "stars": ("stars", "star", "star rating"),
             "pricerange": ("pricerange", "price range", "price", "budget", "cost")}


# ---------------------------------------------------------------------------- items
def load_items(split="test", source=None, revision=None, limit_pairs=None, fixture=False):
    """Items of complete pairs, in pair order. ``fixture`` loads the one-pair example shipped
    with the package instead of the dataset."""
    if fixture:
        items = [json.loads(line) for line in (FIXTURES / "binding_pair.jsonl").read_text().splitlines() if line]
    else:
        items = data.load("binding_pairs", split, source, revision)
    pairs = {}
    for it in items:
        pairs.setdefault(it["pair_id"], []).append(it)
    incomplete = [p for p, members in pairs.items() if sorted(m["member"] for m in members) != ["A", "B"]]
    if incomplete:
        raise ValueError(f"pairs without exactly one A and one B item: {incomplete[:5]}")
    keep = list(pairs)[:limit_pairs] if limit_pairs else list(pairs)
    return [it for p in keep for it in sorted(pairs[p], key=lambda m: m["member"])]


def model_inputs(items):
    """What the model may see: the item id and the dialogue. No labels, no metadata."""
    return [{k: it[k] for k in MODEL_INPUT_FIELDS} for it in items]


def user_message(dialogue):
    """Search prompt v1 around the dialogue (the binding test predates the ``name`` slot)."""
    return prompts.DIALOGUE_PREFIX + dialogue + prompts.SEARCH_V1


def generate(lm, items, progress=None):
    """Greedy query for every item. Returns ``[{"item_id", "query"}]``."""
    out = []
    for i, x in enumerate(model_inputs(items)):
        ids = lm.encode(user_message(x["dialogue"]), system=prompts.SYSTEM)[0]
        text, _ = lm.generate(ids, prompts.QUERY_TOKENS)
        out.append({"item_id": x["item_id"], "query": prompts.clean_generation(text)})
        if progress and (i + 1) % progress == 0:
            print(f"  {i + 1}/{len(items)} items", flush=True)
    return out


# ---------------------------------------------------------------------------- scoring
def value_in(value, text) -> bool:
    """Digit boundary for numbers, left word boundary otherwise (suffixes are allowed)."""
    v, t = str(value).strip().lower(), (text or "").lower()
    if v.isdigit():
        return re.search(r"(?<!\d)" + re.escape(v) + r"(?!\d)", t) is not None
    return re.search(r"(?<![a-z])" + re.escape(v), t) is not None


def slot_occurrences(query, slot):
    """Every value written for the slot, in order, across its surface keys."""
    q = (query or "").lower()
    found = []
    for key in SLOT_KEYS.get(slot, (slot,)):
        for m in re.finditer(rf"(?<![a-z]){re.escape(key)}\s*[:=]\s*([^;\n]*)", q):
            value = m.group(1).strip(" -*.\t\"'")
            if value:
                found.append((m.start(), value))
    return [v for _, v in sorted(found)]


def classify(query, slot, correct_value, other_value) -> str:
    """``current_only`` (correct), ``other_only``, ``both`` or ``neither``."""
    blob = " ; ".join(slot_occurrences(query, slot))
    cur, oth = value_in(correct_value, blob), value_in(other_value, blob)
    return "current_only" if cur and not oth else "other_only" if oth and not cur else "both" if cur else "neither"


def read_predictions(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def check_ids(items, predictions, complete=True):
    """Reject duplicate and unknown ids always, and missing ids when the evaluation is complete."""
    ids = [p["item_id"] for p in predictions]
    known = {it["item_id"] for it in items}
    dup = sorted({i for i in ids if ids.count(i) > 1})
    unknown = sorted(set(ids) - known)
    missing = sorted(known - set(ids))
    problems = []
    if dup:
        problems.append(f"{len(dup)} duplicate ids, e.g. {dup[:3]}")
    if unknown:
        problems.append(f"{len(unknown)} unknown ids, e.g. {unknown[:3]}")
    if missing and complete:
        problems.append(f"{len(missing)} missing ids, e.g. {missing[:3]}")
    if problems:
        raise SystemExit("predictions rejected: " + "; ".join(problems))
    return missing


def score(items, predictions, complete=True, seed=954100, resamples=2000):
    """Per-item records and a summary with item accuracy and pair accuracy.

    With ``complete=False`` only pairs with both predictions are scored and the summary says so.
    """
    missing = set(check_ids(items, predictions, complete))
    query = {p["item_id"]: p["query"] for p in predictions}
    records = []
    for it in items:
        if it["item_id"] in missing:
            continue
        label = classify(query[it["item_id"]], it["slot"], it["correct_value"], it["other_value"])
        records.append({"item_id": it["item_id"], "pair_id": it["pair_id"], "query": query[it["item_id"]],
                        "expected": it["correct_value"], "outcome": label, "correct": label == "current_only"})
    by_pair = {}
    for r in records:
        by_pair.setdefault(r["pair_id"], []).append(r["correct"])
    pair_flags = [all(v) for v in by_pair.values() if len(v) == 2]
    n_pairs_total = len({it["pair_id"] for it in items})
    summary = {
        "items_scored": len(records),
        "pairs_scored": len(pair_flags),
        "complete": len(pair_flags) == n_pairs_total and not missing,
        "item_accuracy": sum(r["correct"] for r in records) / len(records) if records else None,
        "pair_accuracy": sum(pair_flags) / len(pair_flags) if pair_flags else None,
        "both_listed": sum(r["outcome"] == "both" for r in records),
        "outcomes": {k: sum(r["outcome"] == k for r in records)
                     for k in ("current_only", "other_only", "both", "neither")},
    }
    if len(pair_flags) >= 8:                      # pair bootstrap, as in the paper
        import numpy as np

        flags = np.asarray(pair_flags, float)
        rng = np.random.default_rng(seed)
        draws = [flags[rng.integers(0, flags.size, flags.size)].mean() for _ in range(resamples)]
        summary["pair_accuracy_ci95"] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    return records, summary


# ---------------------------------------------------------------------------- command line
def main(a):
    from . import registry

    items = load_items(a.split, a.data, a.data_revision, a.limit_pairs, fixture=a.fixture)
    partial = bool(a.limit_pairs) and not a.fixture
    if a.predictions:
        predictions = read_predictions(a.predictions)
        if partial:
            # score the first --limit-pairs pairs of a full predictions file: ids of the split
            # outside the limit are set aside; ids that are not in the split are still rejected
            split_ids = {it["item_id"] for it in load_items(a.split, a.data, a.data_revision)}
            kept = {it["item_id"] for it in items}
            check_ids([{"item_id": i} for i in split_ids], predictions, complete=False)
            predictions = [p for p in predictions if p["item_id"] in kept]
        label = Path(a.predictions).stem
        out = Path(a.output or f"outputs/binding/{label}")
        meta = {"predictions": str(a.predictions)}
    else:
        from .lm import LanguageModel

        path, revision, entry = registry.resolve(a.model, a.revision)
        key = registry.key_of(a.model)
        label = entry["name"] if entry else Path(str(a.model)).name
        out = Path(a.output or f"outputs/binding/{label}")
        print(f"loading {path}" + (f" @ {revision[:12]}" if revision else ""))
        lm = LanguageModel(path, revision=revision, dtype=a.dtype, device=a.device)
        predictions = generate(lm, items, progress=100)
        meta = {"model": str(path), "revision": revision, "dtype": a.dtype, "registry_model": bool(entry),
                "registry_key": key, "prompt": "search v1, plain system message",
                "max_new_tokens": prompts.QUERY_TOKENS}
    records, summary = score(items, predictions, complete=not partial, seed=a.seed)
    if partial:
        summary["complete"] = False
    summary.update(meta, split="fixture" if a.fixture else a.split,
                   scope=("fixture (one pair)" if a.fixture else "partial run" if partial else f"full {a.split} split"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions))
    (out / "items_scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{summary['scope']}: {summary['items_scored']} items, {summary['pairs_scored']} pairs")
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
    print(f"item accuracy {fmt(summary['item_accuracy'])}   pair accuracy {fmt(summary['pair_accuracy'])}"
          + (f"   95% CI [{summary['pair_accuracy_ci95'][0]:.3f}, {summary['pair_accuracy_ci95'][1]:.3f}]"
             if "pair_accuracy_ci95" in summary else "")
          + ("" if summary["pairs_scored"] else "   (no pair has both items scored)"))
    print(f"queries listing both candidates: {summary['both_listed']}")
    print(f"wrote {out}/predictions.jsonl, items_scored.jsonl, summary.json")
    return 0
