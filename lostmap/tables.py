"""Table 1: closed-loop results from run logs, and its rendering.

A closed-loop log is a JSON file with a ``goals`` list. Each goal has ``seed``, ``domain``,
``success`` (terminal task success), an optional ``cost`` with the number of extra model
``calls``, and ``turns``. A search turn carries ``gold`` (reference constraints of the goal
domain), ``query_text`` (the Base LM draft) and ``executed_text`` (the query that was run).
Every metric is recomputed from the query texts with ``lostmap.scoring``; flags stored in a log
are not trusted.

Averages follow the paper: exact-query accuracy and database equivalence are averaged over each
goal's own search turns, then over goals; slot F1 pools slot counts over turns; preservation and
repair compare draft and executed query on the same turn; means over checkpoints weight the
checkpoints equally.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

from . import scoring
from .query import Database

ARMS = ("Base LM", "Prompted DST (0-shot)", "Prompted DST (k=5)", "Prompted DST (k=10)", "T5-DST",
        "SAC-C", "SAC-P", "SAC-B", "Oracle Query")
COLUMNS = ("TS", "Exact", "DB-eq", "Slot F1", "Preserv.", "Repair", "Destr.", "Extra calls")


def load_goals(pattern):
    """All goals of the log files matching a glob pattern; a goal may appear only once."""
    goals, seen = [], set()
    for path in sorted(glob.glob(str(pattern))):
        for g in json.loads(Path(path).read_text())["goals"]:
            if g["seed"] in seen:
                raise ValueError(f"goal {g['seed']} appears twice in {pattern}")
            seen.add(g["seed"])
            goals.append(g)
    return goals


def summarize(goals, db: Database | None = None, canonical_names=True):
    """Metrics of one arm on one checkpoint from its goals."""
    db = db or Database()
    exact_by_goal, dbeq_by_goal, draft_flags, exec_flags = [], [], [], []
    tp = fp = fn = turns = 0
    for g in goals:
        ex, dq = [], []
        for t in g["turns"]:
            if not t.get("eval") and "executed_text" not in t:
                continue
            if t.get("gold") is None or t.get("executed_text") is None:
                continue
            executed = scoring.score_query(t["executed_text"], g["domain"], t["gold"], db, canonical_names)
            draft = scoring.score_query(t.get("query_text", t["executed_text"]), g["domain"], t["gold"], db, canonical_names)
            ex.append(executed["exact"])
            dq.append(executed["db_equivalent"])
            draft_flags.append(draft["exact"])
            exec_flags.append(executed["exact"])
            a, b, c = scoring.slot_counts(executed["constraints"], t["gold"])
            tp, fp, fn, turns = tp + a, fp + b, fn + c, turns + 1
        exact_by_goal.append(ex)
        dbeq_by_goal.append(dq)
    n = len(goals)
    diag = scoring.edit_diagnostics(draft_flags, exec_flags)
    return {
        "goals": n, "search_turns": turns,
        "TS": sum(int(g["success"]) for g in goals) / n,
        "Exact": scoring.goal_mean(exact_by_goal),
        "DB-eq": scoring.goal_mean(dbeq_by_goal),
        "Slot F1": scoring.f1(tp, fp, fn),
        "Preserv.": diag["preservation"], "Repair": diag["repair"],
        "Destr.": diag["destructive"] / n,
        # Base LM calls beyond the draft and response, plus calls to a separate tracker (T5-DST)
        "Extra calls": sum((g.get("cost") or {}).get("calls", 0)
                           + sum((t.get("control") or {}).get("t5_calls", 0) for t in g["turns"]) for g in goals) / n,
    }


def panel_mean(per_model):
    """Equal-weight mean over checkpoints of every column present in all of them."""
    rows = list(per_model.values())
    return {c: sum(r[c] for r in rows) / len(rows) for c in COLUMNS if all(r.get(c) is not None for r in rows)}


def render(table, digits=3):
    """Markdown text of Table 1 from ``{"arms": {arm: {"mean": {...}}}}``."""
    fmt = lambda v, c: ("--" if v is None else (f"{v:.2f}" if c == "Extra calls" and v else ("0" if c == "Extra calls" else f"{v:.{digits}f}".replace("0.", ".", 1))))
    lines = ["| Method | " + " | ".join(COLUMNS) + " |", "|---|" + "---:|" * len(COLUMNS)]
    for arm in ARMS:
        if arm not in table["arms"]:
            continue
        m = table["arms"][arm]["mean"]
        lines.append(f"| {arm} | " + " | ".join(fmt(m.get(c), c) for c in COLUMNS) + " |")
    return "\n".join(lines) + "\n"
