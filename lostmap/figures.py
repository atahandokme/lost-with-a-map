"""Draw Figures 2 and 3 and Table 1 (``python -m lostmap figures``).

``--from paper`` renders the saved summaries in ``figures/data``: a handful of aggregate numbers
per figure, exported from the paper's runs. They exist for quick rendering and as a reference;
no inference or scoring code reads them.

``--from runs --input WORK`` rebuilds what it can from results you computed with
``python -m lostmap run``: Table 1 from the closed-loop logs in ``WORK/results/section6``, and
the figure panels whose result files are present. Anything it cannot rebuild is listed, never
filled in from the saved summaries.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import registry, tables

DATA = Path(os.environ.get("LOSTMAP_FIGURE_DATA", Path(__file__).resolve().parents[1] / "figures" / "data"))
# Arm identifiers written by the closed-loop runner, and the row they belong to in Table 1.
ARM_NAMES = {
    "BASE": "Base LM",
    "PROMPTED_DST_slots": "Prompted DST (0-shot)",
    "PROMPTED_DST_fewshot5": "Prompted DST (k=5)",
    "PROMPTED_DST_fewshot": "Prompted DST (k=10)",
    "SUPERVISED_DST_T5": "T5-DST",
    "LSX__R-CUE__D-30__V-HIST__P-EV": "SAC-C",
    "LSX__R-CUE__A-70__D-50__V-HIST__P-EV": "SAC-P",
    "LSX__R-CUE__A-50__D-50__V-HIST__P-EV": "SAC-B",
    "ORACLE_QUERY": "Oracle Query",
}


def _read(name):
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run from a clone or set LOSTMAP_FIGURE_DATA")
    return json.loads(path.read_text())


def from_paper(out: Path):
    from . import figures_paper

    figures_paper.figure2(_read("figure2.json"), out / "figure2.pdf")
    figures_paper.figure3(_read("figure3.json"), out / "figure3.pdf")
    table = _read("table1.json")
    (out / "table1.md").write_text(tables.render(table))
    print(f"wrote {out}/figure2.pdf, figure3.pdf and table1.md from the saved summaries of the paper's runs")
    print(tables.render(table))


def table1_from_runs(work: Path):
    """Table 1 from closed-loop logs found anywhere under ``work`` (any subset of arms and models).

    Logs are recognized by their ``meta`` block (``arm``, ``model``, ``split == "test1000"``).
    When full and smoke logs of the same arm and model are both present, only the full logs are
    used, and a goal that appears in two logs is counted once.
    """
    logs = {}
    for path in sorted(work.rglob("*.json")):
        if "section6" not in path.parts:
            continue
        try:
            meta = json.loads(path.read_text()).get("meta") or {}
        except (ValueError, AttributeError, OSError):
            continue
        arm, model = ARM_NAMES.get(meta.get("arm")), meta.get("model")
        if arm and model and meta.get("split") == "test1000":
            logs.setdefault((arm, model), []).append((bool(meta.get("smoke")), path))
    table = {"arms": {}, "source": "your runs"}
    for (arm, model), entries in sorted(logs.items()):
        full = [p for smoke, p in entries if not smoke]
        paths = full or [p for _, p in entries]
        goals, seen, repeated = [], set(), 0
        for p in paths:
            for g in json.loads(p.read_text())["goals"]:
                if g["seed"] in seen:
                    repeated += 1
                    continue
                seen.add(g["seed"])
                goals.append(g)
        row = tables.summarize(goals)
        row["smoke"] = not full
        if repeated:
            row["repeated_goals_ignored"] = repeated
        table["arms"].setdefault(arm, {"per_model": {}})["per_model"][model] = row
    for arm, entry in table["arms"].items():
        entry["mean"] = tables.panel_mean(entry["per_model"])
        entry["models"] = sorted(entry["per_model"])
        entry["goals_per_model"] = {m: r["goals"] for m, r in entry["per_model"].items()}
    return table


def from_runs(work: Path, out: Path):
    table = table1_from_runs(work)
    if table["arms"]:
        (out / "table1.json").write_text(json.dumps(table, indent=1))
        (out / "table1.md").write_text(tables.render(table))
        print(tables.render(table))
        panel = set(registry.panel())
        for arm, entry in table["arms"].items():
            short = {m: n for m, n in entry["goals_per_model"].items() if n != 1000}
            if set(entry["models"]) != panel or short:
                print(f"note: {arm} covers {entry['models']} with goals {entry['goals_per_model']}; "
                      "the paper's row is the mean of five checkpoints with 1,000 goals each")
            if any(r.get("smoke") for r in entry["per_model"].values()):
                print(f"note: {arm} includes smoke runs; a pipeline check, not comparable with the paper")
    else:
        print(f"no closed-loop test logs under {work}; Table 1 not rebuilt")
    from . import aggregate

    for number, build, draw in aggregate.FIGURES:
        data, missing = build(work)
        if data is None:
            print(f"Figure {number} not rebuilt; missing results:")
            for line in missing:
                print("  " + line)
            continue
        draw(data, out / f"figure{number}.pdf")
        (out / f"figure{number}.json").write_text(json.dumps(data, indent=1))
        print(f"wrote {out}/figure{number}.pdf from your runs for {', '.join(data['model_keys'])}")
        if data.get("note"):
            print("note: " + data["note"])
        if missing:
            print(f"checkpoints left out of Figure {number}:")
            for line in missing:
                print("  " + line)


def main(a):
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    if a.source == "paper":
        from_paper(out)
    else:
        from_runs(Path(a.input), out)
    return 0
