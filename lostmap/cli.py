"""Command line: ``python -m lostmap {demo,binding,run,figures}``."""
from __future__ import annotations

import argparse


def _demo(a):
    from . import demo
    return demo.main(offline=a.offline)


def _binding(a):
    from . import binding
    return binding.main(a)


def _run(a):
    from . import run
    mode = "full" if a.full else "smoke"
    status = run.run_section(a.section, preset=a.preset, mode=mode, work=a.work, data=a.data,
                             only=a.only, force=a.force, dry_run=a.list)
    failed = [s for s in status.get("steps", []) if isinstance(s, dict) and s.get("state", "").startswith(("failed", "blocked"))]
    return 1 if failed else 0


def _figures(a):
    from . import figures
    return figures.main(a)


def parser():
    p = argparse.ArgumentParser(prog="lostmap", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="the hotel example and one preference update, from recorded outputs")
    d.add_argument("--offline", action="store_true", help="use only the fixtures shipped with the package (default)")
    d.set_defaults(fn=_demo)

    b = sub.add_parser("binding", help="does a model follow a corrected preference? (Section 3.3)")
    src = b.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="registry key, Hub id or local directory of a checkpoint")
    src.add_argument("--predictions", help="JSONL with item_id and query; scores without a model")
    b.add_argument("--split", default="test", choices=["test", "dev"])
    b.add_argument("--fixture", action="store_true", help="score against the one-pair fixture instead of the dataset")
    b.add_argument("--data", help="dataset location: a local directory or a Hub id (default: $LOSTMAP_DATASET)")
    b.add_argument("--data-revision", help="dataset commit to pin when --data is a Hub id")
    b.add_argument("--limit-pairs", type=int, help="evaluate only the first N complete pairs (a partial run)")
    b.add_argument("--revision", help="model revision (default: the pinned one for registry models)")
    b.add_argument("--dtype", default="bfloat16")
    b.add_argument("--device", default="cuda")
    b.add_argument("--seed", type=int, default=954100, help="seed of the bootstrap interval")
    b.add_argument("--output", default=None, help="output directory (default: outputs/binding/<model>)")
    b.set_defaults(fn=_binding)

    r = sub.add_parser("run", help="run the experiments behind one paper section")
    r.add_argument("--section", type=int, required=True, choices=[3, 4, 5, 6])
    r.add_argument("--preset", default="qwen7b", help="registry key of the checkpoint (configs/models.yaml)")
    scale = r.add_mutually_exclusive_group()
    scale.add_argument("--smoke", action="store_true", help="a small example (default)")
    scale.add_argument("--full", action="store_true", help="the paper-scale run; explicit opt-in")
    r.add_argument("--work", default="outputs", help="work directory; everything is written here")
    r.add_argument("--data", help="dataset location for manifests (default: $LOSTMAP_DATASET)")
    r.add_argument("--only", nargs="*", help="run only these steps")
    r.add_argument("--force", action="store_true",
                   help="rerun steps whose outputs exist (sharded steps keep finished shards, and scripts that refuse to "
                        "overwrite keep their outputs: use a new --work directory to rerun those)")
    r.add_argument("--list", action="store_true", help="print the steps and their commands, run nothing")
    r.set_defaults(fn=_run)

    f = sub.add_parser("figures", help="draw Figures 2 and 3 and Table 1")
    f.add_argument("--from", dest="source", default="paper", choices=["paper", "runs"],
                   help="paper: the saved summaries shipped in figures/data; runs: results you computed")
    f.add_argument("--input", default="outputs", help="work directory of your runs (with --from runs)")
    f.add_argument("--output", default="figures/out")
    f.set_defaults(fn=_figures)
    return p


def main(argv=None):
    import sys
    from .registry import RegistryError

    args = parser().parse_args(argv)
    try:
        return args.fn(args) or 0
    except RegistryError as e:            # a refused model path: one line, no traceback
        print(f"lostmap: {e}", file=sys.stderr)
        return 2
