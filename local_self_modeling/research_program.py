"""Frozen study registry. Recompute archived rows, including negative results."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from .evidence import check_replay
from .validation import canonical_json, read_json, read_validation, write_validation

STUDIES = ("irreversible-certification", "self-model-frontier", "autonomous-composition",
           "causal-self-model", "cross-mechanism-holdout")
PLAN = Path(__file__).resolve().parents[1] / "experiments/self-model-program.json"


def program(args):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    name = args.study
    if name == "causal-self-model" and args.upstream is None:
        raise ValueError("causal-self-model requires --upstream")
    module = import_module("." + name.replace("-", "_"), __package__)
    result = module.study(plan, upstream=args.upstream, reverse=args.command == "verify")
    evidence = read_json(canonical_json(dict(study=name, protocol=plan[name],
                                            sha256=sha256(raw).hexdigest(),
                                            version=plan["version"], result=result)))
    if args.command == "run":
        write_validation(args.output, evidence)
        print(f"Wrote {name} to {args.output}")
    else:
        check_replay(read_validation(args.report), evidence, name)
        print(f"Verified {name}")
