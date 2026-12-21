"""Frozen study registry. Recompute archived rows, including negative results."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from .evidence import check_replay
from .validation import canonical_json, read_json, read_validation, write_validation

CORE = ("irreversible-certification", "self-model-frontier", "autonomous-composition",
        "causal-self-model", "cross-mechanism-holdout")
STUDIES = CORE + ("support-information", "mixed-probe-horizon", "stationary-formation",
                  "stationary-closure", "frozen-action", "terminal-tracking", "stationary-mistakes",
                  "one-bit-repair", "anonymous-memory", "anonymous-faults", "native-one-bit",
                  "anonymous-tree", "anonymous-suffix", "anonymous-exact", "anonymous-walk",
                  "anonymous-ramp", "anonymous-strip-extension", "anonymous-simulation",
                  "anonymous-overlap-law", "anonymous-suffix-scale", "anonymous-proof-search",
                  "anonymous-edge-game", "anonymous-alignment", "anonymous-minority",
                  "anonymous-critical", "anonymous-first-majority", "anonymous-general-extension",
                  "anonymous-memory-cost", "anonymous-clock", "anonymous-partial-clock")
NATIVE = ("causal-self-model", "stationary-formation", "stationary-closure", "native-one-bit")
PLAN = Path(__file__).resolve().parents[1] / "experiments/self-model-program.json"


def program(args):
    name = args.study
    protocol = PLAN if name in CORE else PLAN.with_name(name+".json")
    raw = protocol.read_bytes()
    plan = read_json(raw)
    if name in NATIVE and args.upstream is None:
        raise ValueError(f"{name} requires --upstream")
    module = import_module("." + name.replace("-", "_"), __package__)
    result = module.study(plan, upstream=args.upstream, reverse=args.command == "verify")
    evidence = read_json(canonical_json(dict(study=name, protocol=plan[name] if protocol == PLAN else plan,
                                            sha256=sha256(raw).hexdigest(),
                                            version=plan["version"], result=result)))
    if args.command == "run":
        write_validation(args.output, evidence)
        print(f"Wrote {name} to {args.output}")
    else:
        check_replay(read_validation(args.report), evidence, name)
        print(f"Verified {name}")
