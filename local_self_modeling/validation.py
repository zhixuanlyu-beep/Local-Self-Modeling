"""Orchestrate and independently verify the preregistered validation study."""

import gzip
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .evidence import check_replay, reject_constant, unique_object
from .native_validation import native_cases
from .noisy_diagnosis import diagnose_noisy
from .record_graph import decode, explore_graph
from .validation_matrix import DONORS, Trial, evaluate, trials
from .validation_reference import (
    audit_adaptive, audit_trial, check_graph_subset, fixed_failure, memory_budget, require,
)


PLAN_PATH = Path(__file__).resolve().parents[1] / "experiments" / "validation.json"


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read_json(raw):
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


def load_plan():
    raw = PLAN_PATH.read_bytes()
    return read_json(raw), sha256(raw).hexdigest()


def read_validation(path):
    with gzip.open(path, "rb") as stream:
        return read_json(stream.read())


def write_validation(path, evidence):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as raw:
        temporary = Path(raw.name)
        try:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as stream:
                stream.write(canonical_json(evidence))
                stream.write(b"\n")
            raw.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def graph_subset(plan):
    entries = []
    for bits in product((0, 1), repeat=plan["exhaustive_graph"]["keys"]):
        exploration = explore_graph(tuple(enumerate(bits)), plan["exhaustive_graph"])
        model = None
        if exploration.get("terminals"):
            model = decode(exploration["terminals"][0]["records"], len(bits), 0, 0)
        entries.append({"bits": bits, "exploration": exploration,
                        "consumer": None if model is None else int(model == (1, 0))})
    return entries


def build_report(upstream):
    plan, digest = load_plan()
    evidence = {
        "version": plan["version"],
        "study": "validation",
        "preregistration_sha256": digest,
        "trials": [evaluate(trial) for trial in trials(plan)],
        "adaptive": [diagnose_noisy(limit, flips, erasures)
                     for limit in plan["families"]["adaptive"]["opportunities"]
                     for flips, erasures in plan["noise_budgets"]],
        "fixed_probes": [fixed_failure(limit) for limit in plan["repetitions"]],
        "memory": memory_budget(),
        "graph_schedules": graph_subset(plan),
        "native": native_cases(upstream, plan["native"]),
    }
    evidence = read_json(canonical_json(evidence))
    evidence["summary"] = audit_report(evidence, plan, digest, upstream=None)
    return evidence


def audit_report(evidence, plan, digest, upstream):
    require(evidence["version"] == plan["version"] and evidence["study"] == "validation",
            "unsupported study or report version")
    check_replay(evidence["preregistration_sha256"], digest, "preregistration digest")
    cases = evidence["trials"]
    declared = list(trials(plan))
    require(len(cases) == len(declared), "missing or extra trial records")
    ids = set()
    primary = Counter()
    schedules = Counter()
    summary = defaultdict(Counter)
    ambiguity = {}
    boundary = defaultdict(list)
    examples = {}
    max_steps = max_records = 0

    for index, (entry, trial) in enumerate(zip(cases, declared)):
        identity = trial.identity()
        fingerprint = canonical_json(identity)
        require(fingerprint not in ids, "duplicate trial")
        ids.add(fingerprint)
        candidates, outcome = audit_trial(entry, identity)
        fully_identified = all(bit is not None for bit in entry["model"])
        max_steps = max(max_steps, len(entry["trace"]))
        max_records = max(max_records, len(entry["records"]))
        if trial.schedule != "fifo":
            schedules[trial.schedule] += 1
            require(fully_identified, "noiseless supplementary schedule did not identify")
        elif trial.kind == "boundary":
            require(fully_identified, "boundary behavior was not identified")
            boundary[entry["model"][0]].append(list(trial.world))
        elif trial.control != "intact":
            examples.setdefault(trial.control, index)
            if trial.control in ("blocked_observation", "no_growth"):
                require(all(bit is None for bit in entry["model"]), "control leaked the model")
            if trial.control == "swapped_model":
                intact = Trial("transition", trial.world, trial.initial).identity()
                paired = examples[tuple(trial.world), trial.initial]
                original = cases[paired]
                check_replay(original["case"], intact, "matched training condition")
                for key in ("trace", "records", "predictions"):
                    check_replay(entry[key], original[key], f"matched training {key}")
                require(original["control"][2] and not entry["control"][2]
                        and original["control"][0] != entry["control"][0],
                        "model intervention did not change action and outcome")
                examples[f"swap_{''.join(map(str, trial.world))}_{trial.initial}"] = [paired, index]
        else:
            if trial.kind == "transition" and trial.world in DONORS and trial.repetitions == 1 \
                    and trial.flips == trial.erasures == 0:
                examples[tuple(trial.world), trial.initial] = index
            primary[trial.kind] += 1
            group = f"{trial.kind}/{trial.repetitions}/{trial.flips}/{trial.erasures}"
            row = summary[group]
            row["conditions"] += 1
            row["identified"] += fully_identified
            if outcome is not None:
                for key, value in zip(("reachable", "guaranteed", "achieved"), outcome):
                    row[key] += value
                row["definite_unseen_predictions"] += 56 - entry["predictions"].count("?")
            threshold = 2 * trial.flips + trial.erasures + 1
            if trial.repetitions >= threshold:
                require(fully_identified, "repetition threshold failed")
            elif len(candidates) > 1:
                ambiguity.setdefault(group, {"trial": index,
                                              "alternatives": [list(row) for row in candidates[:2]]})

    check_replay(dict(primary), {kind: plan["families"][kind]["conditions"]
                                for kind in ("transition", "topology")}, "matrix coverage")
    require(sum(primary.values()) == plan["acceptance"]["condition_count"], "matrix total differs")
    for kind in primary:
        for repeats in plan["repetitions"]:
            for flips, erasures in plan["noise_budgets"]:
                if repeats <= 2 * flips + erasures:
                    require(f"{kind}/{repeats}/{flips}/{erasures}" in ambiguity,
                            "missing below-threshold observation collision")
    check_replay({str(label): len(group) for label, group in boundary.items()},
                 {"0": 3, "1": 5}, "boundary classes")
    boundary_collision = [boundary[bit][:2] for bit in (0, 1)]
    adaptive_ids = [(limit, [flips, erasures]) for limit in plan["repetitions"]
                    for flips, erasures in plan["noise_budgets"]]
    check_replay([(entry["opportunities"], entry["budget"]) for entry in evidence["adaptive"]],
                 adaptive_ids, "adaptive coverage")
    for entry in evidence["adaptive"]:
        audit_adaptive(entry)
    expected_fixed = read_json(canonical_json([fixed_failure(limit) for limit in plan["repetitions"]]))
    check_replay(evidence["fixed_probes"], expected_fixed, "fixed-probe census")
    require(all(row["schedules"] == row["collisions"] for row in expected_fixed),
            "fixed sequence distinguished every label")
    check_replay(evidence["memory"], read_json(canonical_json(memory_budget())), "memory budget")
    check_replay([row["solutions"] for row in evidence["memory"]], [0, 0, 6], "memory lower bound")
    check_replay([row["bits"] for row in evidence["graph_schedules"]],
                 [[0, 0], [0, 1], [1, 0], [1, 1]], "graph schedule matrix")
    for row in evidence["graph_schedules"]:
        check_graph_subset(row)
        check_replay(row["consumer"], int(row["bits"] == [1, 0]), "schedule consumer")
    require(len(evidence["native"]) == 4, "native matrix is incomplete")
    if upstream is not None:
        native_cases(upstream, plan["native"], evidence["native"])
    require(all(row["status"] == "verified" for row in evidence["native"]),
            "at least one required native result is incomplete or refuted")
    return {
        "primary": dict(primary), "total_trials": len(cases),
        "groups": {group: dict(row) for group, row in summary.items()},
        "schedules": dict(schedules), "max_record_steps": max_steps, "max_records": max_records,
        "ambiguities": ambiguity, "boundary_collision": boundary_collision,
        "controls": {key: value for key, value in examples.items() if isinstance(key, str)},
    }


def verify_validation(evidence, upstream):
    plan, digest = load_plan()
    check_replay(set(evidence), {"version", "study", "preregistration_sha256", "trials",
                                 "adaptive", "fixed_probes", "memory", "graph_schedules",
                                 "native", "summary"}, "report fields")
    summary = audit_report(evidence, plan, digest, upstream)
    check_replay(evidence["summary"], summary, "validation summary")
    return sum(summary["primary"].values())
