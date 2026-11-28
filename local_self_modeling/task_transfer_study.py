"""Audit necessity, counterexamples and transfer for frozen predictive memory."""

from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

from .diagnosis import Experiment
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .task_formation_study import BITS, MAPS
from .task_sequence import SequenceTask, synthesize_sequence, verify_sequence
from .task_sequence_study import describe, latch_sequence
from .task_transfer import predict_frozen, prepare_prediction, synthesize_prediction, verify_prediction
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "task-transfer.json"


def delayed(steps, probe_kind, *, include_active=False):
    active = str(steps - 1)
    initial = {"quiet", "0", active} if include_active else {"quiet", "0"}
    commands = {str(i): ((0, str(i + 1)),) for i in range(steps - 1)}
    commands.update({"quiet": ((0, "quiet"),), active: ((1, active),)})
    labels = {state: state for state in commands}
    if probe_kind == "sense":
        probes = {state: ((i, state),) for i, state in enumerate(sorted(commands))}
    elif probe_kind == "reset":
        probes = dict.fromkeys(commands, ((0, "quiet"),))
    else:
        probes = dict.fromkeys(commands, ())
    plant = Experiment((probe_kind,) if probe_kind else (), frozenset(initial), labels, probes)
    return SequenceTask(plant, ("step",), commands, {"active": frozenset({active})})


def fixtures():
    twins = {"left": ((0, "left"),), "right": ((0, "right"),)}
    plant = Experiment((), frozenset(twins), {state: state for state in twins}, dict.fromkeys(twins, ()))
    yield "hidden_twins", SequenceTask(plant, ("step",), twins, {"either": frozenset(twins)})
    yield "delayed_distinction", delayed(2, "sense")
    yield "inaccessible_distinction", delayed(2, None)
    yield "synchronize", delayed(2, "reset")
    yield "equal_probe_cost", delayed(2, "sense", include_active=True)
    yield "four_step_distinction", delayed(4, "sense")


def physical_receipts(task, state, word):
    receipts = []
    for command in word:
        observed, state = task.transitions[state][task.commands.index(command)]
        receipts.append(observed)
    return receipts


def replay(task, certificate, horizon):
    depth = len(certificate["partitions"]) - 1
    rank = certificate["preparation"][min(horizon, depth)]["initial_rank"]
    if rank is None:
        return None
    runs = []
    for initial in sorted(task.probes.initial):
        state = initial

        def probe(command):
            nonlocal state
            observed, state = task.probes.transitions[state][task.probes.actions.index(command)]
            return observed

        memory, belief, trace = prepare_prediction(task, certificate, horizon, probe)
        check_replay(state in belief, True, "actual body belongs to the frozen belief")
        for length in range(horizon + 1):
            for word in product(task.commands, repeat=length):
                actual = physical_receipts(task, state, word)
                predicted = predict_frozen(task.commands, certificate, horizon, memory, word)
                check_replay(predicted, actual, "frozen code predicts held-out receipts")
        runs.append({"initial": initial, "state": state, "memory": memory,
                     "belief": sorted(belief), "probes": trace})
    check_replay(max(len(run["probes"]) for run in runs), rank, "preparation rank attained by a true start")
    return runs


def transfer(task, runs, key, witnesses):
    if runs is None:
        return None
    grouped = {}
    for run in runs:
        code = tuple(run[key]) if key == "belief" else run[key]
        grouped.setdefault(code, set()).add(run["state"])
    for code, states in grouped.items():
        for pair in combinations(sorted(states), 2):
            word = witnesses[pair]
            if word is not None:
                receipts = [physical_receipts(task, state, word) for state in pair]
                check_replay(receipts[0] != receipts[1], True, "same memory forces conflicting answers")
                return {"possible": False, "memory": code, "states": pair, "word": word, "receipts": receipts}
    return {"possible": True, "memory_values": len(grouped)}


def solve(task):
    certificate = synthesize_prediction(task)
    witnesses = verify_prediction(task, certificate)
    depth = len(certificate["partitions"]) - 1
    horizons = range(max(1, depth) + 1)
    runs = [replay(task, certificate, horizon) for horizon in horizons]
    stable = certificate["partitions"][-1]
    full = runs[depth]
    if full is not None:
        terminal_classes = {stable[run["state"]] for run in full}
        check_replay(terminal_classes, {run["memory"] for run in full}, "one frozen code per required class")
    return {"certificate": certificate, "runs": runs, "depth": depth,
            "one_step_belief_transfer": transfer(task, runs[1], "belief", witnesses),
            "one_step_class_transfer": transfer(task, runs[1], "memory", witnesses)}


def fixture_cases():
    expected = {
        "hidden_twins": ([0], True, True),
        "delayed_distinction": ([0, 0, 1], False, False),
        "inaccessible_distinction": ([0, 0, None], False, False),
        "synchronize": ([0, 0, 1], False, False),
        "equal_probe_cost": ([0, 1, 1], True, False),
        "four_step_distinction": ([0, 0, 0, 0, 1], False, False),
    }
    cases = {}
    for name, task in fixtures():
        report = solve(task)
        bounds = [row["initial_rank"] for row in report["certificate"]["preparation"]]
        belief = report["one_step_belief_transfer"]["possible"]
        classes = report["one_step_class_transfer"]["possible"]
        check_replay((bounds, belief, classes), expected[name], f"declared transfer contrast {name}")
        if name == "synchronize":
            check_replay({run["state"] for run in report["runs"][report["depth"]]}, {"quiet"},
                         "probe physically erases the initial predictive distinction")
        if name == "four_step_distinction":
            check_replay(len(report["one_step_class_transfer"]["word"]), 4, "shortest held-out witness")
        cases[name] = {"plant": describe(task), **report}
    return cases


def census(plan, source):
    totals, depths, grid = Counter(), Counter(), EvidenceDigest()
    worlds = tuple(product(BITS, MAPS, MAPS, BITS))
    for pair in product(worlds, repeat=2):
        task = latch_sequence(pair)
        case = solve(task)
        control_certificate = synthesize_sequence(task)
        verify_sequence(task, control_certificate)
        control = control_certificate["frontier"]
        depth = case["depth"]
        depths[depth] += 1
        preparation = case["certificate"]["preparation"]
        one = preparation[min(1, depth)]["initial_rank"]
        full = preparation[-1]["initial_rank"]
        belief = case["one_step_belief_transfer"]
        classes = case["one_step_class_transfer"]
        if belief is not None:
            check_replay(not classes["possible"] or belief["possible"], True, "retaining belief refines horizon code")
        totals["one_step_winning"] += one is not None
        totals["unrestricted_winning"] += full is not None
        totals["unrestricted_requires_more_probes"] += full is not None and full > one
        totals["one_step_belief_transfers"] += belief is not None and belief["possible"]
        totals["one_step_class_transfers"] += classes is not None and classes["possible"]
        totals["compression_alone_blocks_transfer"] += belief is not None and belief["possible"] and not classes["possible"]
        totals["feedback_control_winning"] += bool(control)
        totals["feedback_control_without_unrestricted_prediction"] += bool(control) and full is None
        grid.record([pair, case, control])
    check_replay(grid.count, plan["finite_plant_cases"], "complete binary latch census")
    check_replay(totals["feedback_control_winning"], source["census"]["totals"]["feedback_winning"],
                 "same visible command interface as the preceding control study")
    return {**grid.summary(), "totals": dict(totals), "stabilization_depths": dict(sorted(depths.items()))}


def evidence(sequence_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(sequence_path, plan["task_sequence_sha256"])
    check_replay(source["study"], "task-sequence", "source control study")
    check_replay(source["census"]["cases"], plan["finite_plant_cases"], "same finite body profiles")
    cases = fixture_cases()
    check_replay(list(cases), plan["fixtures"], "all preregistered transfer contrasts")
    return {"study": "task-transfer", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "task_sequence_sha256": plan["task_sequence_sha256"], "fixtures": cases, "census": census(plan, source)}


def verify_task_transfer(stored, sequence_path):
    expected = read_json(canonical_json(evidence(sequence_path)))
    check_replay(stored, expected, "predictive necessity and frozen transfer evidence")
    return expected["census"]["cases"]
