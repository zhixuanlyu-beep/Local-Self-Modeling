"""Replay the protected attribution queue against an independent physical trace."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import product
import os
from pathlib import Path

from . import framework_native_admission as admission
from . import framework_native_attribution as native
from . import framework_native_control as control
from .evidence import check_replay
from .framework import BITS
from .framework_drift_study import load
from .framework_native_exploration_study import add_reference_ordinal, read_ordinal
from .framework_native_noise_study import assert_terminal, normalize
from .framework_noise_study import EvidenceDigest
from .native_validation import modules
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-native-attribution.json"


def schedule(early, environment_after):
    operations = ["first_calibration", "first_use", "stale_use", "second_calibration", "second_use"]
    operations.insert(1 if early else 2, "body_write")
    operations.insert(operations.index(environment_after) + 1, "environment_write")
    return operations


def reference(operations, body, environment, first_goal, last_goal, fault):
    estimate = None
    outputs, models = [], {}
    targets = {"first_use": first_goal, "stale_use": 0, "second_use": last_goal}
    for index, operation in enumerate(operations):
        if operation == "body_write":
            body = 1 - body
            estimate = None
            output = 1
        elif operation == "environment_write":
            environment = 1 - environment
            output = 1
        elif operation.endswith("calibration"):
            denied = ((fault == "deny_first" and operation == "first_calibration")
                      or (fault == "deny_second" and operation == "second_calibration"))
            estimate = None
            output = 4
            if not denied:
                before = environment
                if fault == "bypass" and operation == "first_calibration":
                    environment = 1 - environment
                after = environment if body == 0 else 1 - environment
                estimate = int(before != after)
                output = 2 * before + after
            models[index] = 0 if estimate is None else 1 + estimate
        elif estimate != body:
            output = 0
        else:
            command = int(estimate != targets[operation])
            outcome = int(command != body)
            check_replay(outcome, targets[operation], "independent physical action reaches its late goal")
            output = 1 + 2 * command + outcome
        outputs.append((output, 2 if operation.endswith("write") else 5))
    return outputs, models, (2 * body + environment) * 3 + (0 if estimate is None else 1 + estimate)


def run_queue(Net, macros, case, last):
    body, environment, first_goal, last_goal, early, environment_after, fault = case
    operations = schedule(early, environment_after)
    outputs, models, final_state = reference(operations, body, environment, first_goal, last_goal, fault)
    indices = {operation: ticket for ticket, operation in enumerate(operations)}
    net = Net()
    native.park(net, macros, body, environment)
    for ticket, operation in enumerate(operations):
        if operation.endswith("calibration"):
            native.calibrate(net, macros, ticket, bypass=fault == "bypass" and operation == "first_calibration")
        elif operation.endswith("write"):
            native.write(net, macros, ticket, operation.removesuffix("_write"))
        else:
            native.act(net, macros, ticket)

    labels = [admission.receipt(native.LANE, ticket) for ticket in range(len(operations))]
    permitted, supplied_goals = set(), set()

    def watch(current):
        present = []
        for ticket, (label, (wanted, arity)) in enumerate(zip(labels, outputs)):
            seen = read_ordinal(current, label, arity)
            if seen is not None:
                check_replay(seen, wanted, "physical receipt")
                if operations[ticket].endswith("use"):
                    check_replay(ticket in supplied_goals, True, "action waits for its late goal")
                present.append(ticket)
        check_replay(present, list(range(len(present))), "committed operations form a FIFO prefix")
        for ticket, wanted in models.items():
            seen = read_ordinal(current, native.model_port(ticket), 3)
            if seen is not None:
                check_replay(seen, wanted, "native model derives from the two expected receipts")
                check_replay(len(present) >= ticket, True, "no model before obtaining the state token")
                check_replay(ticket in permitted, True, "no calibration output before the admission reply")
        return len(present)

    steps = []

    def settle(expected_prefix):
        steps.append(len(normalize(net, last=last, observe=watch)))
        check_replay(watch(net), expected_prefix, "exact visible prefix at the event cut")

    first = indices["first_calibration"]
    second = indices["second_calibration"]
    settle(0)
    permitted.add(first)
    control.supply(net, macros, native.permit_port(first), int(fault != "deny_first"))
    settle(indices["first_use"])
    check_replay(read_ordinal(net, native.model_port(first), 3), models[first], "first model is decided before the first goal")
    for name, goal in (("first_use", first_goal), ("stale_use", 0)):
        ticket = indices[name]
        supplied_goals.add(ticket)
        control.supply(net, macros, native.goal_port(ticket), goal)
    settle(second)
    check_replay(outputs[indices["stale_use"]][0], 0, "body write prevents a stale command")
    permitted.add(second)
    control.supply(net, macros, native.permit_port(second), int(fault != "deny_second"))
    settle(indices["second_use"])
    check_replay(read_ordinal(net, native.model_port(second), 3), models[second], "updated model is decided before the second goal")
    supplied_goals.add(indices["second_use"])
    control.supply(net, macros, native.goal_port(indices["second_use"]), last_goal)
    settle(len(operations))

    expected = Net()
    for label, (value, arity) in zip(labels, outputs):
        add_reference_ordinal(expected, label, value, arity)
    for ticket, value in models.items():
        add_reference_ordinal(expected, native.model_port(ticket), value, 3)
    add_reference_ordinal(expected, admission.tail(native.LANE), final_state, len(native.STATES))
    expected.check()
    assert_terminal(net, expected)
    return {"operations": operations, "receipts": [value for value, _ in outputs], "models": models,
            "physical_tail": final_state, "steps": steps}


def run_case(upstream, revision, case):
    primitive, _, _, macros = modules(upstream, revision, extra=("lafont_ic_macro_builder",))
    first, last = [run_queue(primitive.Net, macros, case, order) for order in (False, True)]
    check_replay({k: v for k, v in last.items() if k != "steps"}, {k: v for k, v in first.items() if k != "steps"},
                 "agree under both executable reduction orders")
    return first, last["steps"]


def evidence(source_path, upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(source_path, plan["causal_attribution_sha256"])
    check_replay(source["study"], "causal-attribution", "pinned minimum intervention evidence")
    check_replay(source["regimes"]["held"]["minimum_measurements"], 2, "protected two-probe contract")
    cases = [(*bits, early, site, "none") for bits, early, site in product(
        product(BITS, repeat=4), (False, True), ("first_calibration", "body_write", "second_calibration"))]
    controls = [(body, environment, 0, 1, False, "first_calibration", fault)
                for body, environment, fault in product(BITS, BITS, ("deny_first", "deny_second", "bypass"))]
    check_replay(len(cases), plan["native_cases"], "complete initial states, goals and write positions")
    check_replay(len(controls), plan["control_cases"], "complete control cases")
    grid, witnesses = EvidenceDigest(), []
    tasks = cases + controls
    replay = partial(run_case, upstream, plan["revision"])
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        for case, (first, last_steps) in zip(tasks, pool.map(replay, tasks)):
            final_receipt = first["receipts"][-1]
            if case[-1] != "deny_second":
                check_replay(final_receipt > 0, True, "recovered actions always execute")
                check_replay((final_receipt - 1) % 2, case[3], "recovered actions reach every late target")
            grid.record([case, first, last_steps])
            if case[-1] != "none":
                rejected = "second_use" if case[-1] == "deny_second" else "first_use"
                check_replay(first["receipts"][first["operations"].index(rejected)], 0, "unverified effect never executes")
                witnesses.append([case, first])
    return {"study": "framework-native-attribution", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "upstream_revision": plan["revision"], "cases": len(cases), "control_cases": len(controls),
            "native_replays": grid.summary(), "controls": witnesses}


def verify_native_attribution(stored, source_path, upstream):
    expected = read_json(canonical_json(evidence(source_path, upstream)))
    check_replay(stored, expected, "native causal attribution evidence")
    return expected["native_replays"]["cases"]
