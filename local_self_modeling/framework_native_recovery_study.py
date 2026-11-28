"""Independently calculate and replay diagnostic-driven native repairs."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, dataclass
from functools import partial
from hashlib import sha256
from itertools import product
import os
from pathlib import Path

from . import framework_native_admission as admission
from . import framework_native_control as control
from . import framework_native_formation as training
from . import framework_native_queue_control as queue
from . import framework_native_recovery as recovery
from .evidence import check_replay
from .framework import BITS, CAPACITY
from .framework_drift_study import load
from .framework_native_admission_study import reference_bit
from .framework_native_exploration_study import add_reference_ordinal, add_reference_record, physical_record, read_ordinal
from .framework_native_formation_study import add_reference_policy, dashboard, infer
from .framework_native_noise_study import assert_terminal, normalize
from .framework_native_queue_control_study import (
    ACQUISITION, CONFIRMATION, independent_terminal, received_action, received_bit,
)
from .native_validation import modules
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-native-recovery.json"
FLAGS = False, True


@dataclass(frozen=True)
class Trial:
    received: tuple
    effect: int
    status: str
    rows: tuple | None

    def codes(self):
        return [0 if a == b else 1 + 2 * tag + a for tag, a, b in self.received]


def reference_trial(initial, invert, changes, profile, works):
    effect = 1 - initial if changes else initial
    receipts = tuple(physical_record(profile, invert, e, works) for e in (initial, effect))
    status, rows = infer(receipts)
    return Trial(receipts, effect, status, rows)


def reference(resources, initial, invert):
    profile = "standard" if resources.primary_readable else "masked"
    primary = reference_trial(initial, invert, resources.primary_changes, profile, resources.command_works)
    rounds = {"primary": primary}
    if primary.status == "missing_tag":
        rounds["alternate"] = reference_trial(primary.effect, invert, resources.alternate_changes,
                                             profile, resources.command_works)
    last = rounds.get("alternate", primary)
    if last.status == "conflicting_tag":
        used_change = resources.alternate_changes if "alternate" in rounds else resources.primary_changes
        feedback = "repaired" if resources.feedback_readable else "masked"
        rounds["feedback"] = reference_trial(last.effect, invert, used_change, feedback, resources.command_works)
    return rounds


def statuses(net, label):
    code = read_ordinal(net, label, len(training.DISPOSITIONS))
    return None if code is None else training.DISPOSITIONS[code]


def add_code(net, location, status):
    add_reference_ordinal(net, location, training.DISPOSITIONS.index(status), len(training.DISPOSITIONS))


def add_bit(net, location, bit):
    value = (net.cell("e"), 0) if bit is None else reference_bit(net, bit)
    net.link(net.boundary(location), value)


def receipt_values(trial):
    if trial is None:
        return [None, None, None]
    before, after = trial.codes()
    return [before, trial.effect, after]


def watch(rounds):
    expected = {name: receipt_values(rounds.get(name)) for name in recovery.ROUNDS}

    def observe(net):
        for lane, receipts in expected.items():
            seen = []
            for ticket, expected_receipt in enumerate(receipts):
                label = admission.receipt(lane, ticket)
                observed = received_bit(net, label) if ticket == 1 else read_ordinal(net, label, len(training.RECORDS))
                if observed is not None:
                    check_replay(observed, expected_receipt, "native trial receipt or inactive branch")
                    seen.append(ticket)
            check_replay(seen, list(range(len(seen))), "trial requests release in order")
            if lane == "alternate" and seen:
                check_replay(statuses(net, "primary.diagnostic"), "missing_tag", "alternate waits for missing tag")
            if lane == "feedback" and seen:
                source = "alternate" if "alternate" in rounds else "primary"
                check_replay(statuses(net, f"{source}.diagnostic"), "conflicting_tag", "sensor repair waits for conflict")
    return observe


def add_round_audit(net, rounds):
    for name in recovery.ROUNDS:
        trial = rounds.get(name)
        values = dashboard(trial.rows if trial else None)
        if trial is None:
            values[training.READY] = None
        for label, bit in values.items():
            add_bit(net, f"{name}.{label}", bit)
        for ticket, code in enumerate(receipt_values(trial)):
            label = admission.receipt(name, ticket)
            if ticket == 1 or code is None:
                add_bit(net, label, code)
            else:
                add_reference_record(net, label, code)
        if trial is None:
            add_bit(net, f"{name}.diagnostic", None)
        else:
            add_code(net, f"{name}.diagnostic", trial.status)


def execute_case(upstream, revision, task):
    group, resources, initial, invert, goal = task
    primitive, _, _, macros = modules(upstream, revision, extra=("lafont_ic_macro_builder",))
    Net = primitive.Net
    rounds = reference(resources, initial, invert)
    final = rounds[next(reversed(rounds))]
    success = resources.command_works and (resources.primary_changes or resources.alternate_changes) and (
        resources.primary_readable or resources.feedback_readable)
    check_replay(final.status == "ready", success, "independent availability criterion")
    sensor_mode = int("feedback" in rounds and resources.feedback_readable)
    model = final.effect ^ invert ^ sensor_mode
    observe = watch(rounds)
    net = Net()
    recovery.attach_recovery(net, macros, initial, invert, resources)
    action = admission.receipt("a", 0)
    prefix = queue.prefix("a", 0)
    if goal is not None:
        check_replay(success, True, "prewired deployment fixture has usable resources")
        queue.append_action(net, macros, "a", 0, "standard", invert, None, ACQUISITION, CONFIRMATION,
                            policy=("F", recovery.POLICY), sensor_mode=("F", recovery.SENSOR_MODE))

    steps = [len(normalize(net, last=bool(initial), observe=observe))]
    if goal is None:
        desired = Net()
        add_bit(desired, admission.tail("a"), final.effect)
        add_bit(desired, recovery.SENSOR_MODE, sensor_mode)
        add_reference_policy(desired, recovery.POLICY, final.rows)
        reply = None
    else:
        check_replay(statuses(net, recovery.DIAGNOSTIC), "ready", "recovery precedes goal input")
        check_replay(received_bit(net, prefix + control.MODEL), model, "native repaired sensor drives the later model")
        check_replay(received_action(net, action), None, "no action before the late goal")
        queue.supply_goal(net, macros, "a", 0, goal)
        steps.append(len(normalize(net, last=bool(initial), observe=observe)))
        reply = (1, final.effect ^ goal, goal)
        check_replay(received_action(net, action), reply, "actual repaired native execution")
        desired = independent_terminal(Net, {"a": final.effect}, {action: reply}, {prefix: (model, set(), action)})

    add_round_audit(desired, rounds)
    add_code(desired, recovery.DIAGNOSTIC, final.status)
    add_bit(desired, recovery.ALTERNATE_USED, int("alternate" in rounds))
    add_bit(desired, recovery.FEEDBACK_USED, int("feedback" in rounds))
    desired.check()
    assert_terminal(net, desired)
    return group, {"resources": astuple(resources), "initial": initial, "invert": invert, "goal": goal,
                   "rounds": {lane: astuple(trial) for lane, trial in rounds.items()},
                   "final": statuses(net, recovery.DIAGNOSTIC), "effect": final.effect, "reply": reply, "steps": steps}


def tasks():
    for bits, initial in product(product(FLAGS, repeat=4), BITS):
        yield "resource_cases", recovery.Resources(*bits), initial, initial, None
    for changes, primary in product(FLAGS, repeat=2):
        yield "inert_command_cases", recovery.Resources(changes, True, primary, True, False), int(changes), 1, None
    for change, sensor, goal in product(FLAGS, FLAGS, BITS):
        yield "end_to_end_deployments", recovery.Resources(change, not change, sensor, not sensor), goal, 1 - goal, goal


def evidence(framework_path, exploration_path, upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    framework = load(framework_path, plan["framework_sha256"])
    earlier = load(exploration_path, plan["exploration_sha256"])
    classes = {profile: framework["summary"]["formed_seed_classes"][profile] for profile in ("standard", "repaired")}
    check_replay(classes, {"standard": CAPACITY, "repaired": CAPACITY}, "retained profiles")
    check_replay(earlier["seed_classes"], classes, "same native exploration scope")
    groups = {name: [] for name in ("resource_cases", "inert_command_cases", "end_to_end_deployments")}
    run = partial(execute_case, upstream, plan["revision"])
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        for name, row in pool.map(run, tasks()):
            groups[name].append(row)
    for key, rows in groups.items():
        check_replay(len(rows), plan[key], f"preregistered {key}")
    check_replay(sum(row["final"] == "ready" for row in groups["resource_cases"]), 18, "all recoverable resource cases")
    return {"study": "framework-native-recovery", "version": plan["version"],
            "plan_sha256": sha256(raw).hexdigest(), "seed_classes": classes,
            "source": {key: plan[key] for key in ("revision", "framework_sha256", "exploration_sha256")},
            "cases": groups}


def verify_native_recovery(stored, framework_path, exploration_path, upstream):
    expected = read_json(canonical_json(evidence(framework_path, exploration_path, upstream)))
    check_replay(stored, expected, "diagnosis-driven native recovery and deployment")
    return len(expected["cases"]["resource_cases"])
