"""Check that native requests generate their own calibration coverage."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from . import framework_native_admission as admission
from . import framework_native_control as control
from . import framework_native_exploration as exploration
from . import framework_native_formation as training
from . import framework_native_queue_control as queue
from .evidence import check_replay
from .framework import BITS, CAPACITY, CONTEXTS
from .framework_drift_study import load
from .framework_native import project_wiring
from .framework_native_admission_study import reference_bit
from .framework_native_formation_study import dashboard, infer, reference_policy
from .framework_native_noise_study import assert_terminal, normalize
from .framework_native_queue_control_study import (
    ACQUISITION, CONFIRMATION, independent_terminal, received_action, received_bit,
)
from .framework_reference import course
from .framework_study import accepted
from .native_validation import modules
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-native-exploration.json"
PROFILES = "standard", "repaired"
ORDERS = False, True
LANE = "a"
FIRST, CHANGED, SECOND = (admission.receipt(LANE, index) for index in range(3))


def record_slots(net, root, arity):
    if net.nodes.get(root) != "g":
        return None
    if arity == 2:
        return [(root, 2), (root, 1)]
    inner, index = net.adj[root, 2]
    if index != 0:
        return None
    left = record_slots(net, inner, arity - 1)
    return None if left is None else [*left, (root, 1)]


def read_ordinal(net, label, arity):
    root, index = net.adj["F", label]
    if index != 0 or net.nodes.get(root) != "g":
        return None
    selector, index = net.adj[root, 1]
    if index != 0:
        return None
    slots = record_slots(net, selector, arity)
    if slots is None or net.adj[root, 2] not in slots:
        return None
    chosen = slots.index(net.adj[root, 2])
    for index, slot in enumerate(slots):
        if index != chosen:
            cell, principal = net.adj[slot]
            if principal != 0 or net.nodes.get(cell) != "e":
                return None
    return chosen


def read_record(net, label):
    return read_ordinal(net, label, len(training.RECORDS))


def read_diagnosis(net):
    ordinal = read_ordinal(net, exploration.DIAGNOSTIC, len(training.DISPOSITIONS))
    return None if ordinal is None else training.DISPOSITIONS[ordinal]


def add_reference_ordinal(net, label, chosen, arity):
    wrapper, base = (net.cell("g") for _ in range(2))
    slots = [(base, 2), (base, 1)]
    selector = base
    for _ in range(arity - 2):
        parent = net.cell("g")
        net.link((parent, 2), (selector, 0))
        slots.append((parent, 1))
        selector = parent
    net.link((wrapper, 1), (selector, 0))
    net.link((wrapper, 0), net.boundary(label))
    for index, slot in enumerate(slots):
        net.link(slot, (wrapper, 2) if index == chosen else (net.cell("e"), 0))


def add_reference_record(net, label, chosen):
    add_reference_ordinal(net, label, chosen, len(training.RECORDS))


def add_reference_diagnosis(net, status):
    add_reference_ordinal(net, exploration.DIAGNOSTIC, training.DISPOSITIONS.index(status), len(training.DISPOSITIONS))


def physical_record(profile, invert, effect, command_works):
    zero, one = effect, effect ^ command_works
    senses = {"standard": effect, "repaired": one, "masked": 0}
    return senses[profile] ^ invert, zero, one


def independent_trial(profile, invert, initial, changes, command_works):
    later = initial ^ changes
    records = tuple(physical_record(profile, invert, effect, command_works) for effect in (initial, later))
    codes = [0 if a == b else 1 + 2 * signal + a for signal, a, b in records]
    status, rows = infer(records)
    return records, codes, later, status, rows


class Audit:
    def __init__(self, replies, status):
        self.replies = replies
        self.status = status
        self.visible = []

    def observe(self, net):
        visible = []
        for name, reader, expected in self.replies:
            data = reader(net, name)
            if data is not None:
                check_replay(data, expected, "physical trial, intervention or deployment receipt")
                visible.append(name)
        order = [name for name, _, _ in self.replies]
        check_replay(visible, order[:len(visible)], "release precedes the next request")
        check_replay(visible[:len(self.visible)], self.visible, "receipts persist across reductions")
        self.visible = visible
        ready = received_bit(net, training.READY)
        if ready is not None:
            check_replay(ready, int(self.status == "ready"), "learner makes the correct acceptance decision")
            check_replay(CHANGED in visible, True, "learner sees data from after native intervention")
        diagnostic = read_diagnosis(net)
        if diagnostic is not None:
            check_replay(diagnostic, self.status, "native diagnosis uses the observed probe records")
            check_replay(CHANGED in visible, True, "diagnostic follows the actual intervention")

    def expect(self, labels):
        check_replay(self.visible, labels, "observed receipts at external event cut")


def wire(Net, macros, profile, invert, initial, changes, command_works):
    net = Net()
    admission.park(net, macros, LANE, initial)
    exploration.attach_exploration(net, macros, LANE, profile, invert, changes=changes,
                                   command_works=command_works)
    check_replay(any(label.startswith("TRAIN.") for _, label in net.free), False,
                 "all learning inputs are wired to the actual native probes")
    return net


def probes(codes, later):
    return [(FIRST, read_record, codes[0]), (CHANGED, received_bit, later), (SECOND, read_record, codes[1])]


def calibration(Net, macros, profile, invert, initial, changes, works, expected_status):
    records, codes, later, status, rows = independent_trial(profile, invert, initial, changes, works)
    check_replay(status, expected_status, "distinguish exploration, observation and control obstructions")
    desired = reference_policy(Net, rows)
    desired.link(desired.boundary(admission.tail(LANE)), reference_bit(desired, later))
    desired.link(desired.boundary(CHANGED), reference_bit(desired, later))
    for label, code in zip((FIRST, SECOND), codes):
        add_reference_record(desired, label, code)
    add_reference_diagnosis(desired, status)
    desired.check()
    steps = []
    for last in ORDERS:
        net = wire(Net, macros, profile, invert, initial, changes, works)
        audit = Audit(probes(codes, later), status)
        steps.append(len(normalize(net, last=last, observe=audit.observe)))
        audit.expect([FIRST, CHANGED, SECOND])
        assert_terminal(net, desired)
    return {"input": (profile, invert, initial), "records": records, "state_after": later,
            "status": read_diagnosis(net), "rows": rows, "steps": steps}


def deployment(Net, macros, profile, invert, initial, further_change, goal):
    _, codes, later, _, rows = independent_trial(profile, invert, initial, True, True)
    effect = later ^ further_change
    model = physical_record(profile, invert, effect, True)[0]
    command = effect ^ goal
    ticket = 4 if further_change else 3
    action = admission.receipt(LANE, ticket)
    name = queue.prefix(LANE, ticket)
    reply = 1, command, goal
    audit_replies = probes(codes, later)
    tail_replies = {CHANGED: later, action: reply}
    ready_labels = [FIRST, CHANGED, SECOND]

    net = wire(Net, macros, profile, invert, initial, True, True)
    if further_change:
        change = admission.receipt(LANE, 3)
        exploration.append_intervention(net, macros, LANE, 3)
        audit_replies.append((change, received_bit, effect))
        tail_replies[change] = effect
        ready_labels.append(change)
    audit_replies.append((action, received_action, reply))
    queue.append_action(net, macros, LANE, ticket, profile, invert, None, ACQUISITION, CONFIRMATION,
                        policy=("F", training.POLICY))
    audit = Audit(audit_replies, "ready")
    pre = len(normalize(net, last=bool(initial), observe=audit.observe))
    audit.expect(ready_labels)
    check_replay(received_bit(net, training.READY), 1, "learned policy on the prewired native action")
    check_replay(received_bit(net, name + control.MODEL), model, "model ready before any task goal")
    queue.supply_goal(net, macros, LANE, ticket, goal)
    post = len(normalize(net, last=bool(initial), observe=audit.observe))
    audit.expect([*ready_labels, action])

    desired = independent_terminal(Net, {LANE: effect}, tail_replies, {name: (model, set(), action)})
    for label, value in dashboard(rows).items():
        desired.link(desired.boundary(label), reference_bit(desired, value))
    for label, code in zip((FIRST, SECOND), codes):
        add_reference_record(desired, label, code)
    add_reference_diagnosis(desired, "ready")
    desired.check()
    assert_terminal(net, desired)
    return {"input": (profile, invert, initial, further_change, goal), "effect": effect,
            "model": model, "receipt": reply, "before_goal": ready_labels, "steps": (pre, post)}


def retained_cases(framework, deployments):
    outputs = {row["input"]: row for row in deployments}
    count = 0
    for profile in PROFILES:
        for candidate, router in accepted(framework["profiles"][profile]["candidate_receipts"]).items():
            _, invert = project_wiring(candidate)
            for context in CONTEXTS:
                actuator, goal = context[2:]
                effect = context[actuator]
                model, _ = course(profile, candidate, context)
                row = outputs[profile, invert, 1 - effect, 0, goal]
                check_replay(row["model"], model, "retained structure's predicted signal")
                check_replay(row["receipt"], (1, router[2 * model + goal], goal), "learned deployment for retained seeds")
                count += 1
    return count


def evidence(framework_path, formation_path, upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    framework = load(framework_path, plan["framework_sha256"])
    formation = load(formation_path, plan["formation_sha256"])
    classes = {profile: framework["summary"]["formed_seed_classes"][profile] for profile in PROFILES}
    check_replay(classes, dict.fromkeys(PROFILES, CAPACITY), "all retained seed classes")
    check_replay(formation["seed_classes"], classes, "source formation scope")
    primitive, _, _, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    Net = primitive.Net
    kinds = (("active", PROFILES, True, True, "ready"),
             ("inert", PROFILES, False, True, "missing_tag"),
             ("masked", ("masked",), True, True, "conflicting_tag"),
             ("unreachable", PROFILES, True, False, "target_unreachable"))
    calibrations = {f"{name}_calibrations": [
        calibration(Net, macros, profile, invert, initial, changes, works, status)
        for profile, invert, initial in product(profiles, BITS, BITS)
    ] for name, profiles, changes, works, status in kinds}
    deployed = [deployment(Net, macros, *case) for case in product(PROFILES, BITS, BITS, BITS, BITS)]
    counts = {name: len(rows) for name, rows in calibrations.items()}
    counts.update({"schedules_per_calibration": len(ORDERS), "literal_deployments": len(deployed),
                   "native_diagnoses": sum(row["status"] in training.DISPOSITIONS for rows in calibrations.values() for row in rows),
                   "retained_circuit_cases": retained_cases(framework, deployed)})
    for name, count in counts.items():
        check_replay(count, plan[name], f"preregistered {name}")
    return {"study": "framework-native-exploration", "version": plan["version"],
            "plan_sha256": sha256(raw).hexdigest(), "seed_classes": classes,
            "source": {key: plan[key] for key in ("revision", "framework_sha256", "formation_sha256")},
            "counts": counts, "calibrations": calibrations, "deployments": deployed}


def verify_native_exploration(stored, framework_path, formation_path, upstream):
    expected = read_json(canonical_json(evidence(framework_path, formation_path, upstream)))
    check_replay(stored, expected, "self-induced native exploration and deployment")
    return expected["counts"]["literal_deployments"]
