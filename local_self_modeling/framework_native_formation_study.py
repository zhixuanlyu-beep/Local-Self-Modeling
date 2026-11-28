"""Check goal-free native formation and deploy the learned output without decoding it."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from . import framework_native_admission as admission
from . import framework_native_control as control
from . import framework_native_formation as training
from . import framework_native_queue_control as queue
from .evidence import check_replay
from .framework import BITS, CAPACITY, CONTEXTS
from .framework_drift_study import load
from .framework_native import project_wiring
from .framework_native_admission_study import reference_bit
from .framework_native_noise_study import assert_terminal, normalize, result_graph
from .framework_native_queue_control_study import (
    ACQUISITION, CONFIRMATION, Audit, independent_terminal, received_bit, write,
)
from .framework_noise_study import EvidenceDigest
from .framework_reference import course
from .framework_study import accepted
from .native_admission_explore import clone
from .native_validation import modules
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-native-formation.json"
PROFILES = "standard", "repaired", "masked"
ENDPOINTS = tuple(label for index in range(2) for label in training.input_labels(index))


def infer(records):
    """Independently solve the observed route-to-outcome relation for each signal."""
    rows = {}
    for signal, *outcomes in records:
        if set(outcomes) != set(BITS):
            return "target_unreachable", None
        if signal in rows:
            return ("conflicting_tag" if rows[signal][0] != outcomes[0] else "missing_tag"), None
        commands = tuple(outcomes.index(goal) for goal in BITS)
        rows[signal] = (outcomes[0], *commands)
    return "ready", tuple(rows[signal] for signal in BITS)


def physical_receipt(profile, invert, effect):
    senses = {"standard": effect, "repaired": 1 - effect, "masked": 0}
    return senses[profile] ^ invert, effect, 1 - effect


def dashboard(rows):
    if rows is None:
        return {training.READY: 0, training.ROW0: None, training.ROW1: None}
    return {training.READY: 1, training.ROW0: rows[0][0], training.ROW1: rows[1][0]}


def reference_policy(Net, rows):
    net = result_graph(Net, dashboard(rows))
    add_reference_policy(net, training.POLICY, rows)
    net.check()
    return net


def add_reference_policy(net, name, rows):
    label = net.boundary(name)
    if rows is None:
        net.link(label, (net.cell("e"), 0))
    else:
        root = net.cell("g")
        net.link(label, (root, 0))
        for slot, (predicted, zero, one) in enumerate(rows, 1):
            entry, goals = (net.cell("g") for _ in range(2))
            net.link((root, slot), (entry, 0))
            net.link((entry, 1), reference_bit(net, predicted))
            net.link((entry, 2), (goals, 0))
            net.link((goals, 1), reference_bit(net, zero))
            net.link((goals, 2), reference_bit(net, one))


def supply_records(net, macros, records, *, omit=None):
    fields = (value for record in records for value in record)
    for index, (label, value) in enumerate(zip(ENDPOINTS, fields)):
        if index != omit:
            control.supply(net, macros, label, value)


def withheld(net):
    for label in (training.READY, training.ROW0, training.ROW1):
        check_replay(received_bit(net, label), None, "no calibrated values before two complete trials")
    check_replay(net.adj["F", training.POLICY][1] != 0, True, "no executable policy while a probe is missing")


def receipt_matrix(Net, macros, blank):
    complete, incomplete = EvidenceDigest(), EvidenceDigest()
    categories = {}
    for receipts in product(product(BITS, repeat=3), repeat=2):
        status, rows = infer(receipts)
        desired = reference_policy(Net, rows)
        phases = []
        for last in (False, True):
            net = clone(blank)
            supply_records(net, macros, receipts)
            phases.append(len(normalize(net, last=last)))
            assert_terminal(net, desired)
        complete.record([receipts, status, rows, phases])
        categories[status] = categories.get(status, 0) + 1
        if rows is None:
            continue
        for omitted in range(len(ENDPOINTS)):
            net = clone(blank)
            supply_records(net, macros, receipts, omit=omitted)
            trace = normalize(net)
            withheld(net)
            check_replay(("F", ENDPOINTS[omitted]) in net.free, True, "unreceived record slot stays open")
            incomplete.record([receipts, omitted, trace])
    return complete.summary(), incomplete.summary(), categories


def calibrate(Net, macros, blank, profile, invert, initial):
    order = initial, 1 - initial
    records = tuple(physical_receipt(profile, invert, effect) for effect in order)
    status, rows = infer(records)
    desired = reference_policy(Net, rows)
    phases = []
    for last in (False, True):
        net = clone(blank)
        training.attach_trial(net, macros, 0, profile, invert, order[0])
        first = len(normalize(net, last=last))
        withheld(net)
        training.attach_trial(net, macros, 1, profile, invert, order[1])
        second = len(normalize(net, last=last))
        assert_terminal(net, desired)
        phases.append([first, second])
    return net, {"input": (profile, invert, order), "records": records, "status": status,
                 "rows": rows, "phase_steps": phases}


def deploy(Net, macros, trained, rows, profile, invert, effect, target):
    # The expected rows below only drive assertions. The queued action takes the live policy port.
    net = clone(trained)
    written, action = admission.receipt("a", 0), admission.receipt("a", 1)
    name = queue.prefix("a", 1)
    model = physical_receipt(profile, invert, effect)[0]
    predicted, *commands = rows[model]
    allowed = predicted == effect
    command = commands[target]
    outcome = effect ^ command if allowed else None
    reply = int(allowed), command, outcome
    replies = {written: effect, action: reply}
    effects = {name: (model, {written}, action)}
    audit = Audit([[written, action]], replies, effects)
    admission.park(net, macros, "a", 1 - effect)
    write(net, macros, "a", 0, effect)
    queue.append_action(net, macros, "a", 1, profile, invert, None, ACQUISITION, CONFIRMATION,
                        policy=("F", training.POLICY))
    steps = [audit.reduce(net, last=bool(effect))]
    audit.expect(written)
    check_replay(received_bit(net, name + control.MODEL), model, "deployment freezes a model before the late target")
    queue.supply_goal(net, macros, "a", 1, target)
    steps.append(audit.reduce(net, last=bool(effect)))
    audit.expect(*replies)
    desired = independent_terminal(Net, {"a": effect}, replies, effects)
    for label, bit in dashboard(rows).items():
        desired.link(desired.boundary(label), reference_bit(desired, bit))
    desired.check()
    assert_terminal(net, desired)
    return {"effect": effect, "goal": target, "model": model, "reply": reply, "steps": steps}


def calibration_study(Net, macros, blank):
    cases, deployments = [], []
    for profile, invert, initial in product(PROFILES, BITS, BITS):
        trained, report = calibrate(Net, macros, blank, profile, invert, initial)
        cases.append(report)
        rows = report["rows"]
        if rows is None:
            check_replay(profile, "masked", "masked observation is the physical alias condition")
            check_replay(report["status"], "conflicting_tag", "two distinct effects share one sensor tag")
            continue
        check_replay(profile != "masked", True, "only informative physical calibrations are accepted")
        for effect, target in product(BITS, repeat=2):
            proof = deploy(Net, macros, trained, rows, profile, invert, effect, target)
            check_replay(proof["reply"], (1, effect ^ target, target), "both goals work after native formation")
            deployments.append({"calibration": report["input"], **proof})
    return cases, deployments


def intervention(Net, macros, blank, deployments):
    records = ((0, 0, 1), (1, 1, 0))
    altered = ((0, 1, 0), records[1])
    _, baseline = infer(records)
    _, learned = infer(altered)
    check_replay(learned, ((1, 1, 0), baseline[1]), "only the altered record changes its row")
    trained = clone(blank)
    supply_records(trained, macros, altered)
    normalize(trained)
    assert_terminal(trained, reference_policy(Net, learned))
    matched = {(row["effect"], row["goal"]): row["reply"] for row in deployments
               if row["calibration"] == ("standard", 0, (0, 1))}
    results = []
    for effect, target in product(BITS, repeat=2):
        proof = deploy(Net, macros, trained, learned, "standard", 0, effect, target)
        expected = (0, 1 ^ target, None) if effect == 0 else (1, 1 ^ target, target)
        check_replay(proof["reply"], expected, "changed training evidence alters only one deployment context")
        results.append({"matched_unmodified_reply": matched[effect, target], **proof})
    return {"same_tags": (0, 1), "original_records": records, "altered_records": altered, "deployments": results}


def retained_cases(framework, calibrations):
    policies = {(profile, invert): rows["rows"] for rows in calibrations
                for profile, invert, _ in (rows["input"],) if rows["rows"] is not None}
    count = 0
    for profile in PROFILES[:2]:
        for candidate, router in accepted(framework["profiles"][profile]["candidate_receipts"]).items():
            _, invert = project_wiring(candidate)
            rows = policies[profile, invert]
            for context in CONTEXTS:
                actuator, goal = context[2:]
                effect = context[actuator]
                model, _ = course(profile, candidate, context)
                check_replay(rows[model][0], effect, "learned prediction matches retained model case")
                check_replay(rows[model][1 + goal], router[2 * model + goal], "learned policy matches retained command")
                count += 1
    return count


def evidence(framework_path, queue_path, upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    framework = load(framework_path, plan["framework_sha256"])
    queue_report = load(queue_path, plan["queue_control_sha256"])
    classes = {profile: framework["summary"]["formed_seed_classes"][profile] for profile in PROFILES[:2]}
    check_replay(classes, dict.fromkeys(PROFILES[:2], CAPACITY), "all formed seed classes")
    check_replay(queue_report["seed_classes"], classes, "queue deployment source scope")
    primitive, _, _, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    Net = primitive.Net
    blank = Net()
    training.attach_calibrator(blank, macros)
    check_replay(blank.active(), [], "blank calibration has no physical input")
    withheld(blank)
    complete, incomplete, categories = receipt_matrix(Net, macros, blank)
    trained, deployed = calibration_study(Net, macros, blank)
    changed = intervention(Net, macros, blank, deployed)
    counts = {
        "receipt_pairs": complete["cases"], "accepted_receipt_pairs": categories["ready"],
        "incomplete_receipt_graphs": incomplete["cases"], "physical_calibrations": len(trained),
        "accepted_calibrations": sum(row["status"] == "ready" for row in trained), "queued_deployments": len(deployed),
        "receipt_intervention_deployments": len(changed["deployments"]),
        "retained_circuit_cases": retained_cases(framework, trained),
    }
    for name, count in counts.items():
        check_replay(count, plan[name], f"preregistered {name}")
    return {"study": "framework-native-formation", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "source": {key: plan[key] for key in ("revision", "framework_sha256", "queue_control_sha256")},
            "seed_classes": classes, "counts": counts, "receipt_categories": categories, "complete": complete,
            "incomplete": incomplete, "physical": trained, "deployments": deployed, "intervention": changed}


def verify_native_formation(stored, framework_path, queue_path, upstream):
    expected = read_json(canonical_json(evidence(framework_path, queue_path, upstream)))
    check_replay(stored, expected, "native policy formation and deployment evidence")
    return expected["counts"]["queued_deployments"]
