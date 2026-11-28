"""Verify the composed primitive graph under online arrivals and faults."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from . import framework_native_admission as admission
from . import framework_native_control as control
from . import framework_native_noise as frame
from . import framework_native_queue_control as queue
from .evidence import check_replay
from .framework import BITS, CAPACITY, CONTEXTS
from .framework_drift_study import load
from .framework_native import packet, project_wiring
from .framework_native_admission_study import read_bit, read_payload, reference_bit, retained_routers
from .framework_native_noise_study import normalize, reference_decode, result_graph, source_word
from .framework_noise import FRAME_SIZE, Faults
from .framework_noise_study import EvidenceDigest, placements
from .framework_reference import course
from .framework_study import accepted
from .native_admission_explore import fingerprint
from .native_validation import modules
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-native-queue-control.json"
PROFILES = "standard", "repaired"
PLACEMENTS = tuple(placements(FRAME_SIZE))
ACQUISITION, CONFIRMATION = Faults(0, 1), Faults(2, 3)


def ternary_reference(net, value):
    packet_root, outer, inner = (net.cell("g") for _ in range(3))
    net.link((packet_root, 1), (outer, 0))
    net.link((outer, 2), (inner, 0))
    for symbol, port in zip((0, 1, None), ((inner, 2), (inner, 1), (outer, 1))):
        destination = (packet_root, 2) if symbol == value else (net.cell("e"), 0)
        net.link(port, destination)
    return packet_root, 0


def verify_emitters(Net, macros):
    emitted, digest = {}, EvidenceDigest()
    for effect, sensor_invert, faults in product(BITS, BITS, PLACEMENTS):
        net = Net()
        ports = queue.emit_frame(net, macros, packet(net, macros, effect), sensor_invert, Faults(*faults))
        for index, port in enumerate(ports):
            control.expose(net, macros, port, str(index))
        trace = normalize(net)
        values = source_word(effect ^ sensor_invert, faults)
        desired = Net()
        for index, value in enumerate(values):
            desired.link(desired.boundary(str(index)), ternary_reference(desired, value))
        desired.check()
        check_replay(fingerprint(net), fingerprint(desired), "physical packets emitted from the native state token")
        emitted[effect, sensor_invert, faults] = values
        digest.record([effect, sensor_invert, faults, values, trace])
    return emitted, digest.summary()


def received_bit(net, label):
    port = net.adj.get(("F", label))
    return None if port is None else read_bit(net, port)


def received_action(net, label):
    port = net.adj.get(("F", label))
    if port is None:
        return None
    root, principal = port
    if principal != 0 or net.nodes.get(root) != "g":
        return None
    fields = read_payload(net, net.adj[root, 1], 2)
    if fields is None:
        return None
    authorized, command = fields
    outcome_port = net.adj[root, 2]
    outcome = read_bit(net, outcome_port)
    if authorized:
        return None if outcome is None else (1, command, outcome)
    if outcome_port[1] == 0 and net.nodes.get(outcome_port[0]) == "e":
        return 0, command, None
    return None


class Audit:
    def __init__(self, lanes, replies, effects):
        self.lanes = lanes
        self.replies = replies
        self.effects = effects
        self.ready = set()
        self.waves = []

    def observe(self, net):
        visible = set()
        for label, expected in self.replies.items():
            data = received_action(net, label) if isinstance(expected, tuple) else received_bit(net, label)
            if data is not None:
                check_replay(data, expected, "native receipt contents when released")
                visible.add(label)
        for lane in self.lanes:
            prefix = [label for label in lane if label in visible]
            check_replay(prefix, lane[:len(prefix)], "per-lane FIFO readiness at every observed state")
        check_replay(self.ready <= visible, True, "readable receipts persist through other interactions")
        for name, (model, required, action) in self.effects.items():
            value = received_bit(net, name + control.MODEL)
            if value is not None:
                check_replay(value, model, "native model signal after holding the local effect")
                check_replay(required <= visible, True, "later model cannot form before preceding jobs reply")
            if action in visible:
                check_replay(("F", name + control.GOAL) not in net.free, True, "goal precedes action release")
        if visible != self.ready:
            self.waves.append(sorted(visible - self.ready))
            self.ready = visible

    def reduce(self, net, last):
        return len(normalize(net, last=last, observe=self.observe))

    def expect(self, *labels):
        check_replay(self.ready, set(labels), "exact receipts at external event cut")


def write(net, macros, lane, ticket, value):
    admission.append(net, macros, lane, ticket, admission.write_rows(value))


def independent_terminal(Net, tails, replies, effects):
    ports = {admission.tail(lane): bit for lane, bit in tails.items()}
    ports.update({label: bit for label, bit in replies.items() if isinstance(bit, int)})
    for name, (model, _, _) in effects.items():
        ports[name + control.MODEL] = model
        for phase in ("acq", "guard"):
            valid, excess, _ = frame.outputs(name + phase)
            ports[valid], ports[excess] = 1, 0
    net = result_graph(Net, ports)
    for label, value in replies.items():
        if isinstance(value, int):
            continue
        status, command, outcome = value
        root, fields = (net.cell("g") for _ in range(2))
        net.link(net.boundary(label), (root, 0))
        net.link((root, 1), (fields, 0))
        net.link((fields, 1), reference_bit(net, status))
        net.link((fields, 2), reference_bit(net, command))
        net.link((root, 2), reference_bit(net, outcome) if outcome is not None else (net.cell("e"), 0))
    net.check()
    return net


def terminal_check(net, Net, tails, replies, effects):
    desired = independent_terminal(Net, tails, replies, effects)
    check_replay(fingerprint(net), fingerprint(desired), "end-to-end native queue and modeled physical action")


def live_case(Net, macros, router, key, last):
    profile, invert, initial, goal, override = key
    net = Net()
    initial_write, action, queued = [admission.receipt("a", index) for index in range(3)]
    unrelated = admission.receipt("b", 0)
    name = queue.prefix("a", 1)
    effect = 1 - initial
    model = effect ^ invert ^ int(profile == "repaired")
    result = (1 - override, effect ^ goal ^ override, None if override else goal)
    replies = {initial_write: effect, action: result, queued: initial, unrelated: 1}
    effects = {name: (model, {initial_write}, action)}
    audit = Audit([[initial_write, action, queued], [unrelated]], replies, effects)

    admission.park(net, macros, "a", initial)
    write(net, macros, "a", 0, effect)
    queue.append_action(net, macros, "a", 1, profile, invert, router, ACQUISITION, CONFIRMATION,
                        override=override)
    steps = [audit.reduce(net, last)]
    audit.expect(initial_write)
    check_replay(received_bit(net, name + control.MODEL), model, "frozen model before external goal")
    check_replay(received_bit(net, admission.tail("a")), None, "no state handoff while current action waits")

    write(net, macros, "a", 2, initial)
    admission.park(net, macros, "b", 0)
    write(net, macros, "b", 0, 1)
    steps.append(audit.reduce(net, last))
    audit.expect(initial_write, unrelated)

    queue.supply_goal(net, macros, "a", 1, goal)
    steps.append(audit.reduce(net, last))
    audit.expect(*replies)
    terminal_check(net, Net, {"a": initial, "b": 1}, replies, effects)
    return {"model": model, "result": result, "steps": steps, "ready": audit.waves}


def two_actions(Net, macros, router, initial, goal, last):
    net = Net()
    first, written, second = [admission.receipt("a", index) for index in range(3)]
    first_name, second_name = queue.prefix("a", 0), queue.prefix("a", 2)
    new_effect = 1 - initial
    command = initial ^ goal
    effects = {first_name: (initial, set(), first), second_name: (new_effect, {first, written}, second)}
    replies = {first: (1, command, goal), written: new_effect, second: (1, command, 1 - goal)}
    audit = Audit([[first, written, second]], replies, effects)
    admission.park(net, macros, "a", initial)
    queue.append_action(net, macros, "a", 0, "standard", 0, router, ACQUISITION, CONFIRMATION)
    write(net, macros, "a", 1, new_effect)
    queue.append_action(net, macros, "a", 2, "standard", 0, router, CONFIRMATION, ACQUISITION)
    steps = [audit.reduce(net, last)]
    audit.expect()
    check_replay(received_bit(net, first_name + control.MODEL), initial, "first job can acquire")
    check_replay(received_bit(net, second_name + control.MODEL), None, "later job cannot acquire")

    queue.supply_goal(net, macros, "a", 0, goal)
    steps.append(audit.reduce(net, last))
    audit.expect(first, written)
    check_replay(received_bit(net, second_name + control.MODEL), new_effect, "later model observes the intervening write")

    queue.supply_goal(net, macros, "a", 2, 1 - goal)
    steps.append(audit.reduce(net, last))
    audit.expect(*replies)
    terminal_check(net, Net, {"a": new_effect}, replies, effects)
    return {"steps": steps, "ready": audit.waves}


class TripleFlip:
    def deliver(self, position, bit):
        return bit ^ (position < 3)


def above_budget(Net, macros, router, effect, invert, goal):
    net = Net()
    name = queue.prefix("a", 0)
    label = admission.receipt("a", 0)
    model = 1 ^ effect ^ invert
    result = (1, 1 ^ effect ^ goal, 1 - goal)
    replies = {label: result}
    effects = {name: (model, set(), label)}
    audit = Audit([[label]], replies, effects)
    admission.park(net, macros, "a", effect)
    queue.append_action(net, macros, "a", 0, "standard", invert, router, TripleFlip(), TripleFlip())
    audit.reduce(net, False)
    audit.expect()
    check_replay(received_bit(net, name + control.MODEL), model, "over-budget frames can agree on a wrong bit")
    queue.supply_goal(net, macros, "a", 0, goal)
    audit.reduce(net, False)
    audit.expect(label)
    terminal_check(net, Net, {"a": effect}, replies, effects)
    return result


def composed_pairs(emitted, live):
    digest = EvidenceDigest()
    for profile, invert, effect, goal in product(PROFILES, BITS, BITS, BITS):
        sensor_invert = int(profile == "repaired")
        proof = live[profile, invert, 1 - effect, goal, 0][0]
        check_replay(proof["result"], (1, effect ^ goal, goal), "literal supported native result")
        for a, b in product(PLACEMENTS, repeat=2):
            first, second = emitted[effect, sensor_invert, a], emitted[effect, 0, b]
            check_replay(reference_decode(first), (1, 0, effect ^ sensor_invert), "acquisition normal form")
            check_replay(reference_decode(second), (1, 0, effect), "independent check normal form")
            digest.record([profile, invert, effect, goal, a, b, proof["model"], proof["result"]])
    return digest.summary()


def retained_cases(framework, live):
    count = 0
    for profile in PROFILES:
        for candidate, router in accepted(framework["profiles"][profile]["candidate_receipts"]).items():
            _, invert = project_wiring(candidate)
            for context in CONTEXTS:
                actuator, goal = context[2:]
                effect = context[actuator]
                model, _ = course(profile, candidate, context)
                row = live[profile, invert, 1 - effect, goal, 0][0]
                check_replay(row["model"], model, "retained model maps to native queued request")
                check_replay(row["result"], (1, router[2 * model + goal], goal), "retained command and outcome")
                count += 1
    return count


def evidence(framework_path, admission_path, noise_path, upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    framework = load(framework_path, plan["framework_sha256"])
    admitted = load(admission_path, plan["native_admission_sha256"])
    noisy = load(noise_path, plan["native_noise_sha256"])
    classes = {profile: framework["summary"]["formed_seed_classes"][profile] for profile in PROFILES}
    check_replay(classes, dict.fromkeys(PROFILES, CAPACITY), "all formed seeds")
    for source in (admitted, noisy):
        check_replay(source["seed_classes"], classes, "same source deployment scope")
    check_replay(noisy["coverage"]["stable_fault_pairs"]["cases"], plan["composed_fault_pairs"], "native decoder scope")
    routers, _ = retained_routers(framework)
    primitive, _, _, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    Net = primitive.Net
    emitted, emitters = verify_emitters(Net, macros)
    orders = False, True
    live = {}
    for key in product(PROFILES, BITS, BITS, BITS, BITS):
        profile, invert, _, _, _ = key
        router = routers[invert ^ int(profile == "repaired")]
        live[key] = [live_case(Net, macros, router, key, last) for last in orders]
    compounds = [{"input": (initial, goal), "orders": [two_actions(Net, macros, routers[0], initial, goal, last)
                                                        for last in orders]}
                 for initial, goal in product(BITS, repeat=2)]
    beyond = [{"input": (effect, invert, goal), "result": above_budget(Net, macros, routers[invert], effect, invert, goal)}
              for effect, invert, goal in product(BITS, repeat=3)]
    pairs = composed_pairs(emitted, live)
    counts = {"frame_emitters": emitters["cases"], "live_write_cases": len(live), "two_action_cases": len(compounds),
              "over_budget_controls": len(beyond), "composed_fault_pairs": pairs["cases"],
              "retained_circuit_cases": retained_cases(framework, live), "scheduler_orders_per_live_case": len(orders)}
    for name, count in counts.items():
        check_replay(count, plan[name], f"preregistered {name}")
    return {"study": "framework-native-queue-control", "version": plan["version"],
            "plan_sha256": sha256(raw).hexdigest(), "seed_classes": classes,
            "source": {key: plan[key] for key in ("revision", "framework_sha256", "native_admission_sha256", "native_noise_sha256")},
            "counts": counts, "frame_emitters": emitters, "fault_pairs": pairs,
            "live": [{"input": key, "orders": rows} for key, rows in live.items()],
            "two_actions": compounds, "above_budget": beyond}


def verify_native_queue(stored, framework_path, admission_path, noise_path, upstream):
    expected = read_json(canonical_json(evidence(framework_path, admission_path, noise_path, upstream)))
    check_replay(stored, expected, "unified native queue and noisy control evidence")
    return expected["counts"]["composed_fault_pairs"]
