"""Check the native control cuts against an independent behavioral reference."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from . import framework_native_control as native
from .evidence import check_replay
from .framework import BITS, CAPACITY, CONTEXTS
from .framework_drift_study import load
from .framework_native import project_wiring
from .framework_native_admission_study import read_bit, reference_bit, reference_graph, retained_routers
from .framework_reference import course
from .framework_study import accepted
from .native_admission_explore import clone, explore, fingerprint, rooted
from .native_validation import modules
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-native-control.json"
PROFILES = "standard", "repaired", "masked"


def bit_at(net, label):
    return read_bit(net, net.adj["F", label])


def observed(profile, effect, invert):
    pulse = 0 if profile == "masked" else effect ^ (profile == "repaired")
    return pulse ^ invert


def goal_waiting(Net, model, prediction):
    net = reference_graph(Net, {native.MODEL: (model,), native.PREDICTED: (prediction,)})
    gate, menu = (net.cell("g") for _ in range(2))
    net.link((gate, 0), net.boundary(native.GOAL))
    net.link((gate, 1), net.boundary(native.COMMAND))
    net.link((gate, 2), (menu, 0))
    for target in BITS:
        net.link((menu, 1 + target), reference_bit(net, prediction ^ target))
    net.check()
    return net


def physical_result(Net, model, prediction, command, current):
    authorized = int(prediction == current)
    values = {native.MODEL: (model,), native.STATUS: (authorized,)}
    if authorized:
        values[native.OUTCOME] = (current ^ command,)
    net = reference_graph(Net, values)
    if not authorized:
        net.link(net.boundary(native.OUTCOME), (net.cell("e"), 0))
    net.check()
    return net


class Proofs:
    def __init__(self, primitive, execution, limits):
        self.Net = primitive.Net
        self.primitive = primitive
        self.execution = execution
        self.limits = limits

    def check(self, net, desired=None, *, model=None, blocked=(), guard=False):
        graph = explore(net, self.execution, self.limits)
        summary = graph.summary()
        check_replay(summary["all_executions_terminate"], True, "exhaustive finite stage")
        check_replay(len(graph.terminal_ids), 1, "unique native terminal cut")
        for state in graph.states:
            if model is not None:
                check_replay(bit_at(state, native.MODEL), model, "causal intervention preserves the frozen model")
            for label in blocked:
                check_replay(bit_at(state, label), None, f"unavailable output {label}")
            if guard and bit_at(state, native.OUTCOME) is not None:
                check_replay(bit_at(state, native.STATUS), 1, "outcome requires native authorization")

        terminal_id = graph.terminal_ids[0]
        terminal = graph.states[terminal_id]
        if desired is not None:
            check_replay(fingerprint(terminal), fingerprint(desired), "independent port result")
            check_replay(self.primitive.isomorphic(terminal, desired), True, "literal terminal isomorphism")
        trace = graph.trace_to(terminal_id)
        replayed = self.execution.replay(net, trace)
        check_replay(fingerprint(replayed), fingerprint(terminal), "native stage trace replay")
        return {"statistics": summary, "trace": trace}, terminal


def active_core(net):
    """Remove only a disconnected, known-normal model packet from the equivalence key."""
    root, _ = net.adj["F", native.MODEL]
    _, _, labels = rooted(net, root)
    check_replay(labels == {native.MODEL}, True, "frozen model has no active connections")
    check_replay(bit_at(net, native.MODEL) in BITS, True, "frozen packet is normal")
    cycles, anchored, closed = fingerprint(net)
    return cycles, tuple(row for row in anchored if row[0] != native.MODEL), closed


def acquisition(proofs, macros):
    rows, frozen = [], {}
    for profile, effect, invert in product(PROFILES, BITS, BITS):
        graph = native.acquire(proofs.Net, macros, profile, effect, invert)
        model = observed(profile, effect, invert)
        desired = reference_graph(proofs.Net, {native.MODEL: (model,), native.DISPATCH: (model,)})
        proof, terminal = proofs.check(graph, desired)
        key = profile, effect, invert
        rows.append({"input": key, "model": model, **proof})
        frozen[key] = terminal
    return rows, frozen


def routing(proofs, macros, frozen, routers):
    waiting, routed, cuts = [], [], {}
    for orientation, model, override in product(BITS, repeat=3):
        key = orientation, model, override
        origin = "standard", model ^ orientation, orientation
        graph = clone(frozen[origin])
        native.prepare_readout(graph, macros, routers[orientation], override=override)
        predicted = model ^ orientation ^ override
        proof, unbound = proofs.check(graph, goal_waiting(proofs.Net, model, predicted), model=model,
                                      blocked=(native.COMMAND,))
        waiting.append({"input": key, "acquisition": origin, "prediction": predicted, **proof})
        for target in BITS:
            graph = clone(unbound)
            native.supply(graph, macros, native.GOAL, target)
            command = predicted ^ target
            values = {native.MODEL: (model,), native.PREDICTED: (predicted,), native.COMMAND: (command,)}
            proof, normalized = proofs.check(graph, reference_graph(proofs.Net, values), model=model)
            routed.append({"input": (*key, target), "prediction": predicted, "command": command, **proof})
            cuts[(*key, target)] = normalized
    return waiting, routed, cuts


def guarding(proofs, macros, cuts):
    unbound_rows, checked_rows, bypass_rows = [], [], []
    shapes = {}
    for key, routed in cuts.items():
        orientation, model, override, target = key
        prediction = model ^ orientation ^ override
        command = prediction ^ target
        graph = clone(routed)
        native.prepare_guard(graph, macros)
        proof, waiting = proofs.check(graph, model=model, blocked=(native.STATUS, native.OUTCOME))
        check_replay(("F", native.CURRENT) in waiting.free, True, "guard awaits a physical packet")
        unbound_rows.append({"input": key, **proof})
        for current in BITS:
            graph = clone(waiting)
            native.supply(graph, macros, native.CURRENT, current)
            core = active_core(graph)
            case = (*key, current)
            inputs = prediction, command, current
            if inputs not in shapes:
                desired = physical_result(proofs.Net, model, *inputs)
                proof, _ = proofs.check(graph, desired, model=model, guard=True)
                shapes[inputs] = (core, case, proof)
            known, source, _ = shapes[inputs]
            check_replay(core, known, "reuse only an exactly isomorphic physical core")
            permitted = current == prediction
            checked_rows.append({"input": case, "physical_inputs": inputs, "shape": source,
                                 "status": int(permitted), "outcome": target if permitted else None})

        if override == 0:
            graph = clone(routed)
            native.prepare_bypass(graph, macros)
            current = 1 - prediction
            native.supply(graph, macros, native.CURRENT, current)
            desired = reference_graph(proofs.Net, {native.MODEL: (model,), native.OUTCOME: (1 - target,)})
            proof, _ = proofs.check(graph, desired, model=model)
            bypass_rows.append({"input": (*key, current), "outcome": 1 - target, **proof})
    shape_rows = [{"physical_inputs": inputs, "input": case, **proof}
                  for inputs, (_, case, proof) in shapes.items()]
    return unbound_rows, checked_rows, shape_rows, bypass_rows


def masked_pairs(frozen, routed, checked):
    actions = {row["input"]: row for row in routed}
    outcomes = {row["input"]: row for row in checked}
    rows = []
    for invert, goal in product(BITS, repeat=2):
        # Both hidden physical values give the actual same normalized native port graph.
        expected = fingerprint(frozen["standard", 0, invert])
        for effect in BITS:
            check_replay(fingerprint(frozen["masked", effect, invert]), expected, "native masked observation alias")
        key = invert, invert, 0, goal
        command = actions[key]["command"]
        pair = [outcomes[(*key, effect)]["outcome"] for effect in BITS]
        check_replay(pair, [goal, None], "an aliased model cannot authorize both physical effects")
        rows.append({"invert": invert, "goal": goal, "shared_model": invert, "command": command, "outcomes": pair})
    return rows


def retained_cases(framework, frozen, routed):
    actions = {row["input"]: row for row in routed}
    count = 0
    for profile in PROFILES[:2]:
        for candidate, router in accepted(framework["profiles"][profile]["candidate_receipts"]).items():
            _, invert = project_wiring(candidate)
            for context in CONTEXTS:
                actuator, target = context[2:]
                effect = context[actuator]
                model, _ = course(profile, candidate, context)
                graph = frozen[profile, effect, invert]
                check_replay(bit_at(graph, native.MODEL), model, "retained circuit model matches native sensing")
                orientation = model ^ effect
                row = actions[orientation, model, 0, target]
                check_replay(row["command"], router[2 * model + target], "retained circuit matches native dispatch")
                count += 1
    return count


def evidence(framework_path, admission_path, upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    framework = load(framework_path, plan["framework_sha256"])
    admission = load(admission_path, plan["native_admission_sha256"])
    classes = {profile: framework["summary"]["formed_seed_classes"][profile] for profile in PROFILES[:2]}
    check_replay(classes, dict.fromkeys(PROFILES[:2], CAPACITY), "all formed seed classes")
    check_replay(classes, admission["seed_classes"], "same retained structures as native admission")
    routers, _ = retained_routers(framework)
    primitive, _, execution, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    proofs = Proofs(primitive, execution, {key: plan[key] for key in ("max_states", "max_transitions", "max_cells")})
    acquired, frozen = acquisition(proofs, macros)
    waiting, routed, cuts = routing(proofs, macros, frozen, routers)
    unbound, checked, shapes, bypass = guarding(proofs, macros, cuts)
    coverage = {"acquisition_graphs": acquired, "closed_goal_graphs": waiting, "late_goal_graphs": routed,
                "unbound_guard_graphs": unbound, "physical_guard_graphs": checked, "physical_guard_shapes": shapes,
                "guard_bypass_graphs": bypass, "masked_observation_pairs": masked_pairs(frozen, routed, checked)}
    for key, rows in coverage.items():
        check_replay(len(rows), plan[key], f"preregistered {key}")
    count = retained_cases(framework, frozen, routed)
    check_replay(count, plan["retained_circuit_cases"], "preregistered retained deployment matrix")
    return {"study": "framework-native-control", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "source": {key: plan[key] for key in ("revision", "framework_sha256", "native_admission_sha256")},
            "seed_classes": classes, "retained_circuit_cases": count, "coverage": coverage}


def verify_native_control(stored, framework_path, admission_path, upstream):
    expected = read_json(canonical_json(evidence(framework_path, admission_path, upstream)))
    check_replay(stored, expected, "primitive IC staged control evidence")
    return len(expected["coverage"]["physical_guard_graphs"])
