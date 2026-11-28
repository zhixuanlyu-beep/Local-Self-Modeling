"""Check primitive scheduling, independent port receipts, and live tail append."""

from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path

from .evidence import check_replay
from .framework import BITS, CAPACITY, CONTEXTS, BodyEpisode
from .framework_drift_study import load
from .framework_native_admission import action_rows, append, park, receipt, tail, write_rows
from .framework_reference import course
from .framework_study import accepted
from .native_admission_explore import explore, fingerprint
from .native_validation import modules
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-native-admission.json"


def reference_bit(net, bit):
    root, selector, erase = (net.cell(kind) for kind in ("g", "g", "e"))
    net.link((root, 1), (selector, 0))
    net.link((root, 2), (selector, 2 - bit))
    net.link((selector, 1 + bit), (erase, 0))
    return root, 0


def reference_graph(Net, values):
    net = Net()
    for label, bits in values.items():
        value = reference_bit(net, bits[0])
        for bit in bits[1:]:
            root = net.cell("g")
            net.link((root, 1), value)
            net.link((root, 2), reference_bit(net, bit))
            value = root, 0
        net.link(net.boundary(label), value)
    net.check()
    return net


def read_bit(net, port):
    root, index = port
    if index != 0 or net.nodes.get(root) != "g":
        return None
    selector, principal = net.adj[root, 1]
    attached, selected = net.adj[root, 2]
    if principal != 0 or net.nodes.get(selector) != "g" or attached != selector or selected not in (1, 2):
        return None
    erase, index = net.adj[selector, 3 - selected]
    if index != 0 or net.nodes.get(erase) != "e":
        return None
    return 2 - selected


def read_payload(net, port, width):
    if width == 1:
        bit = read_bit(net, port)
        return None if bit is None else (bit,)
    cell, index = port
    if index != 0 or net.nodes.get(cell) != "g":
        return None
    last = read_bit(net, net.adj[cell, 2])
    front = read_payload(net, net.adj[cell, 1], width - 1)
    if front is None or last is None:
        return None
    return (*front, last)


def certify(initial, values, sequences, primitive, execution, limits, *, ordered=True):
    desired = reference_graph(primitive.Net, values)
    space = explore(initial, execution, limits)
    statistics = space.summary()
    check_replay(statistics["all_executions_terminate"], True, "full native schedule search")
    check_replay(bool(space.terminal_ids), True, "at least one native terminal")
    labels = [label for sequence in sequences for label in sequence]
    ready = []
    first_only = {}
    for index, state in enumerate(space.states):
        observed = set()
        for label in labels:
            value = read_payload(state, state.adj["F", label], len(values[label]))
            if value is not None:
                check_replay(value, values[label], "correct receipt when it becomes readable")
                observed.add(label)
        if ordered:
            for sequence in sequences:
                seen = [label for label in sequence if label in observed]
                check_replay(seen, sequence[:len(seen)], "ready receipts form a FIFO prefix")
        if len(observed) == 1:
            first_only.setdefault(next(iter(observed)), index)
        ready.append(observed)
    for edge in space.edges:
        if not ready[edge.source] <= ready[edge.target]:
            raise ValueError("a previously returned receipt was lost")
    for index in space.terminal_ids:
        check_replay(fingerprint(space.states[index]), fingerprint(desired), "independent terminal port structure")
        check_replay(primitive.isomorphic(space.states[index], desired), True, "upstream isomorphism of terminal ports")
    terminal_trace = space.trace_to(space.terminal_ids[0])
    replayed = execution.replay(initial, terminal_trace)
    check_replay(fingerprint(replayed), fingerprint(desired), "native terminal trace replay")
    return {"statistics": statistics, "terminal_trace": terminal_trace, "first_receipts": sorted(first_only)}, space, first_only


def write(net, macros, lane, ticket, value):
    append(net, macros, lane, ticket, write_rows(value))


def act(net, macros, lane, ticket, orientation, router, target, override=False):
    append(net, macros, lane, ticket, action_rows(orientation, router, target, override))


def action_value(effect, orientation, target, override=False):
    return (effect ^ orientation, effect ^ target ^ override, target ^ override)


def append_commutes(space, macros, written):
    extended = []
    for state in space.states:
        graph = deepcopy(state)
        write(graph, macros, "a", 1, written)
        graph.check()
        extended.append(graph)
    for edge in space.edges:
        before = deepcopy(extended[edge.source])
        if edge.pair not in before.active():
            raise ValueError("arrival removed an already enabled local interaction")
        before.reduce(*edge.pair)
        check_replay(fingerprint(before), fingerprint(extended[edge.target]), "append/reduce commutation")
    return {"cuts": len(extended), "terminal_cuts": len(space.terminal_ids), "commuting_edges": len(space.edges)}


def retained_routers(framework):
    routers = {}
    count = 0
    for profile in ("standard", "repaired"):
        for candidate, router in accepted(framework["profiles"][profile]["candidate_receipts"]).items():
            orientation, _ = course(profile, candidate, (0, 0, 0, 0))
            if orientation in routers:
                check_replay(router, routers[orientation], "retained routers with one polarity agree")
            routers[orientation] = router
            for context in CONTEXTS:
                actuator, target = context[2:]
                effect = context[actuator]
                signal, _ = course(profile, candidate, context)
                result = action_rows(orientation, router, target, False)[effect]
                check_replay(result, (effect, action_value(effect, orientation, target)), "retained case lowering")
                check_replay(signal, result[1][0], "model signal from the independently evaluated circuit")
                count += 1
    check_replay(sorted(routers), list(BITS), "both retained polarities")
    return routers, count


def graph_cases(primitive, execution, macros, limits, routers):
    one, ordered, online, independent, bypass = [], [], [], [], []
    a0, a1, b0 = receipt("a", 0), receipt("a", 1), receipt("b", 0)
    a_tail, b_tail = tail("a"), tail("b")

    def seeded(effect):
        net = primitive.Net()
        park(net, macros, "a", effect)
        return net

    def inspect(net, reference, *, lanes=None, fifo=True):
        if lanes is None:
            lanes = [[label for label in (a0, a1) if label in reference]]
        return certify(net, reference, lanes, primitive, execution, limits, ordered=fifo)

    for effect, written in product(BITS, repeat=2):
        net = seeded(effect)
        write(net, macros, "a", 0, written)
        proof, _, _ = inspect(net, {a0: (written,), a_tail: (written,)})
        one.append({"input": ["write", effect, written], **proof})

    for effect, orientation, target, override in product(BITS, repeat=4):
        net = seeded(effect)
        router = routers[orientation]
        act(net, macros, "a", 0, orientation, router, target, override)
        proof, space, _ = inspect(net, {a0: action_value(effect, orientation, target, override), a_tail: (effect,)})
        one.append({"input": ["action", effect, orientation, target, override], **proof})
        if override:
            continue

        written = 1 - effect
        online.append({"input": [effect, orientation, target, written], **append_commutes(space, macros, written)})
        appended = deepcopy(net)
        write(appended, macros, "a", 1, written)
        proof, _, _ = inspect(appended, {a0: action_value(effect, orientation, target), a1: (written,), a_tail: (written,)})
        ordered.append({"input": ["action-write", effect, orientation, target], **proof})

        prefixed = seeded(effect)
        write(prefixed, macros, "a", 0, written)
        act(prefixed, macros, "a", 1, orientation, router, target)
        proof, _, _ = inspect(prefixed, {a0: (written,), a1: action_value(written, orientation, target), a_tail: (written,)})
        ordered.append({"input": ["write-action", effect, orientation, target], **proof})

    net = seeded(0)
    act(net, macros, "a", 0, 0, routers[0], 0)
    park(net, macros, "b", 0)
    write(net, macros, "b", 0, 1)
    proof, _, first = inspect(net, {a0: action_value(0, 0, 0), a_tail: (0,), b0: (1,), b_tail: (1,)}, lanes=[[a0], [b0]])
    check_replay(sorted(first), [a0, b0], "either independent actuator may return first")
    independent.append(proof)

    net = seeded(0)
    write(net, macros, "a", 0, 1)
    parked = "detached.write.tail"
    macros.macro_connect(net, ("F", a_tail), net.boundary(parked))
    park(net, macros, "a", 0)
    act(net, macros, "a", 1, 0, routers[0], 0)
    stale = action_value(0, 0, 0)
    proof, space, first = inspect(net, {a0: (1,), a1: stale, a_tail: (0,), parked: (1,)}, fifo=False)
    check_replay(a1 in first, True, "detached successor can return before its predecessor")
    trace = space.trace_to(first[a1])
    witnessed = execution.replay(net, trace)
    check_replay(read_payload(witnessed, witnessed.adj["F", a0], 1), None, "earlier write still pending")
    emitted = read_payload(witnessed, witnessed.adj["F", a1], 3)
    check_replay(emitted, stale, "stale command in out-of-order replay")
    outcome = BodyEpisode("standard", (1, 0, 0, 0))._apply(0, emitted[1])
    check_replay(outcome, 1, "using the stale command after the earlier write fails")
    bypass.append({**proof, "early_trace": trace, "stale_command": emitted[1], "outcome_after_write": outcome})
    return {"single_job_graphs": one, "serialized_graphs": ordered, "arrival_commutation_graphs": online,
            "independent_lane_graphs": independent, "bypass_graphs": bypass}


def evidence(framework_path, fair_path, upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    framework = load(framework_path, plan["framework_sha256"])
    fair = load(fair_path, plan["fair_admission_sha256"])
    classes = {profile: framework["summary"]["formed_seed_classes"][profile] for profile in ("standard", "repaired")}
    check_replay(classes, {"standard": CAPACITY, "repaired": CAPACITY}, "all formed circuit seed classes")
    check_replay(classes, fair["seed_classes"], "same source admission scope")
    routers, count = retained_routers(framework)
    check_replay(count, plan["retained_lowering_cases"], "preregistered retained graph lowering cases")
    primitive, _, execution, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    limits = {key: plan[key] for key in ("max_states", "max_transitions", "max_cells")}
    graphs = graph_cases(primitive, execution, macros, limits, routers)
    for name, rows in graphs.items():
        check_replay(len(rows), plan[name], f"preregistered {name}")
    return {"study": "framework-native-admission", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "source": {key: plan[key] for key in ("revision", "framework_sha256", "fair_admission_sha256")},
            "seed_classes": classes, "retained_lowering_cases": count, "graphs": graphs}


def verify_native_admission(stored, framework_path, fair_path, upstream):
    expected = read_json(canonical_json(evidence(framework_path, fair_path, upstream)))
    check_replay(stored, expected, "primitive IC native admission evidence")
    return sum(len(rows) for rows in expected["graphs"].values())
