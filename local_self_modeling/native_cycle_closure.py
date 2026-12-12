"""Compositional certificates for the two cuts of a native cycle."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from .evidence import check_replay
from .framework_native import packet
from .framework_native_control import expose, supply
from .framework_native_exploration_study import add_reference_ordinal, read_ordinal
from .framework_native_noise_study import assert_terminal, diamonds, normalize
from .native_admission_explore import fingerprint
from .native_cycle import attach
from .native_validation import modules
from .validation import canonical_json, read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/native-cycle-closure.json"
PORTS = (("0.pair", 6), ("0.model", 3), ("0.command", 3), ("0.outcome", 3), ("state", 3))
INPUTS = tuple(product(range(3), *([range(2)] * 5)))


def rule_drops(primitive):
    """Check closure and strict descent on the pinned rule declarations."""
    weights = {"g": 2, "e": 1}
    drops = {}
    for a, b in (("g", "g"), ("g", "e"), ("e", "e")):
        cells, _ = primitive.RULES[a, b]
        delta = weights[a] + weights[b] - sum(weights[k] for k in cells.values())
        if delta <= 0:
            raise ValueError("nondecreasing primitive rule")
        drops[a + b] = delta
    return drops


def physical(inputs):
    record, body, offset, available, invert, goal = inputs
    if record:
        pair, model = 5, record
    elif available:
        pair, model = 2 * offset + int(offset != body), 1 + body
    else:
        return [4, 0, 0, 0, 0]
    # Pick the route whose predicted output meets the goal.
    predicted = model - 1
    route = (predicted, 1 - predicted).index(goal)
    if invert:
        route = 1 - route
    output = (body, 1 - body)[route]
    return [pair, model, route + 1, output + 1, model if output == goal else 0]


def transition(Net, macros, inputs, last):
    old, body, offset, available, invert, goal = inputs
    net = Net()
    expose(net, macros, packet(net, macros, old, 3), "state")
    initial = Net()
    add_reference_ordinal(initial, "state", old, 3)
    assert_terminal(net, initial)
    attach(net, macros, 0, body, offset, available, invert)
    before = len(normalize(net, last=last))
    expected = physical(inputs)
    pre = [read_ordinal(net, name, size) for name, size in PORTS[:3]]
    check_replay(pre, expected[:2] + [None], "pair and prediction precede command")
    cut = sha256(canonical_json(fingerprint(net))).hexdigest()
    supply(net, macros, "goal", goal)
    after = len(normalize(net, last=last))
    desired = Net()
    for (name, size), value in zip(PORTS, expected):
        add_reference_ordinal(desired, name, value, size)
    desired.check()
    assert_terminal(net, desired)
    return {"inputs": list(inputs), "row": [read_ordinal(net, *port) for port in PORTS],
            "cut": cut, "steps": [before, after]}


def recovery(table, body, budget):
    """Worst first hitting times. Availability resets the consecutive-miss budget."""
    target = 1 + body
    values = {(target, left): 0 for left in range(budget + 1)}
    pending = set(product(range(3), range(budget + 1))) - values.keys()
    while pending:
        updates = {}
        for state, left in pending:
            children = {(table[state, body, e, ok, 0, g][-1], budget if ok else left - 1)
                        for e, ok, g in product(range(2), repeat=3) if ok or left}
            if children <= values.keys():
                updates[state, left] = 1 + max(values[c] for c in children)
        if not updates:
            raise ValueError("reachable nonrecovering cycle")
        values.update(updates)
        pending.difference_update(updates)
    return [[values[state, left] for left in range(budget + 1)] for state in range(3)]


def controls(table):
    def trace(old, events):
        path = []
        for body, available, invert in events:
            inputs = (old, body, 0, available, invert, 0)
            row = table[inputs]
            path.append([list(inputs), row])
            old = row[-1]
        return path

    return {"blind_loop": trace(0, [(0, 0, 0)]),
            "alternating_loop": trace(0, [(0, 1, 0), (1, 1, 0)]),
            "withdraw": trace(1, [(1, 1, 0)]),
            "masked_loop": trace(1, [(1, 1, 1)])}


def evidence(upstream, *, last=False):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    primitive, _, _, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    drops = rule_drops(primitive)
    peaks = diamonds(primitive.Net)
    rows = [transition(primitive.Net, macros, inputs, last) for inputs in INPUTS]
    table = {tuple(r["inputs"]): r["row"] for r in rows}
    bounds = [[recovery(table, b, k) for b in range(2)] for k in plan["budgets"]]
    return {"plan": plan, "sha256": sha256(raw).hexdigest(), "drops": drops, "diamonds": peaks,
            "transitions": rows, "recovery": bounds, "controls": controls(table)}


def audit(report):
    """Independent closed forms for the physical state law and recovery ranks."""
    rows = report["transitions"]
    check_replay([r["inputs"] for r in rows], [list(i) for i in INPUTS], "total input domain")
    for r in rows:
        old, body, offset, ok, flip, goal = r["inputs"]
        pair = 5 if old else (2 * offset + (offset ^ body) if ok else 4)
        model = old or (body + 1 if ok else 0)
        command = 1 + ((model - 1) ^ goal ^ flip) if model else 0
        outcome = 1 + ((command - 1) ^ body) if command else 0
        state = model if model == 1 + (body ^ flip) else 0
        check_replay(r["row"], [pair, model, command, outcome, state], "independent round")
    expected = []
    for k in report["plan"]["budgets"]:
        by_body = []
        for b in range(2):
            by_body.append([list(range(1, k + 2)),
                            [0 if b == 0 else k + 2] * (k + 1),
                            [0 if b == 1 else k + 2] * (k + 1)])
        expected.append(by_body)
    check_replay(report["recovery"], expected, "exact recovery times")


def verify(report, upstream):
    audit(report)
    check_replay(report, evidence(upstream, last=True), "native cycle closure")
    return len(INPUTS)
