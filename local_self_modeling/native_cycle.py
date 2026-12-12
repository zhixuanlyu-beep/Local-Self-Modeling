"""A persistent model packet drives probe requests, commands and invalidation."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from .evidence import check_replay
from .framework_native import choose, packet
from .framework_native_control import expose, supply
from .framework_native_exploration_study import add_reference_ordinal, read_ordinal
from .framework_native_formation import replicate
from .framework_native_noise import select_two
from .framework_native_noise_study import assert_terminal, normalize
from .native_validation import modules
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/native-cycle.json"
UNKNOWN, ABSENT, SKIPPED = 0, 4, 5


def attach(net, macros, t, body, offset, available, invert, *, goal_port="goal"):
    """Extend the same net by one round. Only physical menus see the fixture."""
    def table(signal, values, arity):
        rows = [packet(net, macros, value, arity) for value in values]
        return choose(net, macros, signal, macros.build_menu(net, rows).principal)

    def joint(first, second, rows, arity):
        menu = [[packet(net, macros, value, arity) for value in row] for row in rows]
        return select_two(net, macros, first, second, menu)

    def tap(signal, name, arity=3):
        live, audit = replicate(net, macros, signal, 2, arity)
        expose(net, macros, audit, f"{t}.{name}")
        return live

    old, retained = replicate(net, macros, ("F", "state"), 2, 3)
    request = table(old, [1, 0, 0], 2)
    # Probe reference and mixed channels under a common offset.
    physical = 2 * offset + (offset ^ body) if available else ABSENT
    pair = tap(table(request, [SKIPPED, physical], 6), "pair", 6)
    decoded = [1, 2, 2, 1, UNKNOWN]
    model = tap(joint(retained, pair, [decoded + [m] for m in range(3)], 3), "model")
    saved, acting = replicate(net, macros, model, 2, 3)
    goal, expected = replicate(net, macros, net.boundary(goal_port), 2)
    routes = [[0, 0]] + [[1 + (bit ^ g ^ invert) for g in range(2)] for bit in range(2)]
    command = tap(joint(acting, goal, routes, 3), "command")
    outcome = tap(table(command, [0, 1 + body, 2 - body], 3), "outcome")
    matches = joint(expected, outcome, [[0, 1, 0], [0, 0, 1]], 2)
    after = joint(saved, matches, [[0, m] for m in range(3)], 3)
    expose(net, macros, after, "state")


def reference(events):
    estimate = None
    for body, offset, available, invert, goal in events:
        pair = SKIPPED
        if estimate is None:
            pair = ABSENT
            if available:
                second = int(offset != body)
                pair = 2 * offset + second
                estimate = int(offset != second)
        model = 0 if estimate is None else 1 + estimate
        command = outcome = 0
        if model:
            command = 1 + int((estimate != goal) != invert)
            outcome = 1 + int(command - 1 != body)
            if outcome != goal + 1:
                estimate = None
        yield [pair, model, command, outcome, 0 if estimate is None else estimate + 1]


def execute(Net, macros, events, last):
    net = Net()
    expose(net, macros, packet(net, macros, UNKNOWN, 3), "state")
    desired = Net()
    steps, rows = [], []
    for t, (body, offset, available, invert, goal) in enumerate(events):
        attach(net, macros, t, body, offset, available, invert)
        before = len(normalize(net, last=last))
        model = read_ordinal(net, f"{t}.model", 3)
        if model is None:
            raise ValueError("missing pre-goal model")
        check_replay(read_ordinal(net, f"{t}.command", 3), None, "late command")
        supply(net, macros, "goal", goal)
        steps.append([before, len(normalize(net, last=last))])
        row = []
        for name, size in (("pair", 6), ("model", 3), ("command", 3), ("outcome", 3)):
            label = f"{t}.{name}"
            seen = read_ordinal(net, label, size)
            if seen is None:
                raise ValueError("missing native receipt")
            row.append(seen)
            add_reference_ordinal(desired, label, seen, size)
        check_replay(row[1], model, "frozen estimate")
        rows.append(row + [read_ordinal(net, "state", 3)])
    check_replay(rows, list(reference(events)), "physical replay")
    add_reference_ordinal(desired, "state", rows[-1][-1], 3)
    assert_terminal(net, desired)
    return {"rows": rows, "steps": steps}


def evidence(upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    primitive, _, _, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    runs = []
    for b, e, g, flip in product(range(2), repeat=4):
        events = [[b ^ (t >= 2), e, t != 3, bool(flip and t == 1), g ^ (t % 2)]
                  for t in range(plan["rounds"])]
        runs.append({"events": events, **{order: execute(primitive.Net, macros, events, order == "last")
                                          for order in plan["orders"]}})
    return {"plan": plan, "sha256": sha256(raw).hexdigest(), "runs": runs}


def verify(report, upstream):
    check_replay(report, evidence(upstream), "native cycle")
    return len(report["runs"])
