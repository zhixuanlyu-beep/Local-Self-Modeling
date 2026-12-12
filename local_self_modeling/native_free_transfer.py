"""Transfer selected two-cell controllers into a held-out native joint task."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from . import free_cells
from .evidence import check_replay
from .framework_native import packet
from .framework_native_control import expose, supply
from .framework_native_exploration_study import add_reference_ordinal, read_ordinal
from .framework_native_formation import replicate
from .framework_native_noise_study import assert_terminal, normalize
from .native_admission_explore import clone
from .native_goal_relation import BITS, XOR, gate, tap, unary
from .native_validation import modules
from .validation import read_json, read_validation

PLAN = Path(__file__).resolve().parents[1] / "experiments/native-free-transfer.json"


def table(net, macros, a, b, bits):
    return gate(net, macros, a, b, (bits[:2], bits[2:]))


def encode(Net, macros, genome, x, y, reverse):
    net = Net()
    for index, label in ((0, "high"), (6, "low")):
        left, right, *lut = genome[index:index + 6]
        inputs = (0, x, y, 0)
        value = table(net, macros, packet(net, macros, inputs[left]),
                      packet(net, macros, inputs[right]), lut)
        expose(net, macros, value, label)
    normalize(net, last=reverse)
    return net


def predict(net, macros, router, mask, reverse):
    def copies(name, flip):
        value = ("F", name)
        if flip:
            value = unary(net, macros, value, (1, 0))
        return replicate(net, macros, value, 2)

    hi = copies("high", mask & 2)
    lo = copies("low", mask & 1)
    outputs = [table(net, macros, hi[q], lo[q], router[2 * q::4]) for q in BITS]
    for name, value in zip(("a", "b"), outputs):
        expose(net, macros, value, name)
    normalize(net, last=reverse)


def deploy(net, macros, x, y, goal, reverse):
    # No path from the physical fixture back to the frozen command.
    parity = gate(net, macros, ("F", "a"), ("F", "b"), XOR)
    route = gate(net, macros, parity, net.boundary("goal"), XOR)
    issued = tap(net, macros, route, "command")
    output = unary(net, macros, issued, (x ^ y, 1 ^ x ^ y))
    expose(net, macros, output, "outcome")
    supply(net, macros, "goal", goal)
    normalize(net, last=reverse)


def read_pair(Net, net, labels):
    values = [read_ordinal(net, label, 2) for label in labels]
    expected = Net()
    for label, value in zip(labels, values):
        if value is None:
            raise ValueError("missing frozen interface")
        add_reference_ordinal(expected, label, value, 2)
    assert_terminal(net, expected)
    return values


def execute(Net, macros, source, reverse):
    rows = []
    for x, y in product(BITS, repeat=2):
        initial = encode(Net, macros, source["genome"], x, y, reverse)
        state = read_pair(Net, initial, ("high", "low"))
        for mask in range(4):
            frozen = clone(initial)
            predict(frozen, macros, source["audit"]["router"], mask, reverse)
            answers = read_pair(Net, frozen, ("a", "b"))
            outcomes = []
            for goal in BITS:
                branch = clone(frozen)
                deploy(branch, macros, x, y, goal, reverse)
                outcomes.append(read_pair(Net, branch, ("command", "outcome")))
            rows.append([state, answers, outcomes])
    return {"seed": source["seed"], "tasks": source["tasks"], "rows": rows}


def source_runs(plan):
    path = PLAN.parents[1] / plan["source"]
    source = read_validation(path)
    free_cells.verify(source)
    return sha256(path.read_bytes()).hexdigest(), [r for r in source["runs"] if not r["early"]]


def audit(report):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest, runs = source_runs(plan)
    expected = []
    for run in runs:
        _, router, states = free_cells.reference(run["genome"], False, run["tasks"])
        rows = []
        for x, y, mask in product(BITS, BITS, range(4)):
            state = states[4 * x + 2 * y]
            key = 4 * (state ^ mask)
            a, b = router[key], router[key + 2]
            outcomes = []
            for goal in BITS:
                route = int((a != b) != goal)
                outcomes.append([route, int(route != (x != y))])
            rows.append([list(divmod(state, 2)), [a, b], outcomes])
        expected.append({"seed": run["seed"], "tasks": run["tasks"], "rows": rows})
    check_replay(report, {"plan": plan, "sha256": sha256(raw).hexdigest(),
                          "source": digest, "runs": expected}, "native transfer")


def evidence(upstream, *, reverse=False):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest, runs = source_runs(plan)
    primitive, _, _, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    report = {"plan": plan, "sha256": sha256(raw).hexdigest(), "source": digest,
              "runs": [execute(primitive.Net, macros, run, reverse) for run in runs]}
    audit(report)
    return report


def verify(report, upstream):
    audit(report)
    check_replay(report, evidence(upstream, reverse=True), "native transfer replay")
    return len(report["runs"])
