"""Reclaim isolated audit packets with native erasers under bounded admission."""

from collections import deque
from hashlib import sha256
from pathlib import Path

from . import native_cycle_closure as closure
from .evidence import check_replay
from .framework_native_control import supply
from .framework_native_exploration_study import add_reference_ordinal, read_ordinal
from .framework_native_noise_study import assert_terminal, normalize
from .native_cycle import reference
from .native_overlap import OUTPUTS, append, start
from .native_validation import modules
from .validation import canonical_json, read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/native-bounded.json"
STATE, MODULE, GOAL, ERASERS = 5, 609, 3, len(OUTPUTS)
CHARGE = MODULE + GOAL + ERASERS
SLOTS = 2


def pooled_type(Net, capacity):
    """Keep upstream rewriting intact. Its RHS is allocated before deleting the LHS."""
    class Pool(Net):
        def __init__(self):
            super().__init__()
            self.spare = list(range(capacity + 2))
            self.peak = 0

        def cell(self, kind):
            if not self.spare:
                raise ValueError("cell pool exhausted")
            self.next = self.spare.pop()
            name = super().cell(kind)
            self.peak = max(self.peak, len(self.nodes))
            return name

        def reduce(self, a, b):
            super().reduce(a, b)
            self.spare.extend((int(a[1:]), int(b[1:])))

    return Pool


def erase(net, macros, label):
    macros.macro_connect(net, ("F", label), (net.cell("e"), 0))


def charge(net, queue):
    return len(net.nodes) + sum(ERASERS + (GOAL if goal is not None else 0)
                                for _, goal in queue)


def stream(Net, macros, events, capacity, order, emit, *, permits=None):
    """Only the caller retains the input fixture and the emitted history."""
    if capacity < STATE + CHARGE:
        raise ValueError("insufficient capacity for one reservation")
    if order not in ("first", "last"):
        raise ValueError("invalid order")
    net = start(pooled_type(Net, capacity), macros)
    source = iter(events)
    queue = deque()
    slot = 0
    finished = False

    def ready():
        if permits is not None:
            return permits.ready(slot)
        return len(queue) < SLOTS and charge(net, queue) + CHARGE <= capacity

    while True:
        while queue and queue[0][1] is None:
            ticket = queue[0][0]
            row = [read_ordinal(net, f"{ticket}.{name}", size) for name, size in OUTPUTS]
            if None in row:
                break
            emit("row", row)
            for name, _ in OUTPUTS:
                erase(net, macros, f"{ticket}.{name}")
            queue.popleft()
            if permits is not None:
                permits.delivered(ticket)

        while not finished and ready():
            event = next(source, None)
            if event is None:
                finished = True
                break
            if permits is not None:
                permits.consume(slot)
            initial = len(net.nodes)
            append(net, macros, slot, event)
            check_replay(len(net.nodes) - initial, MODULE, "module cost")
            queue.append((slot, event[-1]))
            emit("admit", [slot, initial])
            slot = (slot + 1) % (SLOTS if permits is None else permits.width)

        for i, (ticket, goal) in enumerate(queue):
            if goal is None:
                continue
            if read_ordinal(net, f"{ticket}.command", 3) in (1, 2):
                raise ValueError("premature physical command")
            model = read_ordinal(net, f"{ticket}.model", 3)
            if model is None:
                break
            emit("model", model)
            supply(net, macros, f"{ticket}.goal", goal)
            queue[i] = (ticket, None)

        used = charge(net, queue)
        if used > capacity:
            raise ValueError("reserved cells exceed capacity")
        choices = net.active()
        if not choices:
            if queue or not finished:
                raise ValueError("bounded stream stopped before completion")
            break
        emit("step", [len(net.nodes), used, len(queue)])
        pair = choices[0 if order == "first" else -1]
        if permits is not None:
            same = net.nodes[pair[0]] == net.nodes[pair[1]]
        net.reduce(*pair)
        if permits is not None:
            if same:
                permits.release()
            permits.audit(charge(net, queue))

    state = read_ordinal(net, "state", 3)
    if state is None:
        raise ValueError("lost persistent state")
    expected = Net()
    add_reference_ordinal(expected, "state", state, 3)
    assert_terminal(net, expected)
    check_replay(len(net.spare) + len(net.nodes), capacity + 2, "pool accounting")
    return state, net.peak


def observe(Net, macros, events, capacity, order):
    trace = {"row": [], "model": [], "admit": []}
    peaks = [0, 0, 0]
    steps = 0

    def emit(kind, value):
        nonlocal steps
        if kind == "step":
            steps += 1
            peaks[:] = map(max, peaks, value)
        else:
            trace[kind].append(value)

    state, peak = stream(Net, macros, events, capacity, order, emit)
    expected = list(reference(events))
    check_replay(trace["row"], [r[:4] for r in expected], "serial receipts")
    check_replay(trace["model"], [r[1] for r in expected], "pre-goal predictions")
    check_replay(state, expected[-1][-1], "final model")
    return {**trace, "state": state, "peaks": peaks, "physical_peak": peak,
            "steps": steps, "capacity": capacity, "order": order}


def controls(Net, macros, rounds):
    packets = []
    for size in (3, 6):
        for value in range(size):
            net = Net()
            add_reference_ordinal(net, "audit", value, size)
            erase(net, macros, "audit")
            count = len(normalize(net))
            assert_terminal(net, Net())
            packets.append([size, value, count])
    # Hold detached audit work out of the schedule. Only advance the next
    # state thread. With no admission bound this can be repeated indefinitely.
    growth = []
    event = (0, 0, 1, 0, 0)
    for delayed in (False, True):
        net = start(Net, macros)
        sizes = []
        held = set()
        for t in range(rounds):
            append(net, macros, t, event)
            for phase in range(2):
                while True:
                    pair = next((p for p in net.active() if held.isdisjoint(p)), None)
                    if pair is None:
                        break
                    net.reduce(*pair)
                if not phase:
                    supply(net, macros, f"{t}.goal", 0)
            row = [read_ordinal(net, f"{t}.{name}", size) for name, size in OUTPUTS]
            check_replay(row, [5 if t else 0, 1, 1, 1], "constant-body control")
            if delayed:
                for name, _ in OUTPUTS:
                    erase(net, macros, f"{t}.{name}")
                held.update(cell for pair in net.active() for cell in pair)
            sizes.append(len(net.nodes))
        growth.append(sizes)
    try:
        stream(Net, macros, (event,), STATE + CHARGE - 1, "first", None)
    except ValueError as exc:
        check_replay(str(exc), "insufficient capacity for one reservation", "insufficient budget")
    else:
        raise ValueError("undersized admission unexpectedly succeeded")
    return {"erasure": packets, "retained": growth[0], "delayed": growth[1],
            "rejected_capacity": STATE + CHARGE - 1}


def check_costs(Net, macros):
    """Measure every module and late input, including the empty record."""
    for old, body, offset, available, invert, goal in closure.INPUTS:
        net = Net()
        add_reference_ordinal(net, "state", old, 3)
        check_replay(len(net.nodes), STATE, "record size")
        append(net, macros, 0, (body, offset, available, invert, goal))
        check_replay(len(net.nodes), STATE + MODULE, "fixed module size")
        supply(net, macros, "0.goal", goal)
        check_replay(len(net.nodes), STATE + MODULE + GOAL, "fixed goal size")
        check_replay(set(net.nodes.values()) <= {"g", "e"}, True, "nonexpanding rules")


def evidence(upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    base = closure.evidence(upstream)
    closure.audit(base)
    check_replay(base["plan"]["revision"], plan["revision"], "same primitive rules")
    primitive, _, _, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    check_costs(primitive.Net, macros)
    runs = []
    for invert in (0, 1):
        events = [row.copy() for row in plan["events"] * plan["repeats"]]
        events[plan["intervention_round"]][3] = invert
        for capacity in plan["capacities"]:
            for order in plan["orders"]:
                runs.append({"events": events, **observe(primitive.Net, macros, events, capacity, order)})
    report = {"plan": plan, "sha256": sha256(raw).hexdigest(), "runs": runs,
              "closure_sha256": sha256(canonical_json(base)).hexdigest(),
              "controls": controls(primitive.Net, macros, len(events))}
    audit(report)
    return report


def audit(report):
    plan = report["plan"]
    count = len(plan["events"]) * plan["repeats"]
    check_replay(report["controls"], {
        "erasure": [[n, v, 2 * n] for n in (3, 6) for v in range(n)],
        "retained": [5 + 26 * t for t in range(1, count + 1)],
        "delayed": [5 + 30 * t for t in range(1, count + 1)],
        "rejected_capacity": 620,
    }, "independent growth laws")
    check_replay(len(report["runs"]), 2 * len(plan["orders"]) * len(plan["capacities"]), "matrix")
    for run in report["runs"]:
        n = len(run["events"])
        check_replay(n, count, "round count")
        for key in ("admit", "row", "model"):
            check_replay(len(run[key]), n, "complete history")
        check_replay(run["steps"], n * (556 + 30), "total work")
        live, reserved, depth = run["peaks"]
        if not (live <= reserved <= run["capacity"] and live <= run["physical_peak"] <= live + 2
                and 1 <= depth <= 2):
            raise ValueError("invalid resource peaks")
        state = 0
        for i, event in enumerate(run["events"]):
            row = closure.physical((state, *event))
            check_replay(run["row"][i], row[:4], "physical row")
            check_replay(run["model"][i], row[1], "prediction")
            check_replay(run["admit"][i][0], i % 2, "slot reuse")
            state = row[-1]
        check_replay(run["state"], state, "recovered state")


def verify(report, upstream):
    audit(report)
    check_replay(report, evidence(upstream), "bounded IC")
    return len(report["runs"])
