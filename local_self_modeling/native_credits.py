"""Local admission by two through wires and one native gamma pair per receipt."""

from collections import deque
from hashlib import sha256
from pathlib import Path

from . import native_bounded as work
from . import native_cycle_closure as closure
from .evidence import check_replay
from .native_admission_explore import clone
from .native_cycle import reference
from .native_validation import modules
from .validation import canonical_json, read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/native-credits.json"
REFUNDS = work.CHARGE // 2
LEAVES = REFUNDS + 1


def bank(Net, *, boot=False):
    """Both chains are straightened by the crossed auxiliaries of gamma-gamma."""
    net = Net()
    ends = [net.boundary("in0"), net.boundary("in1")]
    for i in range(0 if boot else LEAVES):
        a, b = net.cell("g"), net.cell("g")
        net.link(net.boundary(f"a{i}"), (a, 0))
        net.link(net.boundary(f"b{i}"), (b, 0))
        net.link(ends[0], (a, 1))
        net.link(ends[1], (a, 2))
        ends = [(b, 2), (b, 1)]
    for k, end in enumerate(ends):
        net.link(end, net.boundary(f"out{k}"))
    net.check()
    return net


def granted(net):
    return all(net.adj["F", f"in{k}"] == ("F", f"out{k}") for k in (0, 1))


def receive(net, macros, i):
    """The external adapter closes a single port pair. Only IC reduction passes it."""
    a, b = ("F", f"a{i}"), ("F", f"b{i}")
    if a not in net.free or b not in net.free:
        raise ValueError("missing or duplicate permit input")
    x, y = net.adj[a][0], net.adj[b][0]
    macros.macro_connect(net, a, b)
    if granted(net):
        raise ValueError("grant without primitive interaction")
    net.reduce(x, y)


def omissions(Net, macros):
    """Share partial reductions while leaving every possible singleton gap."""
    def visit(net, lo, hi):
        if hi - lo == 1:
            check_replay(granted(net), False, "withheld permit input")
            check_replay(len(net.nodes), 2, "one remaining pair")
            receive(net, macros, lo)
            check_replay(granted(net), True, "restored permit")
            work.assert_terminal(net, bank(Net, boot=True))
            return [lo]
        mid = (lo + hi) // 2
        left, right = clone(net), clone(net)
        for i in range(lo, mid):
            receive(right, macros, i)
        for i in range(mid, hi):
            receive(left, macros, i)
        return visit(left, lo, mid) + visit(right, mid, hi)

    return visit(bank(Net), 0, LEAVES)


class Permits:
    """FIFO is only a demultiplexer. Admission reads the two output wires."""
    def __init__(self, Net, macros, width, observe):
        self.Net, self.macros, self.width = Net, macros, width
        self.banks = [bank(Net, boot=True) for _ in range(width)]
        self.pending = deque()
        self.observe = observe

    def ready(self, slot):
        return granted(self.banks[slot])

    def consume(self, slot):
        check_replay(self.ready(slot), True, "consumed closed permit")
        self.observe("grant", slot)
        self.banks[slot] = bank(self.Net)
        self.pending.extend((slot, i) for i in range(REFUNDS))

    def delivered(self, slot):
        receive(self.banks[slot], self.macros, REFUNDS)
        self.observe("delivery", self.ready(slot))

    def release(self):
        if not self.pending:
            raise ValueError("unmatched work release")
        slot, i = self.pending.popleft()
        before = self.ready(slot)
        receive(self.banks[slot], self.macros, i)
        self.observe("return", [slot, i, before, self.ready(slot)])

    def audit(self, used):
        check_replay(used, work.STATE + 2 * len(self.pending), "independent reservation audit")


def execute(Net, macros, events, width, order):
    checkpoints, delayed = [], []
    returned = deliveries = 0
    wait = False

    def observe(kind, value):
        nonlocal returned, deliveries, wait
        if kind == "grant":
            checkpoints.append([value, returned, deliveries])
        elif kind == "delivery":
            deliveries += 1
            wait |= not value
        else:
            returned += 1
            if value[1] == REFUNDS - 1:
                delayed.append(value)

    permits = Permits(Net, macros, width, observe)
    trace = {"row": [], "model": [], "admit": []}
    steps = 0

    def emit(kind, value):
        nonlocal steps
        if kind == "step":
            steps += 1
        else:
            trace[kind].append(value)

    state, peak = work.stream(Net, macros, events, work.STATE + width * work.CHARGE,
                              order, emit, permits=permits)
    serial = list(reference(events))
    check_replay(trace["row"], [r[:4] for r in serial], "serial action history")
    check_replay(trace["model"], [r[1] for r in serial], "late prediction")
    check_replay(state, serial[-1][-1], "final persistent record")
    for net in permits.banks:
        work.assert_terminal(net, bank(Net, boot=True))
    return {**trace, "width": width, "order": order, "events": events, "state": state,
            "work_peak": peak, "work_steps": steps, "grants": checkpoints,
            "returns": returned, "deliveries": deliveries,
            "wait_after_delivery": wait, "final_inputs": delayed}


def evidence(upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    base = closure.evidence(upstream)
    closure.audit(base)
    check_replay(base["plan"]["revision"], plan["revision"], "fixed upstream")
    primitive, _, _, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    Net = primitive.Net
    work.check_costs(Net, macros)
    gaps = omissions(Net, macros)
    runs = []
    for invert in (0, 1):
        events = [r.copy() for r in plan["events"]]
        events[plan["intervention_round"]][3] = invert
        for width in plan["banks"]:
            for order in plan["orders"]:
                runs.append(execute(Net, macros, events, width, order))
    report = {"plan": plan, "sha256": sha256(raw).hexdigest(),
              "closure_sha256": sha256(canonical_json(base)).hexdigest(),
              "gaps": gaps, "runs": runs, "faults": faults(Net, macros)}
    audit(report)
    return report


def faults(Net, macros):
    permits = Permits(Net, macros, 1, lambda *_: None)
    permits.consume(0)
    permits.delivered(0)
    for _ in range(REFUNDS - 1):
        permits.release()
    before = permits.ready(0)
    # A forged extra release is indistinguishable from the same physical input.
    permits.release()
    return {"real_releases": REFUNDS - 1, "before": before, "after_spurious": permits.ready(0),
            "reservation_excess": work.CHARGE - 2 * (REFUNDS - 1)}


def audit(report):
    check_replay(report["gaps"], list(range(309)), "all single omissions")
    check_replay(report["faults"], {"real_releases": 307, "before": False,
                 "after_spurious": True, "reservation_excess": 2}, "false return witness")
    check_replay([[r["width"], r["order"]] for r in report["runs"]],
                 [[b, o] for b in (1, 2) for o in ("first", "last")] * 2, "matrix")
    for run in report["runs"]:
        width, n = run["width"], len(run["events"])
        check_replay(run["wait_after_delivery"], True, "wait for cleanup")
        check_replay(len(run["final_inputs"]), n, "final refund observations")
        for j, item in enumerate(run["final_inputs"]):
            check_replay(item[:3], [j % width, 307, False], "grant before last refund")
            if width == 1:
                check_replay(item[3], True, "resume after last refund")
        for key in ("grants", "admit", "row", "model"):
            check_replay(len(run[key]), n, "complete stream")
        state = 0
        for i, event in enumerate(run["events"]):
            slot, releases, deliveries = run["grants"][i]
            check_replay(slot, i % width, "ticket order")
            check_replay(run["admit"][i][0], slot, "admission")
            # At admission each earlier undelivered ticket still owes four
            # erasers, and possibly three cells for a goal not supplied yet.
            outstanding = i - deliveries
            reserve = 5 + 616 * i - 2 * releases - run["admit"][i][1]
            if reserve not in (4 * outstanding + 3 * g for g in range(outstanding + 1)):
                raise ValueError("refund ledger disagrees with pre-admission graph")
            needed = max(0, i + 1 - width)
            if not (needed * 308 <= releases <= i * 308 and needed <= deliveries <= i):
                raise ValueError("unauthorized reuse")
            row = closure.physical((state, *event))
            check_replay(run["row"][i], row[:4], "physical row")
            check_replay(run["model"][i], row[1], "prediction")
            state = row[-1]
        check_replay(run["state"], state, "terminal state")
        check_replay(run["work_steps"], n * 586, "work steps")
        check_replay(run["returns"], n * 308, "reclaimed pairs")
        check_replay(run["deliveries"], n, "delivered reports")
        if run["work_peak"] > 7 + 616 * width:
            raise ValueError("work pool overflow")


def verify(report, upstream):
    audit(report)
    check_replay(report, evidence(upstream), "native local admission")
    return len(report["runs"])
