"""Receipt-driven native goal selection, relation repair and frozen transfer."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from . import goal_relation, goal_relation_reference as ref
from .evidence import check_replay
from .framework_native import choose, packet
from .framework_native_control import expose
from .framework_native_exploration_study import add_reference_ordinal, read_ordinal
from .framework_native_formation import replicate
from .framework_native_noise import select_two
from .framework_native_noise_study import assert_terminal, diamonds, normalize
from .local_emergence import ranks
from .native_admission_explore import clone
from .native_bounded import erase
from .native_cycle_closure import rule_drops
from .native_validation import modules
from .validation import canonical_json, read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/native-goal-relation.json"
BITS = (0, 1)
FIELDS = ("goal", "acquired", "public", "last", "relation")
TAPS = ("chosen", "command", "success")
XOR = ((0, 1), (1, 0))
EQUAL = ((1, 0), (0, 1))
AND = ((0, 0), (0, 1))


def labels(lane):
    return [f"{lane}.{field}" for field in FIELDS]


def unary(net, macros, signal, values):
    rows = [packet(net, macros, v) for v in values]
    return choose(net, macros, signal, macros.build_menu(net, rows).principal)


def gate(net, macros, a, b, table):
    rows = [[packet(net, macros, v) for v in row] for row in table]
    return select_two(net, macros, a, b, rows)


def tap(net, macros, signal, label):
    live, audit = replicate(net, macros, signal, 2)
    expose(net, macros, audit, label)
    return live


def attach(net, macros, lane, fixture):
    """No host read of the state. Only the physical menu sees fixture bits."""
    ports = labels(lane)
    goal, acquired, public, last, relation = [("F", p) for p in ports]
    physical_goal, next_input = replicate(net, macros, tap(net, macros, goal, "chosen"), 2)
    live, retained = replicate(net, macros, public, 2)
    previous, old = replicate(net, macros, last, 2)
    predicted = gate(net, macros, previous, relation, XOR)
    action = gate(net, macros, live, predicted, AND)
    issue, used = replicate(net, macros, tap(net, macros, action, "command"), 2)

    # The controller receives only success, never the required command.
    physical = tuple(tuple(int(a == required) for a in BITS) for required in fixture)
    success = gate(net, macros, physical_goal, issue, physical)
    report, matched = replicate(net, macros, tap(net, macros, success, "success"), 2)
    observed = gate(net, macros, used, report, EQUAL)
    save, compare = replicate(net, macros, observed, 2)
    admissible = gate(net, macros, retained, matched, ((1, 1), (0, 1)))
    publish = gate(net, macros, acquired, admissible, AND)
    status, enable = replicate(net, macros, publish, 2)
    learned = gate(net, macros, old, compare, XOR)
    after = (unary(net, macros, next_input, (1, 0)), packet(net, macros, 1), status,
             save, gate(net, macros, learned, enable, AND))
    for label, value in zip(ports, after):
        expose(net, macros, value, label)


def compare_relations(net, macros):
    """A read-only query. Encode unknown, different, same as 0, 1, 2."""
    def borrow(lane, field):
        name = f"{lane}.{field}"
        use, keep = replicate(net, macros, ("F", name), 2)
        expose(net, macros, keep, name)
        return use

    ready = gate(net, macros, borrow(0, "public"), borrow(1, "public"), AND)
    equal = gate(net, macros, borrow(0, "relation"), borrow(1, "relation"), EQUAL)
    rows = [[packet(net, macros, value, 3) for value in row] for row in ((0, 0), (1, 2))]
    expose(net, macros, select_two(net, macros, ready, equal, rows), "transfer")


def encode(record, first=0):
    """Reference packet encoding, used for fixtures and terminal checks only."""
    pair, last = ref.MEMORY[record]
    if pair is None:
        return [first, 0, 0, 0, 0]
    public = None not in pair
    return [1 - last, 1, int(public), pair[last], int(public and pair[0] != pair[1])]


def initialize(Net, macros, records):
    net = Net()
    for lane, bits in enumerate(records):
        for label, bit in zip(labels(lane), bits):
            expose(net, macros, packet(net, macros, bit), label)
    return net


def check_graph(Net, net, records, taps=(), transfer=None):
    expected = Net()
    for lane, bits in enumerate(records):
        for label, bit in zip(labels(lane), bits):
            add_reference_ordinal(expected, label, bit, 2)
    for label, bit in zip(TAPS, taps):
        add_reference_ordinal(expected, label, bit, 2)
    if transfer is not None:
        add_reference_ordinal(expected, "transfer", transfer, 3)
    expected.check()
    assert_terminal(net, expected)


def advance(Net, macros, net, records, lane, fixture, reverse):
    attach(net, macros, lane, fixture)
    steps = len(normalize(net, last=reverse))
    observed = [read_ordinal(net, label, 2) for label in TAPS]
    old, initial = records[lane]
    goal = encode(old, initial)[0]
    action, ok, after = ref.next_step(fixture, old, goal)
    check_replay(observed, [goal, action, int(ok)], "native autonomous probe")
    bits = [read_ordinal(net, label, 2) for label in labels(lane)]
    actual, = [r for r in range(1, 13) if encode(r) == bits]
    check_replay(actual, after, "learned record")
    records[lane] = (actual, initial)
    check_graph(Net, net, [encode(*s) for s in records], observed)
    for name in TAPS:
        erase(net, macros, name)
    normalize(net, last=reverse)
    check_graph(Net, net, [encode(*s) for s in records])
    return [*observed, actual, steps]


def single_steps(Net, macros, reverse):
    rows = []
    for record, (_, last) in enumerate(ref.MEMORY):
        for first in BITS if last is None else (1 - last,):
            for fixture in product(BITS, repeat=2):
                net = initialize(Net, macros, [encode(record, first)])
                result = advance(Net, macros, net, [(record, first)], 0, fixture, reverse)
                rows.append([record, first, *fixture, *result])
    return rows


def transfer(Net, macros, body, reverse):
    fixtures = [ref.required(body, lane) for lane in BITS]
    records = [(0, 1), (0, 1)]
    net = initialize(Net, macros, [encode(*r) for r in records])
    for lane in (0, 1, 0):
        advance(Net, macros, net, records, lane, fixtures[lane], reverse)
    compare_relations(net, macros)
    normalize(net, last=reverse)
    early = read_ordinal(net, "transfer", 3)
    check_graph(Net, net, [encode(*s) for s in records], transfer=0)
    erase(net, macros, "transfer")
    normalize(net, last=reverse)
    advance(Net, macros, net, records, 1, fixtures[1], reverse)
    frozen = [encode(*s) for s in records]
    cases = []
    for flip in BITS:
        branch = clone(net)
        if flip:
            name = "0.relation"
            changed = unary(branch, macros, ("F", name), (1, 0))
            expose(branch, macros, changed, name)
        compare_relations(branch, macros)
        normalize(branch, last=reverse)
        answer = read_ordinal(branch, "transfer", 3)
        bits = [s.copy() for s in frozen]
        bits[0][-1] ^= flip
        same = (sum(fixtures[0]) % 2 == sum(fixtures[1]) % 2)
        check_graph(Net, branch, bits, transfer=1 + (int(same) ^ flip))
        erase(branch, macros, "transfer")
        normalize(branch, last=reverse)
        attach(branch, macros, 0, fixtures[0])
        normalize(branch, last=reverse)
        seen = [read_ordinal(branch, name, 2) for name in TAPS]
        check_replay(seen, [1, fixtures[0][1] ^ flip, 1 - flip], "frozen intervention")
        bits[0] = encode(3 + fixtures[0][1] if flip else ref.CODE[fixtures[0]][1])
        check_graph(Net, branch, bits, seen)
        cases.append([answer, *seen])
    return [body, early, *cases]


def trajectory(Net, macros, bodies, first, reverse):
    records = [(0, first), (0, first)]
    net = initialize(Net, macros, [encode(*s) for s in records])
    trace = []
    for t, body in enumerate(bodies):
        for pos in BITS:
            lane = (first + t + pos) % 2
            result = advance(Net, macros, net, records, lane, ref.required(body, lane), reverse)
            trace.append([body, lane, *result])
    return trace


def paired_ranks(rows):
    """Compose only the single-lane transitions actually measured in IC."""
    successors = {}
    for old, first, a, b, chosen, action, ok, after, _ in rows:
        check_replay(chosen, first, "selected goal")
        check_replay([action, ok, after], list(map(int, ref.next_step((a, b), old, first))),
                     "observed transition")
        successors.setdefault(((a, b), old), []).append(after)
    tables = []
    for body in range(16):
        required = [ref.required(body, lane) for lane in BITS]
        roots, edges = [], []
        for i, (a, b) in enumerate(product(range(13), repeat=2)):
            if a in ref.CODE[required[0]] and b in ref.CODE[required[1]]:
                roots.append(i)
                edges.append([])
            else:
                edges.append([13 * u + v for u, v in product(successors[required[0], a],
                                                             successors[required[1], b])])
        tables.append(ranks(edges, roots, universal=True))
    return tables


def audit(report):
    reference = goal_relation.evidence()
    ref.verify(reference)
    check_replay(report["source"], reference["sha256"], "source protocol")
    domain = [[r, g, a, b] for r, (_, last) in enumerate(ref.MEMORY)
              for g, a, b in product(BITS, repeat=3) if g != last]
    check_replay([row[:4] for row in report["rows"]], domain, "lane domain")
    check_replay(report["ranks"], paired_ranks(report["rows"]), "native product")
    check_replay(report["ranks"], reference["ranks"], "all recovery times")
    expected = [[[b, lane, g, a, int(ok), after] for b, lane, _, g, a, ok, after in trace]
                for trace in reference["traces"]]
    check_replay([[row[:-1] for row in trace] for trace in report["traces"]], expected, "trace")
    mixed = [[b, g, a, bool(ok), after] for b, lane, g, a, ok, after, _ in report["mixed"] if lane == 0]
    check_replay(mixed, reference["mixed_history"], "mixed-history witness")
    expected = []
    for b, frozen in enumerate(reference["frozen"]):
        same = int(frozen["same_response_to_goal_change"])
        action = b >> 2 & 1
        expected.append([b, 0, [1 + same, 1, action, 1], [2 - same, 1, 1 - action, 0]])
    check_replay(report["transfer"], expected, "matched internal transfer")


def evidence(upstream, *, reverse=False):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    primitive, _, _, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    Net = primitive.Net
    source = ref.PLAN.read_bytes()
    fixture = read_json(source)
    bodies = [b for b in fixture["trajectory"] for _ in range(fixture["pairs_per_body"])]
    report = {"plan": plan, "sha256": sha256(raw).hexdigest(), "source": sha256(source).hexdigest(),
            "drops": rule_drops(primitive), "diamonds": diamonds(Net),
            "rows": single_steps(Net, macros, reverse),
            "traces": [trajectory(Net, macros, bodies, first, reverse) for first in BITS],
            "mixed": trajectory(Net, macros, [0, 15, 15, 15], 0, reverse),
            "transfer": [transfer(Net, macros, b, reverse) for b in range(16)]}
    report["ranks"] = paired_ranks(report["rows"])
    audit(report)
    return report


def verify(report, upstream):
    audit(report)
    check_replay(report, evidence(upstream, reverse=True), "native goal relation")
    return len(report["rows"])
