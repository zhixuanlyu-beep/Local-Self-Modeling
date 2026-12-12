"""An IC-resident counter generates and retains single-coordinate proposals."""

from functools import partial
from hashlib import sha256

from .evidence import check_replay
from .formation_barriers import source_archive
from .framework_native import packet
from .framework_native_control import expose
from .framework_native_exploration_study import add_reference_ordinal
from .framework_native_noise_study import assert_terminal
from . import framework_reference as ref
from .joint_emergence import protocol
from .native_joint_emergence import (
    CANDIDATE, COUNT, SCORE, STATE, SURVEY, VALUE, Circuit, make_net, move, prewired, read_word, run_block,
)
from .native_joint_emergence_reference import terminal
from .native_validation import modules

STUDY = "native-autonomous-choice"
STARTED = "scan.started"


def registers(width):
    return tuple(f"scan.{i}" for i in range(width))


def conjunction(circuit, values):
    result = 1
    for value in values:
        result = circuit.both(result, value)
    return result


def begin_scan(net, macros, _proposal, *, width, cyclic=False):
    clock = registers(width)
    circuit = Circuit()
    frozen = VALUE[-1]
    exhausted = 0 if cyclic else conjunction(circuit, clock)
    advance = conjunction(circuit, (STARTED, circuit.invert(frozen), circuit.invert(exhausted)))
    following = circuit.add(clock, advance)
    gray_before = [circuit.xor(a, b) for a, b in zip(clock, (*clock[1:], 0))]
    gray_after = [circuit.xor(a, b) for a, b in zip(following, (*following[1:], 0))]
    toggles = [circuit.xor(a, b) for a, b in zip(gray_before, gray_after)]
    candidate = [circuit.xor(name, toggle) for name, toggle in zip(STATE, toggles)]
    candidate.extend(STATE[width:])
    outputs = dict(zip(CANDIDATE, candidate))
    outputs.update(zip(COUNT, [0] * SCORE))
    # At startup or exhaustion, evaluate the existing retained structure without an edit.
    outputs[SURVEY] = circuit.invert(advance)
    outputs.update((f"next.{name}", circuit.mux(frozen, digit, 0)) for name, digit in zip(clock, following))
    outputs[f"next.{STARTED}"] = 1
    outputs.update((f"next.{name}", name) for name in STATE)
    names = (*clock, STARTED, *STATE)
    # VALUE, including its highest bit, remains the committed score until finish.
    outputs[f"next.{VALUE[-1]}"] = VALUE[-1]
    names = (*names, VALUE[-1])
    circuit.lower(net, macros, outputs)
    move(net, macros, tuple(f"next.{name}" for name in names), names)


def source_specs(source):
    winner = source["profiles"]["standard"]["winners"][0]["structure"]
    start = winner // 16 * 16
    return [
        {"name": "formation-deploy-drift", "profile": "standard", "width": 4, "start": start,
         "body": [0] * 17 + [1] * 18},
        {"name": "blocked-exhaustion", "profile": "blocked", "width": 4, "start": start,
         "body": [0] * 16},
        {"name": "full-zero-prefix", "profile": "standard", "width": 18, "start": 0, "body": [0] * 8},
    ]


def physical_reference(profile, structure, inversion):
    wiring, table = divmod(structure, 16)
    result = []
    for context in ref.CONTEXTS:
        signal, _ = ref.course(profile, wiring, context)
        goal = context[-1]
        command = table // 2**(2 * signal + goal) % 2
        receipt = int((context[context[2]] + command + inversion) % 2 == goal)
        result.append([signal, command, receipt])
    return result


def audit_run(spec, rows):
    remaining = 2**spec["width"] - 1
    site, value, position = spec["start"], 0, 0
    check_replay(len(rows), len(spec["body"]), "all clock inputs replayed")
    for tick, (body, row) in enumerate(zip(spec["body"], rows)):
        frozen = value == 16
        advancing = tick > 0 and not frozen and position < remaining
        if advancing:
            position += 1
            # Consecutive reflected codes differ at the least significant set bit.
            site ^= position & -position
        elif frozen:
            position = 0
        trials = physical_reference(spec["profile"], site, body)
        value = sum(result[-1] for result in trials)
        actual = [row[key] for key in ("structure", "retained_score", "tested_score", "accepted",
                                       "clock", "trials")]
        check_replay(actual, [site, value, value, int(advancing), position, trials],
                     "native-generated edit and receipt transition")
    return site, value, position


def initialize(Net, macros, start, width, cursor=0):
    net = make_net(Net, macros, start)
    for index, label in enumerate((*registers(width), STARTED)):
        expose(net, macros, packet(net, macros, cursor >> index & 1), label)
    return net


def check_terminal(Net, net, width, structure, score, cursor):
    desired = terminal(Net, structure, score)
    for index, label in enumerate(registers(width)):
        add_reference_ordinal(desired, label, cursor // 2**index % 2, 2)
    add_reference_ordinal(desired, STARTED, 1, 2)
    assert_terminal(net, desired)


def execute(Net, macros, spec, order):
    width = spec["width"]
    net = initialize(Net, macros, spec["start"], width)
    rows = []
    starter = partial(begin_scan, width=width)
    for inversion in spec["body"]:
        row = run_block(net, macros, spec["profile"], (None, inversion), "scan", order, starter=starter)
        row["clock"] = read_word(net, registers(width))
        check_replay(row["terminal_cells"], 3 * (24 + width), "persistent graph size")
        rows.append(row)
    return rows, net


def coverage():
    visited = bytearray(2**18)
    digest = sha256()
    site = 0
    for index in range(len(visited)):
        if index:
            site ^= index & -index
        if visited[site] or site != index ^ (index // 2):
            raise ValueError("reflected counter did not cover every local structure")
        visited[site] = 1
        digest.update(site.to_bytes(3, "little"))
    return {"positions": sum(visited), "local_edges": len(visited) - 1, "ordering_sha256": digest.hexdigest()}


def evidence(upstream):
    report = protocol(STUDY)
    primitive, _, _, macros, fast = modules(upstream, report["plan"]["revision"],
                                             extra=("lafont_ic_macro_builder", "ic_fast_reducer"))
    source, report["joint_archive_sha256"] = source_archive()
    report["coverage"] = coverage()
    report["runs"] = []
    for spec in source_specs(source):
        orders = {}
        for order in ("fifo", "lifo"):
            rows, net = execute(fast.FastNet, macros, spec, order)
            check_terminal(primitive.Net, net, spec["width"], *audit_run(spec, rows))
            orders[order] = rows
        report["runs"].append({**spec, "orders": orders})
    winner = source["profiles"]["standard"]["winners"][0]["structure"]
    fixed = {"start": winner ^ 1, "rule": "scan", "body": [0, 0, 0, 1],
             "profile": "standard", "width": 4}
    clocked = {**fixed, "stream": [[None, inversion] for inversion in fixed["body"]]}
    orders = {}
    for order in ("fifo", "lifo"):
        row, net = prewired(fast.FastNet, macros, clocked, order, starter=partial(begin_scan, width=4),
                            initial=partial(initialize, width=4), extra=registers(4))
        check_terminal(primitive.Net, net, 4, *audit_run(fixed, row["rows"]))
        orders[order] = row
    report["prewired"] = {**protocol("native-autonomous-prewired"), **fixed, "orders": orders}
    return report


def verify(report, upstream):
    check_replay(report, evidence(upstream), STUDY)
    return sum(len(row["body"]) for row in report["runs"]) + len(report["prewired"]["body"])
