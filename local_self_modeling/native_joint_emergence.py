"""Literal gamma/epsilon circuits for joint formation from native action receipts."""

from collections import Counter
from itertools import product

from .evidence import EvidenceError, check_replay
from .formation_barriers import source_archive
from .framework import CONTEXTS
from .framework_native import choose, packet
from .framework_native_control import expose, supply
from .framework_native_exploration_study import read_ordinal
from .framework_native_formation import replicate
from .framework_native_noise_study import assert_terminal
from .joint_emergence import EDITS, protocol
from .native_bounded import erase
from .native_validation import modules

WORD = 18
SCORE = 5
STATE = tuple(f"state.{i}" for i in range(WORD))
VALUE = tuple(f"score.{i}" for i in range(SCORE))
CANDIDATE = tuple(f"candidate.{i}" for i in range(WORD))
COUNT = tuple(f"count.{i}" for i in range(SCORE))
ORDINAL = tuple(f"proposal.{i}" for i in range(SCORE))
TAPS = ("signal", "command", "receipt")
SURVEY = "survey"


def bits(value, width):
    return tuple(value >> index & 1 for index in range(width))


class Circuit:
    """Compile a finite Boolean DAG into packet menus and finite native copy trees."""

    def __init__(self):
        self.gates = {}

    def mux(self, select, low, high):
        if select in (0, 1):
            return (low, high)[select]
        if low == high:
            return low
        if (low, high) == (0, 1):
            return select
        name = len(self.gates) + 2
        self.gates[name] = select, low, high
        return name

    def lookup(self, word, selects):
        result = list(word)
        for select in selects:
            result = [self.mux(select, a, b) for a, b in zip(result[::2], result[1::2])]
        final, = result
        return final

    def invert(self, value):
        return self.mux(value, 1, 0)

    def both(self, a, b):
        return self.mux(a, 0, b)

    def either(self, a, b):
        return self.mux(a, b, 1)

    def xor(self, a, b):
        return self.mux(a, b, self.invert(b))

    def add(self, word, increment):
        after = []
        for digit in word:
            after.append(self.xor(digit, increment))
            increment = self.both(increment, digit)
        return after

    def compare(self, left, right, ties):
        outcome = ties
        for a, b in zip(left, right):
            outcome = self.mux(a, self.mux(b, outcome, 0), self.mux(b, 1, outcome))
        return outcome

    def lower(self, net, macros, outputs):
        used = Counter(outputs.values())
        for node, args in reversed(self.gates.items()):
            if used[node]:
                used.update(args)
        ready = {}

        def fanout(ref, port):
            count = used[ref]
            ready[ref] = iter(replicate(net, macros, port, count) if count > 1 else (port,))

        def take(ref):
            if ref in (0, 1):
                return packet(net, macros, ref)
            if ref not in ready:
                endpoint = ('F', ref)
                fanout(ref, endpoint if endpoint in net.adj else net.boundary(ref))
            return next(ready[ref])

        for name, (select, low, high) in self.gates.items():
            if used[name]:
                root = net.cell("g")
                macros.macro_connect(net, take(low), (root, 1))
                macros.macro_connect(net, take(high), (root, 2))
                fanout(name, choose(net, macros, take(select), (root, 0)))
        for name, ref in outputs.items():
            expose(net, macros, take(ref), name)


def move(net, macros, source, target):
    for before, after in zip(source, target):
        expose(net, macros, ("F", before), after)


def begin(net, macros, proposal):
    if proposal is not None and (type(proposal) is not int or not 0 <= proposal < len(EDITS)):
        raise ValueError("invalid native joint proposal ordinal")
    circuit = Circuit()
    for port, digit in zip(ORDINAL, bits(len(EDITS) if proposal is None else proposal, SCORE)):
        net.boundary(port)
        supply(net, macros, port, digit)
    enabled = circuit.invert(VALUE[-1])
    proposed = []
    for index, digit in enumerate(STATE):
        choices = [mask >> index & 1 for mask in EDITS] + [0] * (2**SCORE - len(EDITS))
        mask = circuit.lookup(choices, ORDINAL)
        proposed.append(circuit.xor(digit, circuit.both(enabled, mask)))
    outputs = dict(zip(CANDIDATE, proposed))
    outputs.update(zip(COUNT, [0] * SCORE))
    outputs[SURVEY] = circuit.lookup([int(code == len(EDITS)) for code in range(2**SCORE)], ORDINAL)
    outputs.update(("keep." + name, name) for name in (*STATE, VALUE[-1]))
    circuit.lower(net, macros, outputs)
    move(net, macros, tuple("keep." + name for name in (*STATE, VALUE[-1])), (*STATE, VALUE[-1]))


def fixture(profile, first, second):
    return [(effect if profile == "standard" else 0, 1, phase,
             1 - effect if profile == "repaired" else 0) for phase, effect in enumerate((first, second))]


def trial(net, macros, profile, context, invert, prefix="", *, physical_ports=None):
    first, second, actuator, _ = context
    if physical_ports is None:
        pulses = fixture(profile, first, second)
        private_effect = context[actuator] ^ invert
    else:
        pulses, actuator, private_effect = physical_ports
    circuit = Circuit()
    selected = [circuit.lookup(pulse, CANDIDATE[16:18]) for pulse in pulses]
    memory = (0, 0)
    for sample in selected:
        data = (0, sample, *memory)
        memory = tuple(circuit.lookup(data, CANDIDATE[shift:shift + 2]) for shift in (14, 12))
    signal = circuit.lookup(CANDIDATE[4:12], (actuator, memory[1], memory[0]))
    goal = prefix + "goal"
    route = circuit.lookup(CANDIDATE[:4], (goal, signal))
    receipt = circuit.invert(circuit.xor(circuit.xor(route, private_effect), goal))
    outputs = dict(zip(("new." + label for label in COUNT), circuit.add(COUNT, receipt)))
    outputs.update(zip((prefix + tap for tap in TAPS), (signal, route, receipt)))
    outputs.update(("keep." + label, label) for label in CANDIDATE)
    circuit.lower(net, macros, outputs)
    move(net, macros, tuple("keep." + label for label in CANDIDATE), CANDIDATE)
    move(net, macros, tuple("new." + label for label in COUNT), COUNT)


def finish(net, macros, ties, prefix="", *, admit_all=False):
    circuit = Circuit()
    assessed_retained = circuit.either(VALUE[-1], SURVEY)
    opened = circuit.invert(assessed_retained)
    passes = 1 if admit_all else circuit.compare(COUNT, VALUE, int(ties))
    accept = circuit.both(opened, passes)
    after = {f"new.{label}": circuit.mux(accept, label, child)
             for label, child in zip(STATE, CANDIDATE)}
    for label, child in zip(VALUE, COUNT):
        after[f"new.{label}"] = circuit.mux(assessed_retained, circuit.mux(accept, label, child), child)
    after[prefix + "accepted"] = accept
    after.update((prefix + "tested." + name, name) for name in COUNT)
    circuit.lower(net, macros, after)
    names = (*STATE, *VALUE)
    move(net, macros, tuple("new." + label for label in names), names)


def reduce(net, order):
    # Gamma/epsilon rules strictly decrease 2 * gamma + epsilon; cell count never grows.
    built = len(net.nodes)
    if set(net.nodes.values()) - {"g", "e"}:
        raise EvidenceError("joint graph left the terminating gamma/epsilon fragment")
    if order == "fifo":
        result = net.normalize(limit=2 * built)
        if not result.terminal:
            raise EvidenceError("joint native stage did not terminate")
        return result.steps, built
    steps = 0
    while net.active():
        pair = next(reversed(net._active_pairs)) if order == "lifo" else net.active()[-1]
        net.reduce(*pair)
        steps += 1
        if steps > 2 * built:
            raise EvidenceError("joint native stage did not decrease the cell count")
    net.final_check()
    return steps, built


def observed(net, label):
    if ("F", label) not in net.adj:
        return None
    return read_ordinal(net, label, 2)


def read_word(net, names):
    result = [observed(net, name) for name in names]
    if None in result:
        raise EvidenceError("joint native packet did not settle")
    return sum(bit << index for index, bit in enumerate(result))


def run_block(net, macros, profile, scenario, rule, order, *, starter=begin):
    proposal, invert = scenario
    steps, peak = 0, 0

    def settle():
        nonlocal steps, peak
        count, size = reduce(net, order)
        steps += count
        peak = max(peak, size)

    starter(net, macros, proposal)
    settle()
    trials = []
    for context in CONTEXTS:
        trial(net, macros, profile, context, invert)
        settle()
        signal = observed(net, "signal")
        if signal is None or any(observed(net, name) is not None for name in ("command", "receipt")):
            raise EvidenceError("native command or receipt escaped the late-goal gate")
        supply(net, macros, "goal", context[-1])
        settle()
        measurements = [signal, observed(net, "command"), observed(net, "receipt")]
        if None in measurements:
            raise EvidenceError("missing native action or receipt")
        trials.append(measurements)
        for name in TAPS:
            erase(net, macros, name)
        settle()
    finish(net, macros, rule == "neutral", admit_all=rule == "scan")
    settle()
    tested = read_word(net, tuple("tested." + name for name in COUNT))
    accepted = observed(net, "accepted")
    for name in ("accepted", *("tested." + name for name in COUNT)):
        erase(net, macros, name)
    settle()
    return {"trials": trials, "tested_score": tested, "accepted": accepted,
            "structure": read_word(net, STATE), "retained_score": read_word(net, VALUE),
            "steps": steps, "peak_cells": peak, "terminal_cells": len(net.nodes)}


def make_net(Net, macros, start):
    net = Net()
    for name, value in zip((*STATE, *VALUE), bits(start, WORD) + (0,) * SCORE):
        expose(net, macros, packet(net, macros, value), name)
    return net


def execute(Net, macros, start, rule, stream, order):
    if rule not in ("strict", "neutral") or order not in ("fifo", "last"):
        raise ValueError("invalid native retention rule or reduction order")
    net = make_net(Net, macros, start)
    rows = [run_block(net, macros, "standard", scenario, rule, order) for scenario in stream]
    return rows, net


def copy_state(net, macros, prefix, extra=()):
    names = (*STATE, *VALUE, *extra)
    outputs = {prefix + name: name for name in names}
    outputs.update(("carry." + name, name) for name in names)
    Circuit().lower(net, macros, outputs)
    move(net, macros, tuple("carry." + name for name in names), names)


def prewired(Net, macros, spec, order, *, starter=begin, initial=make_net, extra=()):
    """Construct the entire control before reducing or supplying a goal."""
    net = initial(Net, macros, spec["start"])
    for block, (proposal, invert) in enumerate(spec["stream"]):
        starter(net, macros, proposal)
        for case, context in enumerate(CONTEXTS):
            trial(net, macros, "standard", context, invert, f"{block}.{case}.")
        finish(net, macros, spec["rule"] == "neutral", f"{block}.", admit_all=spec["rule"] == "scan")
        copy_state(net, macros, f"{block}.", extra)
    initial_cells = len(net.nodes)
    rows = []
    steps = reduce(net, order)[0]
    for block, _ in enumerate(spec["stream"]):
        trials = []
        for case, context in enumerate(CONTEXTS):
            prefix = f"{block}.{case}."
            signal = observed(net, prefix + "signal")
            if signal is None or any(observed(net, prefix + name) is not None for name in TAPS[1:]):
                raise EvidenceError("invalid goal ordering in the prewired graph")
            supply(net, macros, prefix + "goal", context[-1])
            steps += reduce(net, order)[0]
            trials.append([signal, *[observed(net, prefix + tap) for tap in TAPS[1:]]])
            for tap in TAPS:
                erase(net, macros, prefix + tap)
        prefix = f"{block}."
        tested = tuple(prefix + "tested." + name for name in COUNT)
        state = tuple(prefix + name for name in STATE)
        score = tuple(prefix + name for name in VALUE)
        accepted = prefix + "accepted"
        rows.append({"trials": trials, "structure": read_word(net, state), "retained_score": read_word(net, score),
                     "tested_score": read_word(net, tested), "accepted": observed(net, accepted)})
        if extra:
            rows[-1]["clock"] = read_word(net, tuple(prefix + name for name in extra))
        for label in (*tested, *state, *score, accepted, *(prefix + name for name in extra)):
            erase(net, macros, label)
    steps += reduce(net, order)[0]
    return {"rows": rows, "steps": steps, "initial_cells": initial_cells, "terminal_cells": len(net.nodes)}, net


def specifications(source):
    standard = source["profiles"]["standard"]
    winner = standard["winners"][0]["structure"]
    changed = {mask: EDITS.index(mask) for mask in EDITS}
    reduced = []
    for encoder, router, mask, rule in product((0, 1), (0, 1), (16, 1), ("strict", "neutral")):
        start = winner ^ (16 * encoder + router)
        reduced.append({"name": f"reduced-{encoder}-{router}-{mask}-{rule}", "start": start, "rule": rule,
                        "stream": [[None, 0], [changed[mask], 0]]})
    path = standard["rules"]["neutral"]["zero_success"]
    cycle = standard["rules"]["neutral"]["two_cycle"]
    dead = standard["autotuning"]["strict"]["new_dead"]["first"]
    return reduced, [
        {"name": "zero-formation", "start": 0, "rule": "neutral",
         "stream": [[None, 0], *[[changed[a ^ b], 0] for a, b in zip(path, path[1:])]]},
        {"name": "strict-dead-end", "start": dead, "rule": "strict",
         "stream": [[None, 0], *[[ordinal, 0] for ordinal in range(len(EDITS))]]},
        {"name": "neutral-cycle", "start": cycle[0], "rule": "neutral",
         "stream": [[None, 0], *[[changed[a ^ b], 0] for a, b in zip(cycle, cycle[1:])]]},
        {"name": "frozen-deploy-reopen-repair", "start": winner, "rule": "strict",
         "stream": [[None, 0], [changed[1], 0], [changed[1], 1], *[[changed[1 << k], 1] for k in range(4)],
                    [changed[1], 1]]},
    ]


def evidence(upstream, study="native-joint-emergence"):
    from .native_joint_emergence_reference import terminal, verify_rows

    report = protocol(study)
    report["deployment_withdrawal"] = protocol("native-deployment-withdrawal")
    rev = protocol("native-joint-emergence")["plan"]["revision"]
    primitive, _, _, macros, fast = modules(upstream, rev, extra=("lafont_ic_macro_builder", "ic_fast_reducer"))
    source, report["joint_archive_sha256"] = source_archive()
    reduced, full = specifications(source)
    report["runs"] = []
    for spec in (reduced if study == "native-joint-emergence" else full):
        measured = {}
        for order in ("fifo", "last"):
            rows, net = execute(fast.FastNet, macros, spec["start"], spec["rule"], spec["stream"], order)
            position, score = verify_rows(spec, rows)
            assert_terminal(net, terminal(primitive.Net, position, score))
            measured[order] = rows
        report["runs"].append({**spec, "orders": measured})
    if study == "native-local-search":
        winner = source["profiles"]["standard"]["winners"][0]["structure"]
        first_action_edit = EDITS.index(1)
        spec = {"start": winner ^ 1, "rule": "strict", "stream": [[None, 0], [first_action_edit, 0],
                                                                 [first_action_edit, 0]]}
        control = {**protocol("native-prewired-control"), **spec, "orders": {}}
        for order in ("fifo", "lifo"):
            run, net = prewired(fast.FastNet, macros, spec, order)
            position, score = verify_rows(spec, run["rows"])
            assert_terminal(net, terminal(primitive.Net, position, score))
            control["orders"][order] = run
        report["prewired"] = control
    return report


def verify(report, upstream, study="native-joint-emergence"):
    check_replay(report, evidence(upstream, study), study)
    return sum(len(run["stream"]) for run in report["runs"]) + len(report.get("prewired", {}).get("stream", []))
