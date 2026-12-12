"""A persistent native program package regenerates one complete formation block per request."""

from dataclasses import dataclass
from hashlib import sha256

from .evidence import EvidenceError, check_replay
from .formation_barriers import source_archive
from .framework import CONTEXTS
from .framework_native import packet
from .framework_native_control import expose, supply
from .framework_native_queue_control import pack, unpack
from .joint_emergence import protocol
from .native_admission_explore import rooted
from .native_autonomous_choice import STARTED, audit_run, begin_scan, registers
from .native_bounded import erase
from .native_joint_emergence import COUNT, STATE, TAPS, VALUE, bits, finish, fixture, observed, read_word, reduce, trial
from .native_validation import modules
from .framework_native_exploration_study import add_reference_ordinal
from .validation import canonical_json

STUDY = "native-reusable-controller"
TESTED = tuple("tested." + name for name in COUNT)
TEMPLATE = "program"
WORK = "program.work"


def physical_labels(case):
    prefix = f"{case}."
    return (tuple(tuple(prefix + f"sample.{phase}.{socket}" for socket in range(4)) for phase in range(2)),
            prefix + "actuator", prefix + "effect")


def data_labels(ports):
    pulses, actuator, effect = ports
    return (*pulses[0], *pulses[1], actuator, effect)


GOALS = tuple(f"{case}.goal" for case in range(16))
BODY = tuple(name for case in range(16) for name in data_labels(physical_labels(case)))
AUDIT = tuple(f"{case}.{tap}" for case in range(16) for tap in TAPS) + (*TESTED, "accepted")
@dataclass(frozen=True)
class Interface:
    width: int

    @property
    def memory(self):
        return (*STATE, *VALUE, *registers(self.width), STARTED)

    @property
    def ports(self):
        memory = self.memory
        return (*("in." + name for name in memory), *memory, *BODY, *GOALS, *AUDIT)


def package_shape(net):
    root, port = net.adj["F", TEMPLATE]
    if port != 0 or root not in net.nodes:
        raise EvidenceError("missing principal root for dormant recipe")
    code, cells, labels = rooted(net, root)
    check_replay(sorted(labels), [TEMPLATE], "sealed recipe boundaries")
    return sha256(canonical_json(code)).hexdigest(), len(cells)


def inspect_principal_tree(net):
    root = net.adj["F", TEMPLATE][0]
    pending = [root]
    seen = set()
    while pending:
        cell = pending.pop()
        if cell in seen:
            raise EvidenceError("the dormant program has a principal-tree cycle")
        seen.add(cell)
        if net.nodes[cell] == "g":
            for aux in (1, 2):
                child, port = net.adj[cell, aux]
                if port == 0:
                    pending.append(child)
    if len(seen) != len(net.nodes):
        raise EvidenceError("the dormant program has cells outside the principal tree")


def compile_template(Net, macros, interface):
    net = Net()
    for name in interface.memory:
        net.link(net.boundary("in." + name), net.boundary(name))
    begin_scan(net, macros, None, width=interface.width)
    for case in range(16):
        trial(net, macros, "standard", (0, 0, 0, 0), 0, f"{case}.", physical_ports=physical_labels(case))
    finish(net, macros, False, admit_all=True)
    reduce(net, "fifo")
    check_replay(sorted(name for _, name in net.free), sorted(interface.ports), "complete block interface")
    root = pack(net, macros, (("F", name) for name in interface.ports))
    expose(net, macros, root, TEMPLATE)
    net.check()
    check_replay(bool(net.active()), False, "dormant program before request")
    inspect_principal_tree(net)
    return net


def copying_request(net, macros):
    node = net.cell("d")
    macros.macro_connect(net, ("F", TEMPLATE), (node, 0))
    expose(net, macros, (node, 2), TEMPLATE)
    expose(net, macros, (node, 1), WORK)


def activate(net, macros, profile, inversion, interface):
    ports = interface.ports
    opened = dict(zip(ports, unpack(net, macros, ("F", WORK), len(ports))))
    for name in interface.memory:
        macros.macro_connect(net, ("F", name), opened["in." + name])
        expose(net, macros, opened[name], name)
    for case, (first, second, actuator, _goal) in enumerate(CONTEXTS):
        pulses = fixture(profile, first, second)
        private = (first, second)[actuator] ^ inversion
        data = (*pulses[0], *pulses[1], actuator, private)
        for label, digit in zip(data_labels(physical_labels(case)), data):
            macros.macro_connect(net, opened[label], packet(net, macros, digit))
    for label in (*GOALS, *AUDIT):
        expose(net, macros, opened[label], label)


def pairing_count(net):
    return sum(net.adj[node, aux][0] in net.nodes and net.adj[node, aux][1] != 0
               for node, kind in net.nodes.items() if kind == "g" for aux in (1, 2)) // 2


def persistent_form(Net, net, interface, row):
    expected = Net()
    words = ((STATE, row["structure"]), (VALUE, row["retained_score"]),
             (registers(interface.width), row["clock"]), ((STARTED,), 1))
    for names, word in words:
        for name, digit in zip(names, bits(word, len(names))):
            add_reference_ordinal(expected, name, digit, 2)
    # Each retained packet has a separate rooted normal-form certificate.
    for name in interface.memory:
        actual = rooted(net, net.adj["F", name][0])[0]
        desired = rooted(expected, expected.adj["F", name][0])[0]
        check_replay(actual, desired, "retained packet normal form")


def execute(Net, FastNet, macros, spec, order, *, phased=False):
    interface = Interface(spec["width"])
    net = compile_template(FastNet, macros, interface)
    digest, size = package_shape(net)
    matching = pairing_count(net)
    persistent = 3 * len(interface.memory)
    for label, bit in zip(interface.memory,
                         bits(spec["start"], len(STATE)) + (0,) * (len(VALUE) + interface.width + 1)):
        expose(net, macros, packet(net, macros, bit), label)
    rows = []
    for inversion in spec["body"]:
        copying_request(net, macros)
        steps, peak = 0, 0

        def settle():
            nonlocal steps, peak
            peak = max(peak, len(net.nodes))
            while net.active():
                if steps >= 16 * size or len(net.nodes) >= 8 * size:
                    raise EvidenceError("copied block exceeded the finite resource guard")
                active = net.next_active() if order == "fifo" else next(reversed(net._active_pairs))
                net.reduce(*active)
                steps += 1
                peak = max(peak, len(net.nodes))
            net.check()

        if phased:
            settle()
            check_replay((steps, len(net.nodes)), (size + matching, 2 * size + persistent), "closed delta copy")
        activate(net, macros, spec["profile"], inversion, interface)
        settle()
        cases = []
        for case, context in enumerate(CONTEXTS):
            labels = tuple(f"{case}.{tag}" for tag in TAPS)
            signal = observed(net, labels[0])
            if signal is None or any(observed(net, name) is not None for name in labels[1:]):
                raise EvidenceError("copied block exposed a command before its goal")
            supply(net, macros, GOALS[case], context[-1])
            settle()
            cases.append([signal, *[observed(net, label) for label in labels[1:]]])
            for label in labels:
                erase(net, macros, label)
        result = {"trials": cases, "structure": read_word(net, STATE), "retained_score": read_word(net, VALUE),
                  "tested_score": read_word(net, TESTED), "accepted": observed(net, "accepted"),
                  "clock": read_word(net, registers(interface.width))}
        for label in (*TESTED, "accepted"):
            erase(net, macros, label)
        settle()
        check_replay(package_shape(net), (digest, size), "program regenerated exactly")
        check_replay(net.cycles, 0, "no detached wire loops")
        check_replay(len(net.nodes), size + persistent, "fixed persistent footprint")
        persistent_form(Net, net, interface, result)
        rows.append({**result, "steps": steps, "peak_cells": peak, "terminal_cells": len(net.nodes)})
    audit_run(spec, rows)
    output = {"code_cells": size, "recipe_sha256": digest, "rows": rows}
    if phased:
        output["matching_pairs"] = matching
        output["steps_per_copy"] = size + matching
    return output


def evidence(upstream):
    spec = protocol(STUDY)
    primitive, _, _, macros, fast = modules(upstream, spec["plan"]["revision"],
                                    extra=("lafont_ic_macro_builder", "ic_fast_reducer"))
    source, spec["joint_archive_sha256"] = source_archive()
    start = source["profiles"]["standard"]["winners"][0]["structure"] ^ 1
    control = {"start": start, "profile": "standard", "width": 4, "body": [0, 0, 0, 1, 1]}
    spec["control"] = control
    spec["orders"] = {order: execute(primitive.Net, fast.FastNet, macros, control, order)
                      for order in ("fifo", "lifo")}
    full = {"start": 0, "profile": "standard", "width": 18, "body": [0] * 8}
    closure = protocol("native-reusable-controller-closure")
    closure["runs"] = [{"control": scenario, "orders": {
        order: execute(primitive.Net, fast.FastNet, macros, scenario, order, phased=True)
        for order in ("fifo", "lifo")}} for scenario in (control, full)]
    spec["closure"] = closure
    return spec


def verify(report, upstream):
    check_replay(report, evidence(upstream), STUDY)
    return len(report["control"]["body"]) + sum(len(row["control"]["body"]) for row in report["closure"]["runs"])
