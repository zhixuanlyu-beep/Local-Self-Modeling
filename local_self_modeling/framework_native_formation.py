"""Form a native policy menu from observed sensor tags and two probe outcomes."""

from itertools import product

from . import framework_native_control as control
from .framework import BITS
from .framework_native import bit_menu, choose, packet
from .framework_native_noise import select_two
from .framework_native_queue_control import pack, unpack


READY = "CALIBRATION.READY"
ROW0 = "CALIBRATION.ROW0"
ROW1 = "CALIBRATION.ROW1"
POLICY = "CALIBRATION.POLICY"
RECORDS = (None, *product(BITS, repeat=2))
DISPOSITIONS = "ready", "target_unreachable", "missing_tag", "conflicting_tag"


def input_labels(index):
    return tuple(f"TRAIN.{index}.{field}" for field in ("SIGNAL", "PROBE0", "PROBE1"))


def encode_episode(net, macros, index):
    signal, probe0, probe1 = (net.boundary(label) for label in input_labels(index))
    rows = []
    for tag in BITS:
        outcomes = []
        for zero in BITS:
            choices = []
            for one in BITS:
                record = None if zero == one else (tag, zero)
                choices.append(packet(net, macros, RECORDS.index(record), len(RECORDS)))
            outcomes.append(macros.build_menu(net, choices).principal)
        rows.append(outcomes)
    return choose(net, macros, probe1, select_two(net, macros, signal, probe0, rows))


def learned_reply(net, macros, first, second):
    if first is None or second is None or first[0] == second[0]:
        return pack(net, macros, (packet(net, macros, 0), *((net.cell("e"), 0) for _ in range(3))))
    by_signal = dict((first, second))
    zero, one = by_signal[0], by_signal[1]
    router = zero, 1 - zero, one, 1 - one
    return pack(net, macros, (packet(net, macros, 1), packet(net, macros, zero), packet(net, macros, one),
                              control.policy_menu(net, macros, router)))


def attach_calibrator(net, macros):
    """Expose a blank accumulator. Its graph is the same for every experiment."""
    first, second = (encode_episode(net, macros, index) for index in range(2))
    join_records(net, macros, first, second)


def disposition(first, second):
    if first is None or second is None:
        return "target_unreachable"
    if first[0] != second[0]:
        return "ready"
    return "missing_tag" if first[1] == second[1] else "conflicting_tag"


def join_records(net, macros, first, second, *, diagnostic=None, prefix=""):
    def branch(a, b):
        value = learned_reply(net, macros, a, b)
        if diagnostic is not None:
            code = DISPOSITIONS.index(disposition(a, b))
            return control.pair(net, macros, value, packet(net, macros, code, len(DISPOSITIONS)))
        return value

    rows = [[branch(a, b) for b in RECORDS] for a in RECORDS]
    reply = select_two(net, macros, first, second, rows)
    if diagnostic is not None:
        reply, code = control.split(net, macros, reply)
        control.expose(net, macros, code, diagnostic)
    for port, label in zip(unpack(net, macros, reply, 4), (READY, ROW0, ROW1, POLICY)):
        control.expose(net, macros, port, prefix + label)


def replicate(net, macros, value, size, arity=2):
    alternatives = [pack(net, macros, (packet(net, macros, index, arity) for _ in range(size)))
                    for index in range(arity)]
    binding = choose(net, macros, value, macros.build_menu(net, alternatives).principal)
    return unpack(net, macros, binding, size)


def probe(net, macros, effect, command, command_works=True):
    outcomes = [[packet(net, macros, body ^ (route if command_works else 0)) for route in BITS] for body in BITS]
    return select_two(net, macros, effect, packet(net, macros, command), outcomes)


def attach_trial(net, macros, index, profile, invert, effect):
    """Connect simulated body probes at experimental commands zero and one."""
    attach_trial_from(net, macros, index, profile, invert, packet(net, macros, effect))


def attach_trial_from(net, macros, index, profile, invert, body, *, command_works=True):
    """Feed an already-connected physical state into the two experimental probes."""
    if profile not in ("standard", "repaired", "masked"):
        raise ValueError("unknown calibration sensor profile")
    if profile == "repaired":
        command0, command1 = replicate(net, macros, body, 2)
        outcome1, raw = replicate(net, macros, probe(net, macros, command1, 1, command_works), 2)
    else:
        raw, command0, command1 = replicate(net, macros, body, 3)
        if profile == "masked":
            raw = choose(net, macros, raw, bit_menu(net, macros, (0, 0)))
        outcome1 = probe(net, macros, command1, 1, command_works)
    outcome0 = probe(net, macros, command0, 0, command_works)
    signal = choose(net, macros, raw, bit_menu(net, macros, (invert, 1 - invert)))
    for value, label in zip((signal, outcome0, outcome1), input_labels(index)):
        macros.macro_connect(net, value, ("F", label))
