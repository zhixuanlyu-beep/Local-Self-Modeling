"""Native paired probes and version-free invalidation on one state thread."""

from itertools import product

from . import framework_native_admission as admission
from . import framework_native_control as control
from .framework import BITS
from .framework_native import choose, packet
from .framework_native_formation import replicate
from .framework_native_noise import select_two
from .framework_native_queue_control import pack, unpack


LANE = "attribution"
RECORDS = (0, 1, 2)  # empty, estimate zero, estimate one
STATES = tuple(product(BITS, BITS, RECORDS))
NO_SAMPLE = 2
REFUSED_PAIR = 4


def park(net, macros, body, environment):
    state = packet(net, macros, STATES.index((body, environment, 0)), len(STATES))
    net.link(net.boundary(admission.tail(LANE)), state)


def permit_port(ticket):
    return f"{LANE}.{ticket}.permit"


def model_port(ticket):
    return f"{LANE}.{ticket}.model"


def goal_port(ticket):
    return f"{LANE}.{ticket}.goal"


def calibrate(net, macros, ticket, *, bypass=False):
    """Hold the whole state through both probes. Only the receipt pair feeds the estimate."""
    phases = tuple(product(BITS, BITS, BITS))
    opening = [[pack(net, macros, (
        packet(net, macros, phases.index((body, env, permit)), len(phases)),
        packet(net, macros, env if permit else NO_SAMPLE, 3),
    )) for permit in BITS] for body, env, _ in STATES]
    phase, first = unpack(net, macros, select_two(net, macros, ("F", admission.tail(LANE)),
                                                 net.boundary(permit_port(ticket)), opening), 2)

    second_rows = []
    for body, env, permit in phases:
        measured_env = env ^ int(bypass and permit)
        second_rows.append(pack(net, macros, (
            packet(net, macros, 2 * body + measured_env, 4),
            packet(net, macros, (measured_env ^ body) if permit else NO_SAMPLE, 3),
        )))
    physical, second = unpack(net, macros, choose(net, macros, phase, macros.build_menu(net, second_rows).principal), 2)

    decoding = []
    for a in range(3):
        row = []
        for b in range(3):
            sampled = a != NO_SAMPLE and b != NO_SAMPLE
            row.append(pack(net, macros, (
                packet(net, macros, 1 + (a ^ b) if sampled else 0, len(RECORDS)),
                packet(net, macros, 2 * a + b if sampled else REFUSED_PAIR, 5),
            )))
        decoding.append(row)
    record, receipt = unpack(net, macros, select_two(net, macros, first, second, decoding), 2)
    stored, audit = replicate(net, macros, record, 2, len(RECORDS))
    control.expose(net, macros, audit, model_port(ticket))
    next_rows = [[packet(net, macros, 3 * physical_code + value, len(STATES)) for value in RECORDS]
                 for physical_code in range(4)]
    after = select_two(net, macros, physical, stored, next_rows)
    admission.release(net, macros, LANE, ticket, control.pair(net, macros, after, receipt))


def write(net, macros, ticket, component):
    if component not in {"body", "environment"}:
        raise ValueError("attribution writes require a physical component")
    rows = []
    for body, env, record in STATES:
        after = (1 - body, env, 0) if component == "body" else (body, 1 - env, record)
        rows.append(control.pair(net, macros, packet(net, macros, STATES.index(after), len(STATES)),
                                 packet(net, macros, 1)))
    bundle = choose(net, macros, ("F", admission.tail(LANE)), macros.build_menu(net, rows).principal)
    admission.release(net, macros, LANE, ticket, bundle)


def act(net, macros, ticket):
    rows = []
    for index, (body, _, record) in enumerate(STATES):
        replies = []
        for target in BITS:
            estimate = record - 1
            command = estimate ^ target
            code = 1 + 2 * command + (body ^ command) if estimate == body else 0
            replies.append(control.pair(net, macros, packet(net, macros, index, len(STATES)),
                                        packet(net, macros, code, 5)))
        rows.append(replies)
    bundle = select_two(net, macros, ("F", admission.tail(LANE)), net.boundary(goal_port(ticket)), rows)
    admission.release(net, macros, LANE, ticket, bundle)
