"""A fixed gamma/epsilon decoder for four independent ternary sample ports."""

from .framework_native import choose, packet
from .framework_native_control import expose, pair, split
from .framework_noise import FRAME_SIZE


SYMBOLS = 0, 1, None
PAIR_COUNTS = (2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (0, 0)


def slot(prefix, position):
    return f"{prefix}.SAMPLE.{position}"


def outputs(prefix):
    return tuple(f"{prefix}.{name}" for name in ("VALID", "EXCESS", "VALUE"))


def select_two(net, macros, first, second, rows):
    options = macros.build_menu(net, [macros.build_menu(net, row).principal for row in rows])
    return choose(net, macros, second, choose(net, macros, first, options.principal))


def summarize_pair(net, macros, first, second):
    def code(a, b):
        counts = ((a, b).count(0), (a, b).count(1))
        return packet(net, macros, PAIR_COUNTS.index(counts), len(PAIR_COUNTS))

    rows = [[code(a, b) for b in SYMBOLS] for a in SYMBOLS]
    return select_two(net, macros, first, second, rows)


def frame_reply(net, macros, left, right):
    zeros, ones = left[0] + right[0], left[1] + right[1]
    excess = FRAME_SIZE - zeros - ones > 1
    valid = not excess and min(zeros, ones) <= 1
    value = packet(net, macros, int(ones > zeros)) if valid else (net.cell("e"), 0)
    detail = pair(net, macros, packet(net, macros, int(excess)), value)
    return pair(net, macros, packet(net, macros, int(valid)), detail)


def attach_decoder(net, macros, prefix):
    """Attach an empty frame. No sample value is available to this builder."""
    a, b, c, d = (net.boundary(slot(prefix, index)) for index in range(FRAME_SIZE))
    left = summarize_pair(net, macros, a, b)
    right = summarize_pair(net, macros, c, d)
    rows = [[frame_reply(net, macros, x, y) for y in PAIR_COUNTS] for x in PAIR_COUNTS]
    status, detail = split(net, macros, select_two(net, macros, left, right, rows))
    excess, value = split(net, macros, detail)
    for port, label in zip((status, excess, value), outputs(prefix)):
        expose(net, macros, port, label)


def supply_sample(net, macros, prefix, position, symbol):
    if type(position) is not int or not 0 <= position < FRAME_SIZE:
        raise ValueError("sample position outside native frame")
    port = "F", slot(prefix, position)
    if port not in net.free:
        raise ValueError("native sample position is not open")
    if symbol is not None and (type(symbol) is not int or symbol not in (0, 1)):
        raise ValueError("native sample must be a bit or explicit erasure")
    item = packet(net, macros, SYMBOLS.index(symbol), len(SYMBOLS))
    macros.macro_connect(net, port, item)
