"""Append requests to a literal gamma/epsilon state thread."""

from .framework import BITS
from .framework_native import choose, packet


def tail(lane):
    return f"{lane}.tail"


def receipt(lane, ticket):
    return f"{lane}.receipt.{ticket}"


def park(net, macros, lane, effect):
    net.link(net.boundary(tail(lane)), packet(net, macros, effect))


def pair(net, first, second):
    root = net.cell("g")
    net.link((root, 1), first)
    net.link((root, 2), second)
    return root, 0


def payload(net, macros, values):
    root = packet(net, macros, values[0])
    for bit in values[1:]:
        root = pair(net, root, packet(net, macros, bit))
    return root


def append(net, macros, lane, ticket, branches):
    """Attach a two-branch operation to the tail, which can still be dormant."""
    menu = macros.build_menu(net, [
        pair(net, packet(net, macros, effect), payload(net, macros, bits)) for effect, bits in branches
    ])
    bundle = choose(net, macros, ("F", tail(lane)), menu.principal)
    release(net, macros, lane, ticket, bundle)


def release(net, macros, lane, ticket, bundle):
    root = net.cell("g")
    macros.macro_connect(net, bundle, (root, 0))
    # Gamma annihilation crosses the auxiliaries. Both continuations open at once.
    net.link((root, 1), net.boundary(receipt(lane, ticket)))
    net.link((root, 2), net.boundary(tail(lane)))


def write_rows(effect):
    return ((effect, (effect,)),) * 2


def action_rows(orientation, router, target, override):
    rows = []
    for effect in BITS:
        signal = effect ^ orientation
        command = router[2 * (signal ^ override) + target]
        rows.append((effect, (signal, command, effect ^ command)))
    return rows
