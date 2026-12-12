"""Replicate an opaque retained action module with literal delta reduction."""

from itertools import product

from .evidence import EvidenceError, check_replay
from .framework_native import bit_menu, choose
from .framework_native_control import expose, supply
from .framework_native_exploration_study import add_reference_ordinal, read_ordinal
from .framework_native_noise_study import assert_terminal
from .joint_emergence import protocol
from .native_bounded import erase
from .native_validation import modules

STUDY = "native-reusable-router"


def initialize(Net, macros, word):
    net = Net()
    menus = [bit_menu(net, macros, [word >> i & 1, word >> (i + 1) & 1]) for i in (0, 2)]
    expose(net, macros, macros.build_menu(net, menus).principal, "template")
    return net


def reference_graph(Net, word):
    graph = Net()
    menu = graph.cell("g")
    for polarity in (0, 1):
        row = graph.cell("g")
        graph.link((menu, polarity + 1), (row, 0))
        for goal in (0, 1):
            label = f"branch.{polarity}.{goal}"
            add_reference_ordinal(graph, label, word // 2**(2 * polarity + goal) % 2, 2)
            boundary = ("F", label)
            packet, _ = graph.adj.pop(boundary)
            graph.adj[packet, 0] = None
            graph.free.remove(boundary)
            graph.link((packet, 0), (row, goal + 1))
    graph.link(graph.boundary("template"), (menu, 0))
    graph.check()
    return graph


def attach_request(net, macros):
    copier = net.cell("d")
    macros.macro_connect(net, ("F", "template"), (copier, 0))
    expose(net, macros, (copier, 2), "template")
    row = choose(net, macros, net.boundary("signal"), (copier, 1))
    route = choose(net, macros, net.boundary("goal"), row)
    expose(net, macros, route, "command")


def normalize(net, order):
    steps = 0
    peak = len(net.nodes)
    while net.active():
        if steps == 512 or len(net.nodes) > 256:
            raise EvidenceError("retained native router exceeded its request bound")
        active = net.next_active() if order == "fifo" else next(reversed(net._active_pairs))
        net.reduce(*active)
        peak = max(peak, len(net.nodes))
        steps += 1
    net.check()
    return steps, peak


def drive(Net, FastNet, macros, word, requests, order):
    net = initialize(FastNet, macros, word)
    target = reference_graph(Net, word)
    assert_terminal(net, target)
    rows = []
    for signal, goal in requests:
        attach_request(net, macros)
        supply(net, macros, "signal", signal)
        pre = normalize(net, order)
        check_replay(read_ordinal(net, "command", 2), None, "no early command in copied router")
        supply(net, macros, "goal", goal)
        post = normalize(net, order)
        actual = read_ordinal(net, "command", 2)
        check_replay(actual, word // 2**(2 * signal + goal) % 2, "actual copied program")
        erase(net, macros, "command")
        clean = normalize(net, order)
        assert_terminal(net, target)
        rows.append([signal, goal, actual, sum(stage[0] for stage in (pre, post, clean)),
                     max(stage[1] for stage in (pre, post, clean)), len(net.nodes)])
    return rows


def evidence(upstream):
    report = protocol(STUDY)
    primitive, _, _, macros, fast = modules(upstream, report["plan"]["revision"],
                                             extra=("lafont_ic_macro_builder", "ic_fast_reducer"))
    Net, FastNet = primitive.Net, fast.FastNet
    groups = [(word, tuple(product((0, 1), repeat=2))) for word in range(16)]
    groups.append((9, tuple((i % 2, (i // 2) % 2) for i in range(256))))
    report["runs"] = [{"word": word, "orders": {order: drive(Net, FastNet, macros, word, requests, order)
                                                for order in ("fifo", "lifo")}}
                      for word, requests in groups]
    return report


def verify(report, upstream):
    check_replay(report, evidence(upstream), STUDY)
    return sum(len(run["orders"]["fifo"]) for run in report["runs"])
