"""Explore gamma/epsilon nets using their exact ordered-port structure."""

from collections import deque
from copy import copy

from .evidence import check_replay


def rooted(net, start):
    names = {start: 0}
    order = [start]
    rows = []
    labels = set()
    for cell in order:
        kind = net.nodes[cell]
        ports = []
        for port in range(1 if kind == "e" else 3):
            other, index = net.adj[cell, port]
            if other == "F":
                labels.add(index)
                ports.append(("F", index))
            else:
                if other not in names:
                    names[other] = len(order)
                    order.append(other)
                ports.append(("C", names[other], index))
        rows.append((kind, tuple(ports)))
    return tuple(rows), names.keys(), labels


def fingerprint(net):
    """Labeled roots fix traversal; take the least traversal of closed components."""
    known_labels = set()
    remaining = set(net.nodes)
    anchored, closed = [], []
    for port in sorted(net.free):
        _, label = port
        if label in known_labels:
            continue
        root, index = net.adj[port]
        if root == "F":
            anchored.append((label, "wire", index))
            known_labels.update((label, index))
        else:
            code, cells, labels = rooted(net, root)
            anchored.append((label, "component", code))
            known_labels.update(labels)
            remaining.difference_update(cells)
    while remaining:
        _, cells, _ = rooted(net, next(iter(remaining)))
        closed.append(min(rooted(net, cell)[0] for cell in cells))
        remaining.difference_update(cells)
    return net.cycles, tuple(anchored), tuple(sorted(closed))


def weight(net):
    return 2 * sum(kind == "g" for kind in net.nodes.values()) + sum(kind == "e" for kind in net.nodes.values())


def clone(net):
    """Copy the pinned Net's mutable containers; cells, ports and counters are immutable."""
    branch = copy(net)
    branch.nodes = net.nodes.copy()
    branch.adj = net.adj.copy()
    branch.free = net.free.copy()
    return branch


def explore(initial, execution, limits):
    initial.check()
    graph = execution.Exploration(states=[initial], parents=[None], peak_cells=len(initial.nodes))
    seen = {fingerprint(initial): 0}
    pending = deque([0])
    check_replay(set(initial.nodes.values()) <= {"g", "e"}, True, "gamma/epsilon fragment")
    if graph.peak_cells > limits["max_cells"]:
        raise ValueError("incomplete native admission exploration: cells")
    while pending:
        index = pending.popleft()
        source = graph.states[index]
        choices = source.active()
        source_weight = weight(source)
        if not choices:
            graph.terminal_ids.append(index)
        for redex in choices:
            graph.attempted_transitions += 1
            if graph.attempted_transitions > limits["max_transitions"]:
                raise ValueError("incomplete native admission exploration: transitions")
            child = clone(source)
            child.reduce(*redex)
            if weight(child) >= source_weight:
                raise ValueError("native admission interaction did not decrease the termination measure")
            graph.peak_cells = max(graph.peak_cells, len(child.nodes))
            if graph.peak_cells > limits["max_cells"]:
                raise ValueError("incomplete native admission exploration: cells")
            key = fingerprint(child)
            if key not in seen:
                if len(graph.states) >= limits["max_states"]:
                    raise ValueError("incomplete native admission exploration: states")
                seen[key] = len(graph.states)
                graph.states.append(child)
                graph.parents.append((index, redex))
                pending.append(seen[key])
            graph.edges.append(execution.Step(index, seen[key], redex))
    return graph
