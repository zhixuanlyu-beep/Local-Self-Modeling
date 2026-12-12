"""Accumulate permanent selections inside a certified success plateau."""

from collections import deque
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_components import build_from_blank, compile_walk, search, sources
from .active_cells import acquire, deploy, variant
from .joint_emergence import protocol
from .undifferentiated_cells import ACTUATOR, update


def mask(row):
    cells, ports = row["cells"], row["outputs"]
    ready, frozen, _ = acquire(cells, ports)
    return ready & deploy(cells, ports[3], frozen)


def gate(state):
    cells, ports = state
    _, hidden, _ = acquire(cells, ports)
    for _ in range(2):
        hidden = update(cells, hidden, 0, ACTUATOR, 0)
    return hidden[ports[0]]


def coverage(binary, row):
    code = bytes(sum(row["cells"], []) + row["outputs"])
    raw = check_output([binary], input=code)
    assert raw[2] == ord("C")
    domain = {(tuple(tuple(raw[j:j+3]) for j in range(i, i+15, 3)), tuple(raw[i+15:i+19]))
              for i in range(3, len(raw), 19)}
    start = tuple(map(tuple, row["cells"])), tuple(row["outputs"])
    bits = {p: gate(p) for p in domain}
    records = []
    for polarity in (0, 65535):
        current = start
        protected = 0
        route = []
        required = mask(row)
        available = 0
        for value in bits.values():
            available |= required & (value ^ polarity)
        while True:
            protected |= required & (bits[current] ^ polarity)
            if protected == available:
                break
            seen = {current}
            queue = deque([(current, [])])
            while queue:
                node, path = queue.popleft()
                if (bits[node] ^ polarity) & required & ~protected:
                    route.extend(path)
                    current = node
                    break
                for move in range(116):
                    child = variant(*node, move)
                    if child in domain and child not in seen:
                        seen.add(child)
                        queue.append((child, path+[move]))
            else:
                raise ValueError("disconnected plateau")
        records.append(dict(inverted=bool(polarity), available=available, edits=route))
    return records


def evidence():
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder, "active_components.cpp")
        first = next(sources())[1]
        selections = coverage(binary, first)
        prefix = []
        for rule, row in sources():
            if rule != "prefix" or mask(row) != 16383:
                continue
            result = search(binary, rule, row)
            prefix.append(result)
            if result["outcome"] == "closed":
                # Select the release unit while blank and connect it last.
                path = build_from_blank(row)
                path.remove(109)
                path.remove(44)
                result["from_blank"] = [109, *path, 44]
                break
    return dict(protocol("active-cell-locks"), entry=build_from_blank(first), selections=selections, prefix=prefix)
