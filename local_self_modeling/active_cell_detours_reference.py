"""Per-task scalar replay of untrusted proof paths and complete first shells."""

from itertools import product

from .active_cells_reference import change, scalar
from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def measure(nodes, wires):
    def step(old, pulse=0, query=0, goal=0):
        inputs = [0, pulse, query, goal] + old
        return [(table >> (2*inputs[a]+inputs[b])) & 1 for a, b, table in nodes]

    issued = selected = solved = 0
    socket, command, release, action = wires
    for i, (x, y, q, g) in enumerate(product((0, 1), repeat=4)):
        body = x, y
        state = [0]*len(nodes)
        for _ in range(2):
            success = int(body[state[socket]] == state[command])
            state = step(state, pulse=success)
            if state[release]:
                issued |= 1 << i
                state = step(step(state, query=q), query=q)
                selected |= state[socket] << i
                route = step(state, goal=g)[action]
                solved |= int((route ^ body[q]) == g) << i
                break
    return [issued, selected, solved]


def audit(row, source, name, n):
    nodes = source["cells"] + [[0, 0, 0] for _ in range(n-5)]
    ports = source["outputs"]
    degree = n*(2*(n+3)+4) + 4*(n-1)
    shell = [measure(*change(nodes, ports, k)) for k in range(degree)]
    trace = [measure(nodes, ports)]
    check_replay(trace[0][2], 65523 if name == "veto" else 16383, "starting mask")
    moves = row["edits"]
    if not isinstance(moves, list) or not 1 <= len(moves) <= 256:
        raise EvidenceError("detour length")
    for k in moves:
        if type(k) is not int or k not in range(degree):
            raise EvidenceError("invalid edit")
        _, selected, prior = trace[-1]
        if prior == 65535:
            raise EvidenceError("continued after confirmation")
        nodes, ports = change(nodes, ports, k)
        trace.append(measure(nodes, ports))
        for task in range(16):
            if (prior >> task & 1) and (n > 5 or selected >> task & 1):
                if not trace[-1][2] >> task & 1:
                    raise EvidenceError("lost protected task")
    check_replay(trace[-1][2], 65535, "complete repair")
    check_replay(row, dict(source=name, size=n, policy="veto" if n>5 else "overwrite",
                           neighbors=shell, edits=moves, trace=trace, cells=nodes, outputs=ports,
                           intervention=scalar(nodes, ports)), "detour")


def verify(report):
    groups = read_validation(ROOT / "results/active-cell-receipts.json.gz")["groups"]
    routes = report["routes"]
    check_replay(report, dict(protocol("active-cell-detours"), routes=routes), "detours")
    check_replay(len(routes), 8, "all padded starts")
    for i, route in enumerate(routes):
        name, source = ("veto", groups[1]["runs"][18]) if i<4 else ("prefix", groups[2]["runs"][2])
        audit(route, source, name, 5+i%4)
    return len(routes)
