"""Offline constructive proofs. No witness or score enters the retention gate."""

from .active_cell_components import sources
from .active_cell_locks import gate
from .active_cells import acquire, annotate, deploy, variant
from .evidence import EvidenceError
from .joint_emergence import protocol

# Fixed certificates found by offline walk and deletion of unnecessary edits.
ROUTES = {
    ("veto", 5): (
        96, 75, 77, 76, 36, 79, 109, 4, 12, 21, 39, 38, 43, 63, 76, 79, 85, 90, 99, 113, 54,
    ),
    ("veto", 6): (
        87, 128, 119, 85, 96, 74, 136, 106, 110, 121, 86, 131, 106, 135, 76, 66, 95, 86, 66, 85,
        131, 130, 128, 105, 88, 81, 108, 109, 96, 131, 129, 107, 120, 130, 105, 108, 110, 131,
        118, 133, 68, 86, 87, 86, 84, 86, 105, 107, 73, 77, 96, 107, 87, 37, 130, 131, 111, 64,
        64, 129, 127, 62, 131, 107, 133, 96, 108, 100, 107, 65, 63, 54, 65, 131, 64, 45, 63, 101,
        106, 102, 130, 131, 129, 109, 63, 128, 96, 106, 47, 115, 106, 94, 107, 108, 104, 106, 133,
        130, 128, 74, 99, 138, 41,
    ),
    ("prefix", 5): (
        101, 26, 53, 36, 97, 16, 96, 97, 99, 4, 21, 39, 38, 43, 64, 75, 79, 84, 90, 98, 102, 104,
        114, 54,
    ),
    ("prefix", 6): (
        129, 130, 116, 128, 120, 17, 67, 65,
    ),
}


def lift(move, n):
    """Embed an edit on the six original nodes into a larger dormant extension."""
    if n <= 6:
        return move
    if move >= 132:
        port, choice = divmod(move-132, 5)
        return n*(2*n+10) + port*(n-1) + choice
    node, offset = divmod(move, 22)
    field, choice = divmod(offset, 9)
    return node*(2*n+10) + field*(n+3) + choice


def pulse(state):
    cells, ports = state
    ready, frozen, _ = acquire(cells, ports)
    return [ready, gate(state) & ready, ready & deploy(cells, ports[3], frozen)]


def detour(rule, source, n):
    state = tuple(map(tuple, source["cells"])) + ((0, 0, 0),)*(n-5), tuple(source["outputs"])
    moves = [lift(m, n) for m in ROUTES[rule, min(n, 6)]]
    alternatives = [pulse(variant(*state, i)) for i in range(2*n*n+14*n-4)]
    log = [pulse(state)]
    for move in moves:
        _, signal, success = log[-1]
        protected = signal & success if n == 5 else success
        state = variant(*state, move)
        log.append(pulse(state))
        if protected & ~log[-1][2] or success == 65535:
            raise EvidenceError("invalid detour")
    if log[-1][2] != 65535:
        raise EvidenceError("detour did not repair all tasks")
    return dict(source=rule, size=n, policy="overwrite" if n == 5 else "veto", neighbors=alternatives,
                edits=moves, trace=log, cells=list(map(list, state[0])), outputs=list(state[1]),
                intervention=annotate(*state))


def evidence():
    rows = [detour(rule, row, n) for rule, row in sources()
            if (rule, row["seed"]) in (("veto", 18), ("prefix", 2)) for n in range(5, 9)]
    return dict(protocol("active-cell-detours"), routes=rows)
