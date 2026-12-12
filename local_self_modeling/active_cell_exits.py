"""Do equal-score edits escape the two certified veto components?"""

from hashlib import sha256
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_components import compile_walk, sources
from .active_cell_locks import gate, mask
from .active_cells import variant
from .joint_emergence import protocol


def lower_edge(state):
    protected = gate(state) & mask(dict(cells=state[0], outputs=state[1]))
    for move in range(116):
        cells, outputs = variant(*state, move)
        value = mask(dict(cells=cells, outputs=outputs))
        if value.bit_count() < 14 and protected & ~value == 0:
            return dict(cells=list(map(list, state[0])), outputs=list(state[1]), move=move,
                        protected=protected, receipts=value)
    return None


def classify(binary, row):
    start = tuple(map(tuple, row["cells"])), tuple(row["outputs"])
    code = bytes(sum(start[0], ()) + start[1])
    raw = check_output([binary, "total"], input=code)
    if raw[2:3] == b"W":
        return dict(outcome="winner", edits=list(raw[3:]))
    if raw[2:3] == b"?":
        return dict(outcome="unknown")
    edge = None
    for i in range(3, len(raw), 19):
        state = (tuple(tuple(raw[j:j+3]) for j in range(i, i+15, 3)), tuple(raw[i+15:i+19]))
        edge = lower_edge(state)
        if edge:
            break
    return dict(outcome="closed", size=(len(raw)-3)//19, sha256=sha256(raw[3:]).hexdigest(),
                entry_exit=lower_edge(start), component_exit=edge)


def evidence():
    source = {(rule, r["seed"]): r for rule, r in sources()}
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder, "active_components.cpp")
        return dict(protocol("active-cell-exits"), prefix=classify(binary, source["prefix", 2]),
                    veto=classify(binary, source["veto", 18]))
