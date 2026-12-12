"""Independent time-unrolling, program generation and scalar path checks."""

from hashlib import sha256
from random import Random

from .active_cell_shadow_reference import history
from .active_cell_detours_reference import measure
from .active_cells_reference import change
from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def initial(kind, seed, groups):
    if kind in (2, 3):
        row = groups[5*(kind-2)]["runs"][seed]
        return row["cells"], row["outputs"]
    rng = Random(seed)
    nodes = [[rng.choice(range(25)), rng.choice(range(25)), rng.choice(range(16))]
             for _ in range(21)]
    if kind == 0:
        return nodes, [rng.choice(range(21)) for _ in range(4)]
    for i in range(15):
        for j in range(2):
            child = 2*i+1+j
            while child>20:
                child -= 5
            nodes[i][j] = 4+child
    nodes[15][:2] = [4+19, 4+20]
    return nodes, [16, 17, 15, 0]


def counts(nodes, ports):
    deadlines = [0]*len(nodes)
    work = list(zip(ports, (1, 1, 2, 5)))
    while work:
        node, time = work.pop()
        if deadlines[node] >= time:
            continue
        deadlines[node] = time
        for addr in nodes[node][:2]:
            if addr >= 4:
                work.append((addr-4, time-1))
    core = 0
    signatures = set()
    leaves = set()
    for i, time in enumerate(deadlines):
        if time:
            x, y, table = nodes[i]
            signature = tuple(table // 2**(2*(x==1)*bit+(y==1)*bit) % 2 for bit in (0, 1))
            if time > 1:
                core += 1
                signatures.add(signature)
            else:
                leaves.add(signature)
    return core, len(nodes)-core-len(leaves-signatures)


def audit(state, record, kind, seed):
    n = len(state[0])
    core, spare = counts(*state)
    if core>16 or spare<n-19:
        raise EvidenceError("causal cone bound")
    path, switch = record["edits"], record["switch"]
    if type(path) is not list or len(path)>8*n+35:
        raise EvidenceError("fixed-width length")
    original = history(*state)
    digest = sha256()
    blank = None
    protected = 0
    confirmation = None
    for step in range(len(path)+1):
        if step:
            edit = path[step-1]
            if type(edit) is not int or not 0 <= edit < 2*n*n+14*n-4:
                raise EvidenceError("invalid mutation ordinal")
            state = change(*state, edit)
        publication, gate, success = measure(*state)
        if protected & ~success:
            raise EvidenceError("vetoed transition")
        protected = gate & success
        if switch is None or step <= switch:
            check_replay(history(*state), original, "same actions before clearing")
        if switch is not None and step>=switch and blank is None:
            check_replay(gate, 0, "gate silence")
        if not any(state[1]) and not any(any(cell) for cell in state[0]):
            if switch is not None and step>switch:
                blank = step
        if blank is not None and step<len(path):
            check_replay(publication, 0, "release during rebuild")
        if success==65535:
            check_replay(step, len(path), "first perfect candidate")
            confirmation = step
        for value in (publication, gate, success):
            digest.update(value.to_bytes(2, "little"))
    if spare>=2 and confirmation is None:
        raise EvidenceError("missing required path")
    if path and (type(switch) is not int or not 1<=switch<len(path)):
        raise EvidenceError("missing socket switch")
    check_replay(record, dict(kind=kind, seed=seed, size=n, core=core, spare=spare, edits=path,
                              switch=switch, blank=blank, confirmation=confirmation,
                              sha256=digest.hexdigest()), "fixed-width certificate")


def verify(report):
    rows = report["witnesses"]
    check_replay(report, dict(protocol("active-cell-width"), witnesses=rows), "fixed width")
    check_replay(len(rows), 1024, "all starts")
    groups = read_validation(ROOT / "results/active-cell-protection.json.gz")["groups"]
    for index, row in enumerate(rows):
        group, seed = divmod(index, 256)
        kind = ("random", "tree", "internal", "internal")[group]
        audit(initial(group, seed, groups), row, kind, seed)
    return len(rows)
