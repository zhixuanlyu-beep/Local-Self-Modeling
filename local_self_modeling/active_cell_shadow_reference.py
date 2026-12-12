"""Scalar histories at the two-cell switch and local checks at every step."""

from hashlib import sha256

from .active_cell_detours_reference import measure
from .active_cells_reference import change
from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def history(nodes, ports):
    def tick(old, bit=0, query=0, goal=0):
        values = [0, bit, query, goal, *old]
        return [t // 2**(2*values[x]+values[y]) % 2 for x, y, t in nodes]

    socket, route, release, action = ports
    result = []
    for body in ((0, 0), (0, 1), (1, 0), (1, 1)):
        memory = [0]*len(nodes)
        probes = []
        commands = []
        for _ in range(2):
            port, command = memory[socket], memory[route]
            bit = int(body[port] == command)
            probes.append((port, command, bit))
            memory = tick(memory, bit)
            if memory[release]:
                for q in range(2):
                    state = tick(tick(memory, query=q), query=q)
                    for g in range(2):
                        commands.append(tick(state, goal=g)[action])
                break
        result.append((probes, commands))
    return result


def audit(row, record):
    n = len(row["cells"])
    size = n+2
    padded = row["cells"] + [[0, 0, 0], [0, 0, 0]]
    state = padded, row["outputs"]
    zero = [[0, 0, 0]]*size, [0]*4
    original = history(row["cells"], row["outputs"])
    moves = record["edits"]
    if not isinstance(moves, list) or len(moves) > 6*n+38:
        raise EvidenceError("witness length")
    digest = sha256()
    published, signal, solved = measure(*state)
    switch = blank = None
    for i in range(len(moves)+1):
        if i:
            move = moves[i-1]
            if type(move) is not int or not 0 <= move < size*(2*size+10)+4*(size-1):
                raise EvidenceError("bad proposal")
            protected = solved & signal
            state = change(*state, move)
            published, signal, solved = measure(*state)
            if protected & ~solved:
                raise EvidenceError("lost a protected success")
        if switch is None:
            check_replay(history(*state), original, "unchanged probe and deployment history")
            if state[1][0] == n+1:
                switch = i
                check_replay(signal, 0, "silent replacement socket")
        if state == zero:
            blank = i
        if switch is not None and blank is None:
            check_replay(signal, 0, "no selection while clearing")
        if blank is not None and i<len(moves):
            check_replay(published, 0, "no release while assembling")
        check_replay(solved == 65535, i == len(moves), "first perfect program")
        for word in (published, signal, solved):
            digest.update(word.to_bytes(2, "little"))
    check_replay(record, dict(seed=row["seed"], size=n, edits=moves, switch=switch,
                              blank=blank, sha256=digest.hexdigest()), "shadow path")


def verify(report):
    expected = [[f, a, b, q, [f >> a & 1] + [0]*(2+(b is not None))]
                for f in range(4) for a in range(2) for b in (None, 0, 1) for q in range(2)]
    routes = report["witnesses"]
    check_replay(report, dict(protocol("active-cell-shadow"), signatures=expected, witnesses=routes),
                 "local signatures")
    check_replay(len(routes), 512, "complete endpoint set")
    groups = read_validation(ROOT / "results/active-cell-protection.json.gz")["groups"]
    for index, record in enumerate(routes):
        audit(groups[0 if index<256 else 5]["runs"][index%256], record)
    return len(routes)
