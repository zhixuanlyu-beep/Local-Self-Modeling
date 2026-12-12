"""Layer-by-layer replay using independently enumerated port updates."""

from hashlib import sha256

from .active_cells_reference import ACT, BODY, PULSES, TARGET, WORD, change, tick
from .active_cell_width_reference import counts
from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def responses(nodes, wires):
    a, b = PULSES["standard"]
    x, command, release, output = wires
    first = tick(nodes, [0]*len(nodes), WORD-a, 0, 0)
    reply = WORD ^ first[command] ^ a ^ ((a ^ b) & first[x])
    second = tick(nodes, first, reply, 0, 0)
    valid = first[release] | second[release]
    if not valid:
        return (0, 0, 0)
    frozen = [v ^ ((u ^ v) & first[release]) for u, v in zip(first, second)]
    late = tick(nodes, tick(nodes, frozen, 0, ACT, 0), 0, ACT, 0)
    action = tick(nodes, late, 0, 0, TARGET)[output]
    return valid, valid & late[x], valid & ~(action ^ TARGET ^ BODY)


def frontier(start):
    if responses(*start)[0] == 0:
        return [], 0
    n = len(start[0])
    seen = {bytes(sum(start[0], start[1]))}
    layer = [(start, [])]
    tested = 0
    while layer:
        following = []
        for state, trace in layer:
            _, gate, wins = responses(*state)
            for k in range(n*(2*(n+3)+4)+4*(n-1)):
                if tested >= 2**16:
                    return None, tested
                tested += 1
                cells, outputs = change(*state, k)
                key = bytes(sum(cells, outputs))
                if key in seen:
                    continue
                ready, _, mask = responses(cells, outputs)
                if mask & (wins & gate) != wins & gate:
                    continue
                if not ready or mask == WORD:
                    return trace+[k], tested
                seen.add(key)
                following.append(((cells, outputs), trace+[k]))
        layer = following
    return None, tested


def audit(row, record, search=frontier):
    state = row["cells"], row["outputs"]
    n = len(state[0])
    prefix, count = search(state)
    fields = dict(size=n, seed=row["seed"], tested=count)
    if prefix is None:
        check_replay(record, dict(fields, outcome="unknown"), "censored start")
        return
    moves = record["edits"]
    check_replay(moves[:len(prefix)], prefix, "first directed exit")
    blank = None
    digest = sha256()
    protected = 0
    for step in range(len(moves)+1):
        if step:
            k = moves[step-1]
            if type(k) is not int or not 0<=k<2*n*n+14*n-4:
                raise EvidenceError("invalid edit")
            state = change(*state, k)
        ready, gate, wins = responses(*state)
        if protected & ~wins:
            raise EvidenceError("lost protected tasks")
        protected = gate & wins
        if not any(any(node) for node in state[0]) and not any(state[1]):
            blank = step
        if len(prefix)<=step<len(moves):
            check_replay(ready, 0, "timeout until last edit")
        check_replay(wins==WORD, step==len(moves), "first winner")
        for value in (ready, gate, wins):
            digest.update(value.to_bytes(2, "little"))
    if len(prefix)<len(moves) and blank is None:
        raise EvidenceError("missing blank")
    check_replay(record, dict(fields, outcome="reset" if blank is not None else "direct",
                              edits=moves, depth=len(prefix), blank=blank, sha256=digest.hexdigest()), "path")


def verify(report):
    groups = read_validation(ROOT / "results/active-cell-protection.json.gz")["groups"]
    sources = [r for i in (0, 5) for r in groups[i]["runs"] if counts(r["cells"], r["outputs"])[1]<2]
    routes = report["routes"]
    check_replay(report, dict(protocol("active-cell-width-residual"), routes=routes), "residual")
    check_replay(len(routes), len(sources), "all unmatched starts")
    for row, record in zip(sources, routes):
        audit(row, record)
    return len(sources)
