"""Try actual directed paths when first-tick compression is insufficient."""

from collections import deque
from hashlib import sha256
from struct import pack

from .active_cell_width import encode, pulse, sharing, sources, variant
from .evidence import EvidenceError
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def frontier(state):
    n = len(state[0])
    if pulse(state)[0] == 0:
        return [], 0
    queue = deque([(state, [])])
    seen = {state}
    tested = 0
    while queue:
        parent, path = queue.popleft()
        _, signal, solved = pulse(parent)
        for move in range(2*n*n+14*n-4):
            if tested == 65536:
                return None, tested
            tested += 1
            child = variant(*parent, move)
            if child in seen:
                continue
            published, _, accepted = pulse(child)
            if signal & solved & ~accepted:
                continue
            if not published or accepted == 65535:
                return path+[move], tested
            seen.add(child)
            queue.append((child, path+[move]))
    return None, tested


def witness(seed, cells, ports, assembly, search=frontier):
    n = len(cells)
    state = tuple(map(tuple, cells)), tuple(ports)
    prefix, tested = search(state)
    result = dict(size=n, seed=seed, tested=tested)
    if prefix is None:
        return dict(result, outcome="unknown")
    moves = []
    current = pulse(state)
    digest = sha256(pack("<3H", *current))

    def apply(move):
        nonlocal state, current
        state = variant(*state, move)
        values = pulse(state)
        if current[2] & current[1] & ~values[2]:
            raise EvidenceError("lost protected successes")
        moves.append(move)
        current = values
        digest.update(pack("<3H", *current))

    for move in prefix:
        apply(move)
    blank = None
    if not current[0]:
        release = state[1][2]
        for i in [release]+[j for j in range(n) if j!=release]:
            for k in (2, 0, 1):
                for move in encode(state, (i, k, 0)):
                    apply(move)
        for k in range(4):
            for move in encode(state, (n, k, 0)):
                apply(move)
        blank = len(moves)
        for move in assembly:
            if move < 100:
                i, offset = divmod(move, 20)
                field, alternative = divmod(offset, 8)
                apply(i*(2*n+10)+field*(n+3)+alternative)
            else:
                field, alternative = divmod(move-100, 4)
                apply(n*(2*n+10)+field*(n-1)+alternative)
    if current[2] != 65535:
        raise EvidenceError("missing winner")
    return dict(result, outcome="reset" if blank is not None else "direct", edits=moves,
                depth=len(prefix), blank=blank, sha256=digest.hexdigest())


def evidence():
    route = read_validation(ROOT / "results/active-cell-reset.json.gz")["routes"][0]
    assembly = route["edits"][route["reset"]:]
    rows = [witness(seed, cells, ports, assembly) for kind, seed, cells, ports in sources()
            if kind=="internal" and len(sharing(cells, ports)[1])<2]
    return dict(protocol("active-cell-width-residual"), routes=rows)
