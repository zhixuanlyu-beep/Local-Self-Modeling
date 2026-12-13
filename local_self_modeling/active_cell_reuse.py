"""Recover two temporal functions, not necessarily two unused nodes."""

from hashlib import sha256
from itertools import product
from random import Random
from struct import pack

from .active_cell_width import encode, pulse, variant
from .evidence import EvidenceError
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def sources():
    for n in (19, 20):
        for seed in range(256):
            rng = Random(seed)
            cells = [[rng.randrange(n+4), rng.randrange(n+4), rng.randrange(16)] for _ in range(n)]
            yield "random", seed, cells, [rng.randrange(n) for _ in range(4)]
    for seed, (mixed, socket, x, y, z) in enumerate(product(range(2), (0, 1, 16, 17, 18), *([range(4)]*3))):
        def child(index):
            return 4 + (index if index<16 else 16+(index-16)%3)
        cells = [[child(2*i+1), child(2*i+2), 9 if i==1 and mixed else 6] for i in range(15)]
        cells.append([20, 21, 6])
        cells.extend([1, 0, (f&1)+2*(f&2)] for f in (x, y, z))
        yield "tree", seed, cells, [socket, 18, 15, 0]
    for group in read_validation(ROOT / "results/active-cell-protection.json.gz")["groups"]:
        if group["rule"] == "internal":
            for r in group["runs"]:
                yield "internal", r["seed"], r["cells"], r["outputs"]


def signature(node):
    a, b, t = node
    return (t & 1) + 2*((t >> (2*(a==1)+(b==1))) & 1)


def layout(cells, ports):
    functions = list(map(signature, cells))
    core = {ports[2]}
    layer = {ports[3]}
    for _ in range(3 if functions[ports[2]]==3 else 4):
        core.update(layer)
        layer = {x-4 for i in layer for x in cells[i][:2] if x>=4}
    uses = {ports[0], ports[1]} | {x-4 for i in core for x in cells[i][:2] if x>=4}
    interior = {}
    for i in sorted(core):
        interior.setdefault(functions[i], i)
    outside = {}
    for i in sorted(uses-core):
        if functions[i] not in interior:
            outside.setdefault(functions[i], i)
    free = sorted(set(range(len(cells)))-core-set(outside.values()))
    return functions, core, interior, outside, free


def choose(cells, ports):
    fs, core, inside, leaves, free = layout(cells, ports)
    f = fs[ports[0]]
    if len(free)>=2:
        return "two-free"
    if free:
        if f in (0, 2):
            return "direct"
        if 3 in leaves:
            return "one-clock"
        if f in leaves:
            return "reuse-socket"
        if 0 in leaves and 3 in inside and inside[3] != ports[2]:
            return "delayed"
        if f==3 and 1 in leaves and 2 in leaves:
            return "paired"
    if not free and len(core)==16 and set(inside)=={0} and len(leaves)==3:
        return ("root", "reuse-socket", "reuse-socket", "paired")[f]
    return "unresolved"


def prefix(cells, ports, branch):
    n = len(cells)
    fs, core, inside, leaves, free = layout(cells, ports)
    f = fs[ports[0]]
    rep = inside | leaves
    for i in sorted(core):
        for k, x in enumerate(cells[i][:2]):
            if x>=4 and x-4 in free:
                yield i, k, 4+rep[fs[x-4]]
    for k in (0, 1):
        if ports[k] in free:
            yield n, k, rep[fs[ports[k]]]

    def write(i, x, y, table):
        yield i, 0, x
        yield i, 1, y
        yield i, 2, table

    def leaf(i, other, gated):
        # Keep one receipt input throughout. First project onto that input,
        # including when both old inputs read the receipt.
        left = cells[i][0]==1
        high = fs[i]==2
        copy = 12 if left else 10
        yield i, 2, copy if high else 15-copy
        yield i, int(left), other
        if gated:
            yield i, 2, (4 if left else 2) if high else 1

    if branch=="paired":
        yield from leaf(leaves[1], 0, False)
        yield from leaf(leaves[2], 0, False)
        b = free[0] if free else leaves[3]
        if not free:
            yield b, 2, 15
        yield from write(b, 4+leaves[1], 4+leaves[2], 1)
    elif branch=="root":
        b = ports[3]
    elif branch=="direct":
        b = free[0]
        yield from write(b, 1, 0, 4 if f==2 else 0)
    else:
        if branch=="delayed":
            a = leaves[0]
            yield a, 2, 0
            yield from write(a, 4+a, 4+inside[3], 14)
        elif branch=="one-clock" or not free:
            a = leaves[3]
            yield a, 2, 15
        else:
            a = free[0]
            yield from write(a, 0, 0, 1)
        if branch=="reuse-socket":
            b = leaves[f]
            yield from leaf(b, 4+a, True)
        else:
            b = free[-1]
            yield from write(b, 1, 4+a, (f&1)+2*(f&2))
    yield n, 0, b


def witness(source, assembly, choose=choose, prefix=prefix, minimum=19):
    kind, seed, cells, ports = source
    n = len(cells)
    state = tuple(map(tuple, cells)), tuple(ports)
    current = pulse(state)
    digest = sha256(pack("<3H", *current))
    moves = []
    branch = choose(cells, ports)
    switch = blank = None

    def apply(item):
        nonlocal state, current
        for move in encode(state, item):
            if current[2]==65535:
                return
            state = variant(*state, move)
            updated = pulse(state)
            if current[1] & current[2] & ~updated[2]:
                raise EvidenceError(f"lost protected success in {branch} at {kind} {seed}")
            moves.append(move)
            digest.update(pack("<3H", *updated))
            current = updated

    if current[2]==65535:
        branch = "perfect"
    elif branch!="unresolved":
        for item in prefix(cells, ports, branch):
            apply(item)
        switch = len(moves)
        if current[1]:
            raise EvidenceError("gate still active")
        if branch=="mixed-root":
            # Preserve first-tick release until no other table entry can fire.
            x, y, t = state[0][ports[2]]
            apply((ports[2], 2, t & (1 | (1 << (2*(x==1)+(y==1))))))
        apply((ports[2], 2, 0))
        for i in range(n):
            for k in range(3):
                apply((i, k, 0))
        for k in range(4):
            apply((n, k, 0))
        if current[2]!=65535:
            blank = len(moves)
            for m in assembly:
                if m>=100:
                    field, choice = divmod(m-100, 4)
                    apply((n, field, choice+1))
                else:
                    i, offset = divmod(m, 20)
                    field, choice = divmod(offset, 8)
                    apply((i, field, 1<<choice, True) if field==2 else (i, field, choice+1))
    if current[2]!=65535 and (n>=minimum or branch!="unresolved"):
        raise EvidenceError("missing winner")
    return dict(kind=kind, seed=seed, size=n, branch=branch, switch=switch, blank=blank,
                edits=moves, sha256=digest.hexdigest(), confirmation=len(moves) if current[2]==65535 else None)


def evidence():
    r = read_validation(ROOT / "results/active-cell-reset.json.gz")["routes"][0]
    return dict(protocol("active-cell-reuse"), witnesses=[witness(s, r["edits"][r["reset"]:]) for s in sources()])
