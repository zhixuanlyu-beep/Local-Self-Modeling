"""First-only release clock and grafting a second-tick subtree."""

from itertools import product
from random import Random

from . import active_cell_reuse as reuse
from .active_cell_width import encode, variant
from .evidence import EvidenceError
from .joint_emergence import ROOT, protocol
from .validation import read_validation

STUDY = "active-cell-second-tick"


def sources():
    def random_program(seed):
        rng = Random(seed)
        cells = [[rng.randrange(22), rng.randrange(22), rng.randrange(16)] for _ in range(18)]
        return cells, [rng.randrange(18) for _ in range(4)]
    for seed in range(256):
        yield "random", seed, *random_program(seed)
    for i, (seed, a, b, socket) in enumerate(product(range(16), range(4), range(4), (0, 1, 16, 17))):
        cells, _ = random_program(seed)
        for j in range(7):
            cells[j] = [5+2*j, 6+2*j, 9 if j==1 else 6]
        for j in range(7, 15):
            cells[j][:2] = [1, 20+(j-7)%2]
        cells[15] = [20, 21, 6]
        for j, f in enumerate((a, b)):
            cells[16+j] = [1, 0, (f&1)+2*(f&2)]
        yield "tree", i, cells, [socket, 17, 15, 0]
    for group in read_validation(ROOT / "results/active-cell-protection.json.gz")["groups"]:
        if group["rule"]=="internal":
            for row in group["runs"]:
                yield "internal", row["seed"], row["cells"], row["outputs"]


def choose(cells, ports):
    prior = reuse.choose(cells, ports)
    if prior!="unresolved":
        return prior
    fs, core, inner, leaves, free = reuse.layout(cells, ports)
    if free and leaves:
        return "follower"
    if len(leaves)>=2:
        if any(not ((g^fs[ports[0]]) & ~fs[ports[2]]) for g in leaves):
            return "shared-follower"
        if len(core)>=15 and set(inner)=={0}:
            return "root"
        if len(core)==16 and len(inner)==2:
            if fs[ports[2]] in (1, 2):
                return "mixed-root"
            if fs[ports[2]]==0:
                return "graft"
    return "unresolved"


def program_leaf(i, cells, source, row):
    # Output the initial signature if source=0, the chosen row otherwise.
    f = reuse.signature(cells[i])
    right = cells[i][0]!=1
    project = (0, 5, 10, 15) if right else (0, 3, 12, 15)
    yield i, 2, project[f]
    yield i, int(right), 1
    yield i, int(not right), 4+source
    table = f+4*row if right else (f&1)+2*(f&2)+2*(row&1)+4*(row&2)
    yield i, 2, table


def graft(cells, ports):
    fs, core, inner, leaves, _ = reuse.layout(cells, ports)
    # Only level-three children can be replaced at time two.
    parents = [ports[3]]
    for _ in range(2):
        parents = [addr-4 for i in parents for addr in cells[i][:2]]
    locations = [(i, k, x-4) for i in parents for k,x in enumerate(cells[i][:2])]
    rows = {}
    for _, _, j in locations:
        a, b, table = cells[j]
        def word(first, second):
            def read(addr):
                if addr>=4:
                    return (fs[addr-4] >> first)&1
                return second if addr==1 else 0
            return (table >> (2*read(a)+read(b))) & 1
        rows[j] = [word(r, 0)+2*word(r, 1) for r in (0, 1)]
    for parent, side, j in locations:
        if sum(fs[i]==fs[j] for i in core)==1:
            continue
        for other in rows:
            if j!=other and rows[j]==rows[other]:
                return [(parent, side, 4+other)]
        for r, value in enumerate(rows[j]):
            if value in leaves:
                leaf = leaves[value]
                control = (inner | leaves)[2-r]
                return [*program_leaf(leaf, cells, control, rows[j][1-r]), (parent, side, 4+leaf)]
    raise EvidenceError("uncovered second-tick functions")


def prefix(cells, ports, mode):
    n = len(cells)
    if mode=="graft":
        for item in graft(cells, ports):
            yield item
            for move in encode((cells, ports), item):
                cells, ports = variant(tuple(map(tuple, cells)), tuple(ports), move)
        next_mode = choose(cells, ports)
        if next_mode in ("unresolved", "graft"):
            raise EvidenceError("graft did not free a position")
        yield from prefix(cells, ports, next_mode)
    elif mode in ("follower", "shared-follower"):
        fs, core, inner, leaves, free = reuse.layout(cells, ports)
        f = fs[ports[0]]
        if free:
            b = free[0]
            reps = inner | leaves
            for i in sorted(core):
                for k, x in enumerate(cells[i][:2]):
                    if x==4+b:
                        yield i, k, 4+reps[fs[b]]
            for k in (0, 1):
                if ports[k]==b:
                    yield n, k, reps[fs[b]]
        else:
            b = next(i for g, i in leaves.items() if not ((g^f) & ~fs[ports[2]]))
        a = next(i for i in leaves.values() if i!=b)
        yield from program_leaf(a, cells, ports[2], 3)
        if free:
            yield b, 0, 1
            yield b, 1, 4+a
            yield b, 2, (f&1)+2*(f&2)
        else:
            yield from program_leaf(b, cells, a, 0)
        yield n, 0, b
    else:
        yield from reuse.prefix(cells, ports, "root" if mode=="mixed-root" else mode)


def evidence():
    route = read_validation(ROOT / "results/active-cell-reset.json.gz")["routes"][0]
    assembly = route["edits"][route["reset"]:]
    return dict(protocol(STUDY), witnesses=[reuse.witness(s, assembly, choose, prefix, 18) for s in sources()])
