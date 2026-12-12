"""Construct fixed-width overwrite paths by freeing two first-tick duplicates."""

from hashlib import sha256
from random import Random
from struct import pack

from .active_cell_detours import pulse
from .active_cells import variant
from .evidence import EvidenceError
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def sources():
    for kind in ("random", "tree"):
        for seed in range(256):
            rng = Random(seed)
            cells = [[rng.randrange(25), rng.randrange(25), rng.randrange(16)] for _ in range(21)]
            ports = [rng.randrange(21) for _ in range(4)]
            if kind == "tree":
                for i in range(15):
                    cells[i][:2] = [4+(j if j<16 else 16+(j-16)%5) for j in (2*i+1, 2*i+2)]
                cells[15][:2] = [23, 24]
                ports = [16, 17, 15, 0]
            yield kind, seed, cells, ports
    for group in read_validation(ROOT / "results/active-cell-protection.json.gz")["groups"]:
        if group["rule"] == "internal":
            for row in group["runs"]:
                yield "internal", row["seed"], row["cells"], row["outputs"]


def sharing(cells, ports):
    core = {ports[2]}
    level = {ports[3]}
    for _ in range(4):
        core |= level
        level = {v-4 for i in level for v in cells[i][:2] if v>=4}
    needed = {ports[0], ports[1]} | {v-4 for i in core for v in cells[i][:2] if v>=4}
    signatures = []
    for left, right, table in cells:
        addr = 2*(left==1)+(right==1)
        signatures.append((table & 1, (table >> addr) & 1))
    representatives = {}
    for i in sorted(core | needed, key=lambda j: (j not in core, j)):
        representatives.setdefault(signatures[i], i)
    free = sorted(set(range(len(cells))) - core - set(representatives.values()))
    return core, free, [representatives.get(s) for s in signatures], signatures[ports[0]]


def construction(cells, ports, assembly):
    n = len(cells)
    core, free, rep, signature = sharing(cells, ports)
    if len(free)<2:
        return
    a, b = free[:2]
    for i in sorted(core):
        for field, x in enumerate(cells[i][:2]):
            if x>=4 and x-4 in (a, b):
                yield i, field, 4+rep[x-4]
    for field in (0, 1):
        if ports[field] in (a, b):
            yield n, field, rep[ports[field]]
    for i, values in [(a, (0, 0, 1)), (b, (1, 4+a, signature[0]+4*signature[1]))]:
        for field, value in enumerate(values):
            yield i, field, value
    yield n, 0, b
    yield "switch"
    for i in range(n):
        if i not in (a, b):
            for field in (2, 0, 1):
                yield i, field, 0
    # Release is still on an original core node, now identically zero.
    for i in (a, b):
        for field in range(3):
            yield i, field, 0
    for field in range(4):
        yield n, field, 0
    yield "blank"
    for move in assembly:
        if move >= 100:
            field, choice = divmod(move-100, 4)
            yield n, field, choice+1
        else:
            i, offset = divmod(move, 20)
            field, option = divmod(offset, 8)
            if field == 2:
                yield i, field, 1 << option, True
            else:
                yield i, field, option+1


def encode(state, item):
    cells, ports = state
    n = len(cells)
    i, field, value = item[:3]
    stride = 2*n+10
    old = ports[field] if i==n else cells[i][field]
    if i<n and field==2:
        difference = old ^ value if len(item)==3 else value
        return [stride*i+2*(n+3)+j for j in range(4) if difference >> j & 1]
    if old==value:
        return []
    offset = stride*n+(n-1)*field if i==n else stride*i+(n+3)*field
    return [offset+value-int(value>old)]


def witness(source, assembly):
    kind, seed, cells, ports = source
    core, free, _, _ = sharing(cells, ports)
    state = tuple(map(tuple, cells)), tuple(ports)
    values = pulse(state)
    digest = sha256(pack("<3H", *values))
    path = []
    markers = dict(switch=None, blank=None)
    for item in construction(cells, ports, assembly):
        if values[2]==65535:
            break
        if isinstance(item, str):
            markers[item] = len(path)
            continue
        for move in encode(state, item):
            state = variant(*state, move)
            after = pulse(state)
            if values[1] & values[2] & ~after[2]:
                raise EvidenceError("illegal overwrite path")
            path.append(move)
            digest.update(pack("<3H", *after))
            values = after
            if values[2]==65535:
                break
    if values[2]!=65535 and (len(free)>=2 or len(cells)>=21):
        raise EvidenceError("missing fixed-width winner")
    return dict(kind=kind, seed=seed, size=len(cells), core=len(core), spare=len(free),
                edits=path, sha256=digest.hexdigest(), confirmation=len(path) if values[2]==65535 else None,
                **markers)


def evidence():
    route = read_validation(ROOT / "results/active-cell-reset.json.gz")["routes"][0]
    assembly = route["edits"][route["reset"]:]
    return dict(protocol("active-cell-width"), witnesses=[witness(s, assembly) for s in sources()])
