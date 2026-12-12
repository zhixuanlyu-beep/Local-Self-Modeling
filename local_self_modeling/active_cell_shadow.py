"""Two dormant cells can duplicate probe routing but disconnect retention."""

from hashlib import sha256
from itertools import product
from struct import pack

from .active_cell_detours import pulse
from .active_cells import variant
from .evidence import EvidenceError
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def signatures():
    records = []
    for f, first, second, query in product(range(4), range(2), (None, 0, 1), range(2)):
        clock = 0
        sequence = []
        table = (f & 1) | ((f & 2) << 1)
        probes = [first] if second is None else [first, second]
        for receipt in probes + [0, 0]:
            sequence.append((table >> (2*receipt+clock)) & 1)
            clock = 1
        records.append([f, first, second, query, sequence])
    return records


def changes(row, assembly):
    n = len(row["cells"])
    width = n+5
    stride = 2*width+4
    outputs = stride*(n+2)
    clock = stride*n
    replica = clock+stride
    socket, _, release, _ = row["outputs"]
    left, right, table = row["cells"][socket]
    yield clock+2*width
    yield replica
    yield replica+width+n+3
    hot = []
    for receipt in (0, 1):
        index = receipt*(2*(left == 1)+(right == 1))
        if table >> index & 1:
            hot.append(replica+2*width+2*receipt)
            yield hot[-1]
    yield outputs+n  # Last cell becomes the socket, replacing an original index.
    yield "switch"
    for i in [release] + [j for j in range(n) if j != release]:
        for bit in range(4):
            if row["cells"][i][2] >> bit & 1:
                yield stride*i+2*width+bit
    for i, node in enumerate(row["cells"]):
        for k in (0, 1):
            if node[k]:
                yield stride*i+width*k
    for k, selected in enumerate(row["outputs"]):
        if k and selected:
            yield outputs+k*(n+1)
    yield outputs
    yield from hot
    yield replica
    yield replica+width
    yield clock+2*width
    yield "blank"
    for move in assembly:
        if move >= 100:
            port, choice = divmod(move-100, 4)
            yield outputs + port*(n+1) + choice
        else:
            index, offset = divmod(move, 20)
            field, option = divmod(offset, 8)
            yield stride*index + width*field + option


def witness(row, assembly):
    state = tuple(map(tuple, row["cells"]))+((0, 0, 0),)*2, tuple(row["outputs"])
    current = pulse(state)
    digest = sha256(pack("<3H", *current))
    markers = dict(switch=None, blank=None)
    path = []
    for move in changes(row, assembly):
        if current[2] == 65535:
            break
        if isinstance(move, str):
            markers[move] = len(path)
            continue
        state = variant(*state, move)
        after = pulse(state)
        if current[1] & current[2] & ~after[2]:
            raise EvidenceError("overwrite veto")
        path.append(move)
        current = after
        digest.update(pack("<3H", *after))
    if current[2] != 65535:
        raise EvidenceError("missing winner")
    return dict(**markers, seed=row["seed"], size=len(row["cells"]), edits=path, sha256=digest.hexdigest())


def evidence():
    groups = read_validation(ROOT / "results/active-cell-protection.json.gz")["groups"]
    routes = read_validation(ROOT / "results/active-cell-reset.json.gz")["routes"]
    assembly = routes[0]["edits"][routes[0]["reset"]:]
    return dict(protocol("active-cell-shadow"), signatures=signatures(),
                witnesses=[witness(row, assembly) for group in groups if group["rule"] == "internal"
                           for row in group["runs"]])
