"""Independent DFS with explicit Python port updates and path checks."""

from hashlib import sha256

from .active_cells import variant
from .active_cells_reference import ACT, BODY, PULSES, TARGET, WORD, tick
from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def receipt_mask(nodes, wires):
    a, b = PULSES["standard"]
    first = tick(nodes, (0,)*5, WORD ^ a, 0, 0)
    port, cmd, release, output = wires
    pulse = WORD ^ first[cmd] ^ (a ^ ((a ^ b) & first[port]))
    second = tick(nodes, first, pulse, 0, 0)
    frozen = [y ^ ((x ^ y) & first[release]) for x, y in zip(first, second)]
    hidden = tick(nodes, tick(nodes, frozen, 0, ACT, 0), 0, ACT, 0)
    command = tick(nodes, hidden, 0, 0, TARGET)[output]
    return frozen[release] & ~(command ^ BODY ^ TARGET)


def closed_component(start, required):
    seen = {start}
    stack = [start]
    while stack:
        state = stack.pop()
        for move in range(115, -1, -1):
            candidate = variant(*state, move)
            if candidate in seen:
                continue
            successes = receipt_mask(*candidate)
            if successes & required != required:
                continue
            if successes != required:
                raise EvidenceError("component has an improving exit")
            seen.add(candidate)
            if len(seen) > 65536:
                raise EvidenceError("component exceeds registered limit")
            stack.append(candidate)
    return seen


def verify(report):
    # The first registered seed already closes. Require exactly that certificate.
    source = read_validation(ROOT / "results/active-cell-receipts.json.gz")["groups"][1]
    row = next(r for r in source["runs"] if r["score"] == 14)
    start = tuple(map(tuple, row["cells"])), tuple(row["outputs"])
    required = receipt_mask(*start)
    check_replay(required.bit_count(), 14, "source successes")
    check_replay(len(report["searches"]), 1, "first closed component")
    path = report["searches"][0]["from_blank"]
    state = ((0, 0, 0),)*5, (0,)*4
    for move in path:
        if type(move) is not int or not 0 <= move < 116 or receipt_mask(*state):
            raise EvidenceError("invalid blank construction")
        state = variant(*state, move)
    check_replay(state, start, "blank endpoint")
    seen = closed_component(start, required)
    digest = sha256()
    for cells, outputs in sorted(seen):
        for cell in cells:
            digest.update(bytes(cell))
        digest.update(bytes(outputs))
    expected = dict(seed=row["seed"], rule="veto", mask=required, outcome="closed",
                    from_blank=path, size=len(seen), sha256=digest.hexdigest())
    check_replay(report, dict(protocol("active-cell-components"), searches=[expected]), "closed graph")
    return 116*len(seen)
