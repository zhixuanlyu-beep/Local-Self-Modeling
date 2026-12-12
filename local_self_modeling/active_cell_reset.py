"""Explicit proof paths via a silent release node and the all-zero program."""

from hashlib import sha256
from random import Random

from .active_cell_components import build_from_blank, sources
from .active_cell_detours import pulse
from .active_cells import variant
from .evidence import EvidenceError
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def clear(state):
    cells, outputs = state
    release = outputs[2]
    # First remove release ones. A trace that never released cannot read one
    # of those table entries. Once silent, the remaining sites are free.
    for i in (release, *(j for j in range(5) if j != release)):
        for bit in range(4):
            if cells[i][2] >> bit & 1:
                yield 20*i+16+bit
    for i, (left, right, _) in enumerate(cells):
        if left:
            yield 20*i
        if right:
            yield 20*i+8
    for i, port in enumerate(outputs):
        if port:
            yield 100+4*i


def route(index, row, assembly):
    initial = tuple(map(tuple, row["cells"])), tuple(row["outputs"])
    attempts = []
    for trial in range(64):
        rng = Random(256*index+trial)
        state = initial
        trace = [pulse(state)]
        edits = []
        proposals = bytearray()
        for _ in range(256):
            move = rng.randrange(116)
            proposals.append(move)
            child = variant(*state, move)
            result = pulse(child)
            _, gate, success = trace[-1]
            if gate & success & ~result[2]:
                continue
            edits.append(move)
            trace.append(result)
            state = child
            if not result[0] or result[2] == 65535:
                break
        attempts.append(dict(trial=trial, count=len(proposals), sha256=sha256(proposals).hexdigest()))
        if not trace[-1][0] or trace[-1][2] == 65535:
            break
    else:
        return dict(attempts=attempts, outcome="unresolved")
    silent = reset = None
    if not trace[-1][0]:
        silent = len(edits)
        clearing = list(clear(state))
        reset = silent+len(clearing)
        for move in clearing + assembly:
            state = variant(*state, move)
            trace.append(pulse(state))
            edits.append(move)
            if trace[-2][1] & trace[-2][2] & ~trace[-1][2]:
                raise EvidenceError("protected loss")
    if trace[-1][2] != 65535:
        raise EvidenceError("missing confirmation")
    return dict(attempts=attempts, outcome="reset" if reset is not None else "direct",
                edits=edits, trace=trace, silent=silent, reset=reset, confirmation=len(edits))


def evidence():
    group = read_validation(ROOT / "results/active-cell-receipts.json.gz")["groups"][1]
    winner = next(r for r in group["runs"] if r["score"] == 16)
    assembly = build_from_blank(winner)
    # Here the first input reads goal, so delay the second input instead.
    node = winner["outputs"][2]
    if winner["cells"][node][0] == 3:
        last = 20*node + 8 + winner["cells"][node][1]-1
        assembly.remove(last)
        assembly.append(last)
    return dict(protocol("active-cell-reset"), routes=[
        dict(rule=rule, seed=row["seed"], **route(index, row, assembly))
        for index, (rule, row) in enumerate(sources())])
