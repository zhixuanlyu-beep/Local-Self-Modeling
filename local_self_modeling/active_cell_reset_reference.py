"""Verify all prefix trials and every edge through silence, reset and repair."""

from hashlib import sha256
from random import Random

from .active_cell_detours_reference import measure
from .active_cells_reference import change
from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def attempt(index, number, row):
    state = row["cells"], row["outputs"]
    rng = Random(index*256 + number)
    log = [measure(*state)]
    proposals = []
    kept = []
    for _ in range(256):
        move = rng.choice(range(116))
        proposals.append(move)
        candidate = change(*state, move)
        values = measure(*candidate)
        if any(((log[-1][1] >> bit) & (log[-1][2] >> bit) & 1)
               and not (values[2] >> bit & 1) for bit in range(16)):
            continue
        state = candidate
        kept.append(move)
        log.append(values)
        if values[0] == 0 or values[2] == 65535:
            break
    info = dict(trial=number, count=len(proposals), sha256=sha256(bytes(proposals)).hexdigest())
    return state, log, kept, info


def audit(index, row, certificate, winner):
    attempts = []
    for number in range(64):
        state, trace, moves, info = attempt(index, number, row)
        attempts.append(info)
        if trace[-1][0] == 0 or trace[-1][2] == 65535:
            break
    else:
        return dict(outcome="unresolved", attempts=attempts)
    silent = reset = None
    if trace[-1][0] == 0:
        silent = len(moves)
        blank = ([[0, 0, 0]]*5, [0]*4)
        reset = silent if state == blank else None
        for move in certificate["edits"][silent:]:
            if type(move) is not int or not 0 <= move < 116:
                raise EvidenceError("invalid reset edit")
            check_replay(trace[-1], [0, 0, 0], "nonpublication until last edit")
            state = change(*state, move)
            moves.append(move)
            trace.append(measure(*state))
            if state == blank:
                reset = len(moves)
        if reset is None:
            raise EvidenceError("did not pass through blank")
        check_replay(state, (winner["cells"], winner["outputs"]), "designated frozen winner")
    check_replay(trace[-1][2], 65535, "confirmation")
    return dict(attempts=attempts, edits=moves, trace=trace, silent=silent, reset=reset,
                confirmation=len(moves), outcome="direct" if silent is None else "reset")


def verify(report):
    groups = read_validation(ROOT / "results/active-cell-receipts.json.gz")["groups"]
    winner = next(r for r in groups[1]["runs"] if r["score"] == 16)
    expected = []
    sources = [(group["rule"], row) for group in groups[1:3] for row in group["runs"] if row["score"] == 14]
    check_replay(len(report["routes"]), len(sources), "all 14-success endpoints")
    for i, (name, row) in enumerate(sources):
        fields = audit(i, row, report["routes"][i], winner)
        expected.append(dict(rule=name, seed=row["seed"], **fields))
    check_replay(report, dict(protocol("active-cell-reset"), routes=expected), "reset proofs")
    return len(expected)
