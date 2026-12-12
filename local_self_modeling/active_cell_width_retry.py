"""Alternative path search on exactly the censored directed frontiers."""

from functools import partial
from hashlib import sha256
from random import Random

from .active_cell_detours import pulse
from .active_cell_detours_reference import measure
from .active_cell_width_residual import witness
from .active_cell_width_residual_reference import audit
from .active_cells import variant
from .active_cells_reference import change
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation

STUDY = "active-cell-width-retry"


def search(initial, index):
    n = len(initial[0])
    attempts = []
    for trial in range(64):
        rng = Random(256*index+trial)
        state = initial
        values = pulse(state)
        moves = []
        proposals = bytearray()
        for _ in range(256):
            move = rng.randrange(2*n*n+14*n-4)
            proposals.append(move)
            child = variant(*state, move)
            candidate = pulse(child)
            if values[1] & values[2] & ~candidate[2]:
                continue
            moves.append(move)
            state, values = child, candidate
            if not values[0] or values[2] == 65535:
                break
        attempts.append([len(proposals), sha256(proposals).hexdigest()])
        if not values[0] or values[2] == 65535:
            return moves, attempts
    return None, attempts


def replay(initial, index):
    n = len(initial[0])
    choices = range(n*(2*(n+3)+4)+4*(n-1))
    records = []
    for trial in range(64):
        nodes, ports = initial
        rng = Random((index << 8)+trial)
        digest = sha256()
        log = []
        for k in range(1, 257):
            _, gate, success = measure(nodes, ports)
            ordinal = rng.choice(choices)
            digest.update(bytes([ordinal]))
            candidate = change(nodes, ports, ordinal)
            issued, _, solved = measure(*candidate)
            required = gate & success
            if required & solved == required:
                nodes, ports = candidate
                log.append(ordinal)
                if issued==0 or solved==65535:
                    records.append([k, digest.hexdigest()])
                    return log, records
        records.append([256, digest.hexdigest()])
    return None, records


def cases():
    data = ROOT / "results"
    groups = read_validation(data / "active-cell-protection.json.gz")["groups"]
    unmatched = read_validation(data / "active-cell-width-residual.json.gz")["routes"]
    return [groups[0 if r["size"]==5 else 5]["runs"][r["seed"]]
            for r in unmatched if r["outcome"]=="unknown"]


def evidence():
    route = read_validation(ROOT / "results/active-cell-reset.json.gz")["routes"][0]
    assembly = route["edits"][route["reset"]:]
    rows = [witness(row["seed"], row["cells"], row["outputs"], assembly, partial(search, index=i))
            for i, row in enumerate(cases())]
    return dict(protocol(STUDY), routes=rows)


def verify(report):
    starts = cases()
    check_replay(len(starts), 6, "censored sources")
    check_replay(report, dict(protocol(STUDY), routes=report["routes"]), "retry")
    check_replay(len(report["routes"]), 6, "every retry")
    for i, row in enumerate(starts):
        audit(row, report["routes"][i], partial(replay, index=i))
    return len(starts)
