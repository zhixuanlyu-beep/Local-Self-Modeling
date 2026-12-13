"""Independent continued controls via lexical bit masks and direct proposal decoding."""

from hashlib import sha256

from .active_cell_detours_reference import measure
from .active_cell_shadow_reference import history
from .active_cell_width_residual_reference import change, responses
from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def proposals(index, degree):
    seed = index ^ 15111065706836454659
    count = 0
    while True:
        count += 1
        x = (seed + count*11400714819323198485) % (1 << 64)
        x = ((x ^ x >> 30)*13787848793156543929) % (1 << 64)
        x = ((x ^ x >> 27)*10723151780598845931) % (1 << 64)
        x ^= x >> 31
        if x >= (1 << 64) % degree:
            yield x % degree


def audit_departure(start, edits):
    cells, ports = start
    state = cells + [[0, 0, 0]]*(11-len(cells)), ports
    original = history(*state)
    if not isinstance(edits, list) or not 1<=len(edits)<=2*11+38:
        raise EvidenceError("departure length")
    for t, move in enumerate(edits):
        if type(move) is not int or not 0<=move<392:
            raise EvidenceError("invalid 11-cell proposal")
        _, gate, before = measure(*state)
        check_replay(before, 65535, "first departure")
        check_replay(history(*state), original, "unmodified perfect behavior")
        state = change(*state, move)
        _, _, after = measure(*state)
        if before & gate & ~after:
            raise EvidenceError("vetoed departure")
        if t == len(edits)-1:
            check_replay(gate, 0, "silence before loss")
            if after == 65535:
                raise EvidenceError("no departure")


def replay(start, index, full):
    n = len(start[0])
    degree = n*(2*(n+3)+4)+4*(n-1)
    _, selected, successes = responses(*start)
    check_replay(successes, 65535, "perfect source")
    state = start
    protect = successes if full else selected
    shell = [responses(*change(*state, k))[2] for k in range(degree)]
    counts = dict(perfect_neighbors=shell.count(65535), permitted_losses=sum(
        value!=65535 and value & protect == protect for value in shell))
    log = bytearray()
    first_loss = first_recovery = None
    good = commits = losses = recoveries = 0
    for step, move in zip(range(1, 4097), proposals(index, degree)):
        proposal = change(*state, move)
        _, selected, mask = responses(*proposal)
        selected &= mask
        if mask & protect == protect:
            if successes == 65535 and mask != 65535:
                losses += 1
                first_loss = first_loss or step
            if mask == 65535 and successes != 65535:
                recoveries += 1
                first_recovery = first_recovery or step
            state = proposal
            commits += 1
            successes = mask
            protect = mask if full else selected
        good += successes == 65535
        log.append(move)
        for value in (mask, selected, successes):
            log.extend(value.to_bytes(2, "little"))
    return dict(**counts, losses=losses, recoveries=recoveries, perfect_steps=good, commits=commits,
                first_loss=first_loss, first_recovery=first_recovery, sha256=sha256(log).hexdigest(),
                cells=state[0], outputs=state[1])


def verify(report):
    groups = read_validation(ROOT / "results/active-cell-receipts.json.gz")["groups"]
    winners = [(g["rule"], r) for g in groups for r in g["runs"] if r["confirmed"] is not None]
    rows = report["rows"]
    check_replay(report, dict(protocol("active-cell-continuation"), rows=rows), "continuation protocol")
    check_replay(len(rows), len(winners), "all perfect endpoints")
    for index, ((rule, row), actual) in enumerate(zip(winners, rows)):
        start = row["cells"], row["outputs"]
        audit_departure(start, actual["escape"])
        expected = dict(source=rule, seed=row["seed"], size=len(start[0]), escape=actual["escape"],
                        veto=replay(start, index, True), overwrite=replay(start, index, False))
        check_replay(actual, expected, f"continuation {index}")
    return len(rows)
