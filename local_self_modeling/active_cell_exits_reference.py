"""Reconstruct the equal-score component and the earliest escape by port replay."""

from collections import deque
from hashlib import sha256

from .active_cell_components_reference import receipt_mask
from .active_cell_locks_reference import advance, enter, selection
from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def boundary(state):
    frozen = selection(*state) & receipt_mask(*state)
    for edit in range(116):
        value = receipt_mask(*advance(state, edit))
        if value.bit_count() <= 13 and value & frozen == frozen:
            nodes, ports = state
            return dict(cells=[list(c) for c in nodes], outputs=list(ports), protected=frozen,
                        move=edit, receipts=value)
    return None


def explore(start):
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        node, path = queue.popleft()
        for move in range(116):
            child = advance(node, move)
            if child in seen:
                continue
            score = receipt_mask(*child).bit_count()
            if score == 16:
                return dict(outcome="winner", edits=path+[move])
            if score == 15:
                raise EvidenceError("unexpected odd near-perfect score")
            if score == 14:
                seen.add(child)
                if len(seen) > 65536:
                    return dict(outcome="unknown")
                queue.append((child, path+[move]))
    digest = sha256()
    first = None
    for state in sorted(seen):
        for cell in state[0]:
            digest.update(bytes(cell))
        digest.update(bytes(state[1]))
        if first is None:
            first = boundary(state)
    return dict(outcome="closed", size=len(seen), sha256=digest.hexdigest(),
                entry_exit=boundary(start), component_exit=first)


def verify(report):
    evidence = ROOT / "results"
    groups = read_validation(evidence / "active-cell-receipts.json.gz")["groups"]
    paths = read_validation(evidence / "active-cell-locks.json.gz")
    prefix = enter(paths["prefix"][0]["from_blank"], groups[2]["runs"][2])
    veto = enter(paths["entry"], groups[1]["runs"][18])
    check_replay(report, dict(protocol("active-cell-exits"), prefix=explore(prefix),
                              veto=explore(veto)), "equal-score escape")
    return 2
