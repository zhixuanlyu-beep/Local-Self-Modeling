"""Independent breadth-first reconstruction of the directed frontier."""

from collections import deque
from hashlib import sha256

from .active_cell_detours_reference import measure
from .active_cells_reference import change
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def explore(row):
    initial = row["cells"], row["outputs"]
    seen = {bytes(sum(initial[0], [])+initial[1])}
    queue = deque([(initial, [])])
    while queue:
        state, path = queue.popleft()
        _, gate, successes = measure(*state)
        check_replay(successes.bit_count(), 14, "plateau")
        for move in range(116):
            child = change(*state, move)
            code = bytes(sum(child[0], [])+child[1])
            if code in seen:
                continue
            candidate = measure(*child)[2]
            if (gate & successes) & ~candidate:
                continue
            if candidate.bit_count() != 14:
                return dict(outcome="winner" if candidate == 65535 else "retreat",
                            edits=path+[move], receipts=candidate)
            seen.add(code)
            if len(seen) > 65536:
                return dict(outcome="unknown")
            queue.append((child, path+[move]))
    return dict(outcome="closed", size=len(seen), sha256=sha256(b"".join(sorted(seen))).hexdigest())


def verify(report):
    groups = read_validation(ROOT / "results/active-cell-receipts.json.gz")["groups"]
    expected = []
    for group in groups[1:3]:
        for row in group["runs"]:
            if row["score"] == 14:
                result = explore(row)
                expected.append(dict(rule=group["rule"], seed=row["seed"], **result))
                if result["outcome"] == "closed":
                    break
        if expected and expected[-1]["outcome"] == "closed":
            break
    check_replay(report, dict(protocol("active-cell-overwrite"), searches=expected), "directed exits")
    return len(expected)
