"""Check the expanded case split and all histories with scalar tasks."""

from random import Random

from .active_cell_reuse_reference import audit, classify, counts
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def sources():
    for index in range(1280):
        seed = index if index<256 else (index-256)//64
        rng = Random(seed)
        nodes = [[rng.choice(range(22)), rng.choice(range(22)), rng.choice(range(16))]
                 for _ in range(18)]
        if index<256:
            yield "random", seed, nodes, [rng.choice(range(18)) for _ in range(4)]
            continue
        k = index-256
        for i in range(7):
            nodes[i] = [2*i+5, 2*i+6, 6]
        nodes[1][2] = 9
        for i in range(7, 15):
            nodes[i][:2] = [1, 21-i%2]
        nodes[15] = [20, 21, 6]
        nodes[16] = [1, 0, (0, 1, 4, 5)[(k//16)%4]]
        nodes[17] = [1, 0, (0, 1, 4, 5)[(k//4)%4]]
        yield "tree", k, nodes, [(0, 1, 16, 17)[k%4], 17, 15, 0]
    groups = read_validation(ROOT / "results/active-cell-protection.json.gz")["groups"]
    for idx in (0, 5):
        for k, row in enumerate(groups[idx]["runs"]):
            yield "internal", k, row["cells"], row["outputs"]


def case(n, c, inner, outer, f, donor, release):
    base = classify(n, c, inner, outer, f, donor)
    if base!="unresolved":
        return base
    if n>c+len(outer) and outer:
        return "follower"
    if len(outer)<2:
        return "unresolved"
    busy = [r for r in (0, 1) if not release & (1<<r)]
    if any(all((g >> r)%2 == (f >> r)%2 for r in busy) for g in outer):
        return "shared-follower"
    if inner=={0} and c>=15:
        return "root"
    if c==16 and len(inner)==2 and busy:
        return "mixed-root" if len(busy)==1 else "graft"
    return "unresolved"


def branch(nodes, ports):
    return case(len(nodes), *counts(nodes, ports))


def verify(report):
    rows = report["witnesses"]
    check_replay(report, dict(protocol("active-cell-second-tick"), witnesses=rows), "second tick")
    check_replay(len(rows), 1792, "complete matrix")
    for source, row in zip(sources(), rows, strict=True):
        audit(source, row, branch, 18, 90)
    return len(rows)
