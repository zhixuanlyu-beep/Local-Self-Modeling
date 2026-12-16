"""Exact adaptive calibration cost under partially decoded body coordinates."""

from collections import Counter
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/transfer-cost.json"


def compatible(n, r):
    """Canonical addresses have the r known bits in their low positions."""
    stride = 1 << r
    choices = [permutations(range(k, 1 << n, stride)) for k in range(stride)]
    for fibers in product(*choices):
        yield tuple(value for row in zip(*fibers) for value in row)


def labels(physical):
    size = len(physical)
    full = (1 << size) - 1
    for mask in range(size):
        table = sum(((x & mask).bit_count() % 2) << i for i, x in enumerate(physical))
        yield table
        yield table ^ full


def certificate(tables, width):
    """Store optimal tests and a worst reply to every informative test."""
    nodes = {}

    def visit(remaining):
        if remaining in nodes:
            return nodes[remaining][0]
        if len(remaining) == 1:
            return 0
        costs = []
        replies = []
        for address in range(width):
            groups = [[], []]
            for table in remaining:
                groups[(table >> address) & 1].append(table)
            if not all(groups):
                continue
            low, high = (visit(tuple(g)) for g in groups)
            costs.append((1 + max(low, high), address))
            replies.append([address, int(high > low)])
        cost, test = min(costs)
        nodes[remaining] = [cost, test, replies]
        return cost

    root = sorted(tables)
    cost = visit(tuple(root))
    return {"tables": root, "cost": cost,
            "nodes": [[list(key), *nodes[key]] for key in sorted(nodes)]}


def case(n, r):
    size = 1 << n
    affine = set(labels(range(size)))
    counts = Counter()
    tables = set()
    for permutation in compatible(n, r):
        outcomes = set(labels(permutation))
        tables.update(outcomes)
        counts[len(outcomes & affine)] += 1
    return {"n": n, "r": r, "perfect_rules": [list(pair) for pair in sorted(counts.items())],
            **certificate(tables, size)}


def evidence():
    raw = PLAN.read_bytes()
    return {"plan": read_json(raw), "sha256": sha256(raw).hexdigest(),
            "cases": [case(n, r) for n in range(1, 4) for r in range(n + 1)]}
