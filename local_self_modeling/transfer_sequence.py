"""Sequential transfer with full retention of completed task tables."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from .evidence import check_replay
from .transfer_cost import compatible, labels
from .transfer_cost_reference import possible
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/transfer-sequence.json"


def paired_tasks(n, r):
    # Use the very same encoding on the two trials. Rechoosing independently
    # would let a later task contradict an already established coordinate.
    following = defaultdict(set)
    for permutation in compatible(n, r):
        rules = set(labels(permutation))
        for first in rules:
            following[first].update(rules)
    return [[first, sorted(seconds)] for first, seconds in sorted(following.items())]


def compiled_tree(pairs, width):
    """Compile every useful query split once, in child-before-parent order."""
    nodes = []
    indices = {}

    def visit(tables):
        if tables in indices:
            return indices[tables]
        branches = []
        if len(tables) > 1:
            for address in range(width):
                low = tuple(t for t in tables if not (t >> address & 1))
                high = tuple(t for t in tables if t >> address & 1)
                if low and high:
                    branches.append((visit(low), visit(high)))
        indices[tables] = len(nodes)
        nodes.append((tables[0], branches))
        return indices[tables]

    visit(tuple(first for first, _ in pairs))
    return nodes


def solve(n, r, later):
    pairs = paired_tasks(n, r)
    nodes = compiled_tree(pairs, 2 ** n)
    # A table adds a coordinate exactly when it splits a known class.
    known = {a: a % (2 ** r) for a in range(2 ** n)}
    refines = {t: len({(k, t >> a & 1) for a, k in known.items()}) > 2 ** r for t, _ in pairs}
    costs = [0]
    for horizon in range(1, 33):
        values = []
        for first, branches in nodes:
            if branches:
                value = 1 + min(max(values[i], values[j]) for i, j in branches)
            else:
                value = later[horizon - 1] if refines[first] else costs[-1]
            values.append(value)
        costs.append(values[-1])
    return {"n": n, "r": r, "pairs": pairs, "costs": costs}


def wrap(cases):
    raw = PLAN.read_bytes()
    return {"plan": read_json(raw), "sha256": sha256(raw).hexdigest(), "cases": cases}


def evidence():
    cases = []
    for n in (1, 2, 3):
        later = None
        for r in range(n, -1, -1):
            row = solve(n, r, later)
            cases.append(row)
            later = row["costs"]
    return wrap(cases)


def predicted(n, r, k):
    """Enumerate possible numbers of rank increases. Place all other tasks
    at a visited rank with maximal cost for a dependent task."""
    choices = []
    for increases in range(min(k, n - r) + 1):
        ranks = range(r, r + increases + 1)
        same = max(j + 1 + (2 ** (n - j)) // 2 for j in ranks)
        gains = sum((2 ** j + 1 if j == n - 1 else 2 ** n - 2 ** j)
                    for j in range(r, r + increases))
        choices.append(gains + (k - increases) * same)
    return max(choices)


def reference_pairs(n, r):
    """Canonicalize each observed table as an additional coordinate if new."""
    original = possible(n, r)
    addresses = range(2 ** n)
    stride = 2 ** r
    result = []
    for table in original:
        keys = [(a % stride) + stride * (table >> a & 1) for a in addresses]
        if len(set(keys)) == stride:
            result.append([table, original])
            continue
        order = sorted(addresses, key=lambda a: (keys[:a].count(keys[a]), keys[a]))
        following = sorted(sum(((v >> j) & 1) << a for j, a in enumerate(order))
                           for v in possible(n, r + 1))
        result.append([table, following])
    return result


def verify(report):
    expected = [{"n": n, "r": r, "pairs": reference_pairs(n, r),
                 "costs": [predicted(n, r, k) for k in range(33)]}
                for n in (1, 2, 3) for r in range(n, -1, -1)]
    check_replay(report, wrap(expected), "rank history and same-encoding continuation")
    return sum(len(row["costs"]) for row in expected)


def worst_cost(n, r, k):
    """Closed form of the online minimax cost for k joint tasks."""
    if not 0 <= r <= n or n < 1 or k < 0:
        raise ValueError("expected n >= 1, 0 <= r <= n and k >= 0")
    gains = min(k, n - r)
    # Each new coordinate costs N minus the number of known groups.
    # At the last split one extra outcome rules out a dependent task.
    split_cost = gains * (1 << n) - ((1 << gains) - 1) * (1 << r)
    last_split = int(r < n and gains == n - r)
    same = r + 1 + (1 << (n - r)) // 2
    return split_cost + last_split + (k - gains) * same


def advance_costs(n, k):
    """Total worst cost for each number of separately learned old coordinates.

    Each advance task is guaranteed independent of previous coordinates and
    must be fully learned before the next one. No interleaving is allowed.
    """
    if n < 1 or k < 0:
        raise ValueError("expected n >= 1 and k >= 0")
    return [r * (2 ** n) - (2 ** r - 1) + worst_cost(n, r, k) for r in range(n + 1)]
