"""Post-scan checks, including periodic counterexamples and larger goal alphabets."""
from collections import deque
from itertools import product

from .stationary_tables import PARITY, TRAIN, score, step


def periodic(order, number):
    """Return a prefix and cycle length in periods, or None for convergence."""
    state = 0
    seen = {}
    while state not in seen:
        seen[state] = len(seen)
        for i in order:
            state = step(state, PARITY, TRAIN[i], 257*number)
    if score(state, PARITY) == 8:
        return None
    return seen[state], len(seen)-seen[state], state


def search_periods():
    limits = []
    for size in (6, 7):
        tested, least = 0, 256
        for word in product(range(6), repeat=size):
            if len(set(word)) != 6:
                continue
            tested += 1
            certificates = [periodic(word, i) for i in range(256)]
            winners = certificates.count(None)
            least = min(least, winners)
            if not winners:
                limits.append([size, tested, least])
                return dict(search=limits, period=word, cycles=certificates)
        limits.append([size, tested, least])
    pair = [(0, 3, 4, 5, 1, 2), (4, 0, 3, 1, 2, 5)]
    return dict(search=limits, periods=pair,
                cycles=[[periodic(word, i) for word in pair] for i in range(256)])


def finite_graph(matrix):
    n, goals = len(matrix), len(matrix[0])
    width = n + 2*goals
    keys = [next(i for i, row in enumerate(matrix) if row[0] == t) for t in (0, 1)]
    questions = [(i, 0) for i in range(n)] + list(product(keys, range(1, goals)))
    edges = {}
    for state in range(1 << width):
        def target(i, g):
            m = (state >> i) & 1
            address = n + goals*m + g
            action = (state >> address) & 1
            if action == matrix[i][g]:
                return state
            return state ^ (1 << (i if g == 0 and m == action else address))

        if any(target(b, g) != state for b, g in product(range(n), range(goals))):
            edges[state] = [target(i, g) for i, g in questions]
    return edges, len(questions)


def block_cost(edges, count, blank):
    """Number of complete blocks needed, exploring all repetitions up to first completion."""
    full = (1 << count)-1
    active = ({0} & edges.keys()) if blank else set(edges)
    seen = set()
    while active:
        key = frozenset(active)
        if key in seen:
            return None
        seen.add(key)
        pending = deque((s, 0) for s in active)
        visited = {s: 1 for s in active}
        active = set()
        while pending:
            s, mask = pending.popleft()
            for i, nxt in enumerate(edges[s]):
                if nxt not in edges:
                    continue
                updated = mask | (1 << i)
                if updated == full:
                    active.add(nxt)
                elif not (visited.get(nxt, 0) >> updated) & 1:
                    visited[nxt] = visited.get(nxt, 0) | (1 << updated)
                    pending.append((nxt, updated))
    return len(seen)


def extended_matrix():
    rows = []
    for base in product(range(2), repeat=3):
        if len(set(base)) == 1:
            continue
        for aux in product(range(2), repeat=4):
            matrix = [(t, aux[t], aux[2+t]) for t in base]
            edges, count = finite_graph(matrix)
            rows.append((matrix, block_cost(edges, count, True), block_cost(edges, count, False)))
    return rows


def counterexamples():
    third_row = ((0, 0, 0), (0, 1, 1), (1, 0, 0))
    omitted_worlds = [((0, 0, 0), (1, v, 0), (0, 0, 0)) for v in (0, 1)]
    train = [(i, 0) for i in range(3)]+[(0, 1), (0, 2), (1, 2)]
    return dict(third_row=third_row, class_count=len(set(third_row)), omitted=omitted_worlds,
                observed=[[m[i][g] for i, g in train] for m in omitted_worlds],
                hidden=[m[1][1] for m in omitted_worlds])
