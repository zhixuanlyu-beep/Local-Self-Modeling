"""Finite-state learners that switch between the two possible goal relations."""
from functools import lru_cache

from .stationary_mistakes import errors, fixtures, oriented


def edges(z, relation, threshold, strikes, anchors=2):
    """Product of the unknown-relation update table with the finite control state."""
    n = len(z)
    size = 1 << (n+4)
    graph = errors(z, relation)
    for b in range(2, anchors):
        for s, row in enumerate(graph):
            m = (s >> b) & 1
            address = n+2*m+1
            a = (s >> address) & 1
            if a != z[b] ^ relation:
                row.append((n+b, 4+2*m+a, (s, s ^ (1 << b), s ^ (1 << address), None)))
    out = []
    for control in range(2*threshold):
        guess, count = divmod(control, threshold)
        rule = oriented(guess)
        for row in graph:
            targets = []
            for i, digit, states in row:
                edit = (rule >> (2*digit)) & 3
                next_control = control
                if not strikes or (digit >= 4 and edit == 1):
                    if count+1 == threshold:
                        next_control = (1-guess)*threshold
                        if strikes:
                            edit = 2
                    else:
                        next_control += 1
                targets.append((i, states[edit]+size*next_control))
            out.append(targets)
    return out


class Cycle(Exception):
    pass


def longest(graph):
    """All edges cost one mistake. Retain a maximum path or a cycle."""
    path = []
    active = set()

    @lru_cache(maxsize=None)
    def rank(s):
        if s in active:
            offset = next(j for j, (x, _) in enumerate(path) if x == s)
            raise Cycle(s, [label for _, label in path[offset:]])
        active.add(s)
        depth = 0
        for label, nxt in graph[s]:
            path.append((s, label))
            depth = max(depth, 1+rank(nxt))
            path.pop()
        active.remove(s)
        return depth

    try:
        start = max(range(len(graph)), key=rank)
    except Cycle as exc:
        return dict(maximum=None, initial=exc.args[0], cycle=exc.args[1])
    s, labels = start, []
    while rank(s):
        label, s = next((label, t) for label, t in graph[s] if rank(t)+1 == rank(s))
        labels.append(label)
    return dict(maximum=len(labels), initial=start, path=labels, final=s)


def panel(n, threshold, strikes, anchors=2):
    rows = []
    for z in fixtures(n):
        for r in (0, 1):
            case = longest(edges(z, r, threshold, strikes, anchors))
            rows.append(dict(z=list(z), relation=r, **case))
    costs = [row["maximum"] for row in rows]
    return dict(bodies=n, threshold=threshold, strikes=strikes, anchors=anchors,
                maximum=None if None in costs else max(costs), rows=rows)


def control_panels(sizes):
    return dict(counter=[panel(n, n+4, False) for n in sizes],
                two_bits=[panel(n, 2, True) for n in range(2, 6)],
                no_strike=[panel(n, 1, True) for n in sizes],
                third_anchor=[panel(n, 2, True, 3) for n in sizes if n > 2])


def projection():
    """Include every shared reference action that a reference-only body could cause."""
    cases = []
    for z in fixtures(2):
        for r in (0, 1):
            graph = edges(z, r, 2, True)
            for s, row in enumerate(graph):
                for m in (0, 1):
                    bit = 2+2*m
                    if (s >> bit) & 1 != m:
                        row.append((4+m, s ^ (1 << bit)))
            result = longest(graph)
            heights = [0]*len(graph)
            for _ in range(len(graph)):
                update = [max((1+heights[t] for _, t in row), default=0) for row in graph]
                if heights == update:
                    break
                heights = update
            else:
                raise ValueError("unbounded projected mistakes")
            cases.append(dict(z=list(z), relation=r, heights=heights, **result))
    return cases
