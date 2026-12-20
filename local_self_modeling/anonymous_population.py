"""Linear-time realization of an anonymous failure history, even for mixed goals.

For each label store lower bounds on bodies and on dual-goal bodies at
each local value, then the peak sum of the latter two. See ANONYMOUS_HISTORY.
"""
from typing import NamedTuple


class Counts(NamedTuple):
    zero: int = 0
    one: int = 0
    both_zero: int = 0
    both_one: int = 0
    peak: int = 0

    def update(self, read, goal, write):
        t = [self.zero, self.one]
        a = [self.both_zero, self.both_one]
        if read == write:
            t[read] = max(t[read], 1)
            a[read] = max(a[read], goal)
        else:
            t[read] = max(t[read]-1, 0)
            t[write] += 1
            a[read] = max(a[read]-1, 0)
            a[write] += goal
        return Counts(*t, *a, max(self.peak, sum(a)))


EMPTY = (Counts(), Counts())


def update(pair, r, event):
    m, g, a, b = event
    z = 1 ^ a ^ (r*g)
    next_label = pair[z].update(m, g, b)
    return (pair[0], next_label) if z else (next_label, pair[1])


def minimum(pair):
    """Both labels must occur among representatives, including unused bodies."""
    return (sum(max(1, c.zero+c.one) for c in pair),
            sum(max(1, c.peak) for c in pair))


def summarize(events, r):
    pair = EMPTY
    for event in events:
        pair = update(pair, r, event)
    return pair


def realize(n, k, events, r):
    """Return labels, initial bits and actual (body,goal) questions for one relation.

    Pools are indexed by (label, eligibility, local value). A backward step
    restores the pre-event counts. Every operation inspects at most two pools
    of candidates regardless of n. No on-line reassignment of tags is needed.
    """
    if not 2 <= k <= n or r not in (0, 1):
        raise ValueError("invalid population")
    trace = [EMPTY]
    for event in events:
        if len(event) != 4 or any(x not in (0, 1) for x in event):
            raise ValueError("invalid paper event")
        trace.append(update(trace[-1], r, event))
    pair = trace[-1]
    bodies, reps = minimum(pair)
    if bodies > n or reps > k:
        raise ValueError("infeasible population")

    sizes = [max(1, c.zero+c.one) for c in pair]
    sizes[1] += n-bodies
    dual = [max(1, c.peak) for c in pair]
    dual[0] += min(k-reps, sizes[0]-dual[0])
    dual[1] = k-dual[0]
    pools = [[[[], []] for _ in range(2)] for _ in range(2)]
    labels = []
    for eligible in (1, 0):
        for z, c in enumerate(pair):
            dual_ones = max(c.both_one, c.one-(sizes[z]-dual[z]))
            size = dual[z] if eligible else sizes[z]-dual[z]
            ones = dual_ones if eligible else c.one-dual_ones
            for i in range(size):
                pools[z][eligible][int(i < ones)].append(len(labels))
                labels.append(z)

    backward = []
    for j in reversed(range(len(events))):
        m, g, a, b = events[j]
        z = 1 ^ a ^ (g*r)
        cells, req = pools[z], trace[j][z]
        for eligible in range(g, 2):
            if not cells[eligible][b]:
                continue
            # When the old read cell lacks a representative, restoring an
            # ordinary body would not suffice. Test both endpoints.
            removed = int(m != b)
            num_dual = len(cells[1][b])
            if (num_dual+len(cells[0][b])-removed < req[b]
                    or num_dual-removed*eligible < req[b+2]
                    or len(cells[1][m])+removed*eligible < req[m+2]):
                continue
            body = cells[eligible][b].pop()
            cells[eligible][m].append(body)
            backward.append([body, g])
            break
        else:
            raise ValueError("no legal predecessor")

    local = [0]*n
    for group in pools:
        for bucket in group:
            for i in bucket[1]:
                local[i] = 1
    return labels, local, backward[::-1]
