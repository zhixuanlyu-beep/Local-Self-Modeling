"""Success-only online learning of successive Boolean interactions."""

from collections import defaultdict

from .interaction_learner import covers, probe, validate


def partition(n, families):
    """One allowed term per task with disjoint supports covering every bit."""
    paths = {0: ()}
    for terms in families:
        following = {}
        for used, path in paths.items():
            for t in sorted(terms):
                if not t & used:
                    following.setdefault(used | t, path + (t,))
        paths = following
    return paths.get((1 << n) - 1)


def early_plan(n, families):
    families = tuple(validate(n, f) for f in families)
    if not families or len(families) > n:
        raise ValueError("expected 1 to n tasks")
    for i in range(len(families)):
        if partition(n, families[:i] + families[i + 1:]) is not None:
            raise ValueError("a proper subcollection already covers all variables")
    return partition(n, families)


def early_cost(n, families):
    k = len(families)
    return k * (1 << n) - (1 << k) + 1 + int(early_plan(n, families) is not None)


def early_learn(n, families, task):
    """task(j) supplies the success oracle only when task j begins."""
    cover = early_plan(n, families)
    size = 1 << n
    groups = [list(range(size))]
    for j in range(len(families)):
        succeeds = task(j)
        remaining = len(families) - j - 1
        # All current pattern indicators share their highest-degree part.
        # An impossible pattern cancels it for every other pattern. With no
        # cover the higher minimum weight applies from the beginning.
        missing = not cover or len(groups) < 1 << j
        # In the last step all old patterns share a parity. A missing
        # pattern certifies zero. Earlier steps always have even parity.
        shared = None if not remaining and cover and len(groups) == 1 << j else 0
        table = [0] * size
        children = []
        for row in groups:
            minimum = (1 << (remaining + int(missing))) if remaining else 1
            if len(row) < minimum:
                raise ValueError("inconsistent group size")
            stop = len(row) - minimum + 1 if remaining else len(row) - 1
            for a in row[:stop]:
                table[a] = probe(succeeds, a)
            if remaining and len({table[a] for a in row[:stop]}) == 1:
                for a in row[stop:]:
                    table[a] = table[row[0]]
                missing = True
            else:
                for a in row[stop:-1]:
                    table[a] = probe(succeeds, a)
                parity = sum(table[a] for a in row[:-1]) % 2
                if shared is None:
                    table[row[-1]] = probe(succeeds, row[-1])
                    shared = parity ^ table[row[-1]]
                else:
                    table[row[-1]] = parity ^ shared
            buckets = defaultdict(list)
            for a in row:
                buckets[table[a]].append(a)
            children.extend(buckets.values())
        groups = children
        yield tuple(table)


def eventual(n, terms):
    """Increment and conservative index K such that V(k+1)-V(k) is fixed for k>=K."""
    terms = validate(n, terms)
    distance = 1 << (n - max(t.bit_count() for t in terms))
    dimension = len(terms)
    # Skip at most k-(M-1) tasks in an M-1 round optimal strategy.
    # A repeated direction is recognized after at most N-distance+1 probes.
    return (1 << n) - distance + 1, 0 if distance == 2 else dimension - 1


def bounds(n, terms, k):
    """Uniform finite-horizon bounds for a repeated family."""
    terms = validate(n, terms)
    if type(k) is not int or k < 0:
        raise ValueError("expected a nonnegative horizon")
    distance = 1 << (n - max(t.bit_count() for t in terms))
    base = k * ((1 << n) - distance + 1)
    growth = min(k, len(terms) - 1)
    if covers(n, terms, terms):
        extra = growth * (distance - 2)
    else:
        # With rank r there are r independent parity equations.
        growth = min(growth, distance - 2)
        extra = growth * (distance - 1) - growth * (growth + 1) // 2
    return base, base + extra


def reduce_rows(rows, mask):
    """Reduced binary rows. Retain full words while pivoting only on mask."""
    basis = {}
    for word in rows:
        for pivot, old in basis.items():
            if word & pivot:
                word ^= old
        if word & mask:
            pivot = (word & mask) & -(word & mask)
            for col in basis:
                if basis[col] & pivot:
                    basis[col] ^= word
            basis[pivot] = word
    return basis


class RetainedSpan:
    """Only public family information and past results cross task boundaries."""

    def __init__(self, n, terms):
        terms = validate(n, terms)
        self.size = 1 << n
        self.full = (1 << self.size) - 1
        self.distance = 1 << (n - max(t.bit_count() for t in terms))
        self.dimension = len(terms)
        self.orthogonal = not covers(n, terms, terms)
        self.basis = {1: self.full}

    def learn(self, succeeds):
        checks = self.basis if self.orthogonal else {1: self.full}
        addresses = [i for i in range(self.size) if 1 << i not in checks]
        limit = self.size - self.distance + 1
        observed = 0
        for a in addresses[:limit]:
            observed |= probe(succeeds, a) << a
        word = None
        if len(addresses) > limit:
            mask = sum(1 << i for i in addresses[:limit])
            rows = reduce_rows(self.basis.values(), mask)
            candidate = 0
            for pivot, row in rows.items():
                if observed & pivot:
                    candidate ^= row
            if candidate & mask == observed:
                word = candidate
        if word is None:
            for a in addresses[limit:]:
                observed |= probe(succeeds, a) << a
            word = observed
            for pivot, check in checks.items():
                if (observed & check).bit_count() % 2:
                    word |= pivot
        updated = reduce_rows((*self.basis.values(), word), self.full)
        if len(updated) > self.dimension:
            raise ValueError("task history exceeds the announced dimension")
        self.basis = updated
        return tuple(word >> a & 1 for a in range(self.size))
