"""Zero-error transfer of Boolean interactions through success-only probes.

A term is a mask of physical coordinates. Its value is the product of the
selected bits. A family lists allowed terms, not the unknown coefficients.
"""

from collections import defaultdict
from functools import reduce
from operator import xor


def family(n, degree):
    """All interactions through the given order, including the constant."""
    if not 1 <= degree < n:
        raise ValueError("expected 1 <= degree < n")
    return tuple(m for m in range(1 << n) if m.bit_count() <= degree)


def validate(n, terms):
    if type(n) is not int or n < 2:
        raise ValueError("expected at least two coordinates")
    terms = frozenset(terms)
    if (any(type(t) is not int or not 0 <= t < (1 << n) - 1 for t in terms)
            or any(1 << i not in terms for i in range(n))
            or any(t ^ (1 << i) not in terms for t in terms for i in range(n) if t >> i & 1)):
        raise ValueError("expected a proper downward closed family with all singletons")
    return terms


def known_cost(n, terms, hidden):
    terms = validate(n, terms)
    if type(hidden) is not int or not 0 <= hidden < 1 << n:
        raise ValueError("invalid hidden coordinate mask")
    groups = 1 << (n - hidden.bit_count())
    return (1 << n) - groups + sum(t & hidden == hidden for t in terms)


def covers(n, first, second):
    # Downward closure lets us shrink any overlapping cover to a partition.
    return any((((1 << n) - 1) ^ a) in second for a in first)


def pair_cost(n, first, second):
    first = validate(n, first)
    second = validate(n, second)
    return (2 << n) - 3 + int(covers(n, first, second))


def probe(succeeds, address):
    ok = succeeds(address, 0, 0)
    if type(ok) not in (bool, int) or ok not in (0, 1):
        raise ValueError("expected a binary success receipt")
    return int(not ok)


def transform(values, n):
    """Boolean subset transform, its own inverse over GF(2)."""
    result = list(values)
    for i in range(n):
        bit = 1 << i
        for mask in range(1 << n):
            if mask & bit:
                result[mask] ^= result[mask ^ bit]
    return result


def learn_known(n, terms, hidden, labels, succeeds):
    """labels[a] gives the known physical bits at a, with hidden bits zero."""
    terms = validate(n, terms)
    if type(hidden) is not int or not 0 <= hidden < 1 << n:
        raise ValueError("invalid hidden coordinate mask")
    size = 1 << n
    groups = defaultdict(list)
    for a, label in enumerate(labels):
        if type(label) is not int or not 0 <= label < size or label & hidden:
            raise ValueError("invalid known coordinate label")
        groups[label].append(a)
    if len(labels) != size or any(len(row) != 1 << hidden.bit_count() for row in groups.values()):
        raise ValueError("incorrect multiplicities for coordinate projection")

    result = [0] * size
    parity = [0] * size
    for label, row in groups.items():
        for address in (row if (label | hidden) in terms else row[:-1]):
            result[address] = probe(succeeds, address)
            parity[label] ^= result[address]

    # Only fully measured groups contribute to the required coefficients.
    coefficients = transform(parity, n)
    for m in range(size):
        if m & hidden or (m | hidden) not in terms:
            coefficients[m] = 0
    target = transform(coefficients, n)
    for label, row in groups.items():
        if (label | hidden) not in terms:
            result[row[-1]] = parity[label] ^ target[label]
    return tuple(result)


def learn_first(n, first, second, succeeds):
    """Finish the first table before any second-task outcome is available."""
    first = validate(n, first)
    second = validate(n, second)
    size = 1 << n
    table = [probe(succeeds, a) for a in range(size - 2)]
    if not covers(n, first, second) and len(set(table)) == 1:
        return tuple(table + [table[0]] * 2)
    table.append(probe(succeeds, size - 2))
    return tuple(table + [reduce(xor, table)])


def learn_second(n, first, second, history, succeeds):
    """Reuse a completed task on the same encoding, without assuming linearity."""
    first = validate(n, first)
    second = validate(n, second)
    if len(history) != 1 << n or any(type(b) is not int or b not in (0, 1) for b in history):
        raise ValueError("expected one old effect bit per address")
    separate = not covers(n, first, second)
    groups = defaultdict(list)
    for a, bit in enumerate(history):
        groups[bit if separate else 0].append(a)
    table = [0] * len(history)
    for row in groups.values():
        for a in row[:-1]:
            table[a] = probe(succeeds, a)
            table[row[-1]] ^= table[a]
    return tuple(table)
