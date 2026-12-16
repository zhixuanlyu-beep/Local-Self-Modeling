"""Independent checks via truth-vector inversion, binary rank and weight states."""

from functools import cache
from hashlib import sha256
from itertools import product
from math import comb, prod
from pathlib import Path

from .evidence import check_replay
from .validation import read_json


def catalog(n):
    size = 2 ** n
    mandatory = {0, *(2 ** i for i in range(n))}
    extras = sorted(set(range(size - 1)) - mandatory)
    result = []
    for choice in product((0, 1), repeat=len(extras)):
        masks = mandatory | {t for include, t in zip(reversed(choice), extras) if include}
        if all(s in masks for t in masks for s in range(size) if s | t == t):
            result.append(sorted(masks))
    return result


def invert(table, size):
    """Recover the algebraic normal form one value at a time."""
    support = []
    for a in range(size):
        expected = sum(t & a == t for t in support) % 2
        if (table >> a & 1) != expected:
            support.append(a)
    return support


def rank(rows):
    basis = {}
    for v in rows:
        while v:
            k = v.bit_length()
            if k not in basis:
                basis[k] = v
                break
            v ^= basis[k]
    return len(basis)


def orbit_rank(columns, groups):
    # Span of all within-group rearrangements. A nonconstant restriction
    # provides every pairwise difference by transposing two unequal entries.
    rows = list(columns)
    for block in groups:
        if any(len({v >> a & 1 for a in block}) > 1 for v in columns):
            rows.extend((1 << block[0]) | (1 << a) for a in block[1:])
    return rank(rows)


def count_tables(lengths, weights):
    return sum(prod(comb(length, w) for length, w in zip(lengths, row)) for row in weights)


def conditional_cost(lengths, weights):
    """Minimax by remaining quotas, with no address truth-table bitsets."""
    @cache
    def visit(left, allowed):
        if len(allowed) == 1 and all(v in (0, length) for length, v in zip(left, allowed[0])):
            return 0
        costs = []
        for i, length in enumerate(left):
            if length == 0:
                continue
            after = list(left)
            after[i] -= 1
            branches = []
            for answer in (0, 1):
                rows = tuple(tuple(v - answer if j == i else v for j, v in enumerate(row))
                             for row in allowed if 0 <= row[i] - answer < length)
                if rows:
                    branches.append(rows)
            if len(branches) == 2:
                costs.append(1 + max(visit(tuple(after), rows) for rows in branches))
        return min(costs)
    value = visit(tuple(lengths), tuple(sorted(weights)))
    visit.cache_clear()
    return value


def joint(size, first, second):
    # Hamming weights and distance determine the full contingency table.
    result = {}
    counts = {a: a.bit_count() for a in set(first) | set(second)}
    for a in first:
        k = counts[a]
        bucket = result.setdefault(k, set())
        for b in second:
            shared = (k + counts[b] - (a ^ b).bit_count()) // 2
            bucket.add((counts[b] - shared, shared))
    rows = []
    for weight, choices in sorted(result.items()):
        lengths = (size - weight, weight)
        rows.append([weight, [list(v) for v in sorted(choices)], count_tables(lengths, choices),
                     conditional_cost(lengths, choices)])
    return rows


def proof(size, old, new, supports):
    # Intersecting monomial truth vectors with odd dot product witness coverage.
    options = [(a, b) for a in old for b in new
               if (supports[a] & supports[b]).bit_count() % 2]
    if not options:
        return [2 * size - 3, None]
    a, b = min((a, b) for a, b in options if not a & b)
    values = []
    for u, v in ((a, b), (b, a)):
        bit = next(i for i in range(size.bit_length() - 1) if v >> i & 1)
        table = sum((int((x | u) == x) ^ (x >> bit & 1)) << x for x in range(size))
        values.append(table)
    f, g = values
    check_replay([f.bit_count(), g.bit_count(), (f & g).bit_count()],
                 [size // 2, size // 2, size // 4 + 1], "balanced witness")
    return [2 * size - 2, [a, b, f, g]]


def reference(n):
    size = 2 ** n
    families = catalog(n)
    columns = [sum(1 << a for a in range(size) if a | t == a) for t in range(size)]
    groups = []
    for u in range(size):
        buckets = {}
        for a in range(size):
            buckets.setdefault(a | u, []).append(a)
        groups.append(list(buckets.values()))
    known = [[orbit_rank([columns[t] for t in f], blocks) for blocks in groups] for f in families]
    pairs = [proof(size, a, b, columns) for a, b in product(families, repeat=2)]
    ids = [i for i, f in enumerate(families)
           if n < 4 or len(f) in (5, 11) and all(t.bit_count() <= 2 for t in f)]
    tables = {i: [] for i in ids}
    for t in range(1 << size):
        terms = set(invert(t, size))
        for i in ids:
            if terms.issubset(families[i]):
                tables[i].append(t)
    exact = []
    for i in ids:
        for u, blocks in enumerate(groups):
            weights = sorted({tuple(sum(t >> a & 1 for a in block) for block in blocks)
                              for t in tables[i]})
            count = count_tables(list(map(len, blocks)), weights)
            exact.append([i, u, [list(w) for w in weights], count, known[i][u]])
    sequential = []
    for i, j in product(ids, repeat=2):
        rows = joint(size, tables[i], tables[j])
        prediction = pairs[len(families) * i + j][0]
        balanced, = [v for weight, _, _, v in rows if weight == size // 2]
        check_replay(balanced, prediction - size + 1, "balanced continuation")
        sequential.append([i, j, rows, prediction])
    return {"n": n, "families": families, "known": known, "pairs": pairs,
            "exact": exact, "sequential": sequential}


def verify(report):
    raw = (Path(__file__).resolve().parents[1] / "experiments/interaction-transfer.json").read_bytes()
    studies = [reference(n) for n in (2, 3, 4)]
    check_replay(report, {"plan": read_json(raw), "sha256": sha256(raw).hexdigest(),
                          "studies": studies}, "interaction transfer")
    return sum(len(s["exact"]) + len(s["sequential"]) for s in studies)
