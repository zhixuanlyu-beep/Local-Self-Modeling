"""Exact transfer costs for interaction families under unknown address permutations."""

from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path

from .interaction_learner import family, known_cost, pair_cost
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/interaction-transfer.json"


def families(n):
    base = family(n, 1)
    extra = sorted(set(range((1 << n) - 1)) - set(base))
    for mask in range(1 << len(extra)):
        terms = sorted((*base, *(v for i, v in enumerate(extra) if mask >> i & 1)))
        if all(t ^ (1 << i) in terms for t in terms for i in range(n) if t >> i & 1):
            yield tuple(terms)


def monomial(size, mask):
    return sum(1 << x for x in range(size) if x & mask == mask)


def physical_tables(n, terms):
    tables = [0]
    for t in terms:
        value = monomial(1 << n, t)
        tables += [x ^ value for x in tables]
    return tables


def profiles(tables, groups):
    return sorted({tuple((table & mask).bit_count() for mask in groups) for table in tables})


def exact_depth(size, groups, weights):
    """Search binary decision trees directly over all possible address tables.

    Positions in a bitset denote candidate truth tables. Use counting for
    lower bounds and check whether all candidate weights have the same parity
    for a generic upper bound. Neither test needs the polynomial families.
    """
    columns = []
    for i in range(size):
        period = 1 << i
        columns.append(((1 << (1 << size)) - 1) // ((1 << period) + 1) << period)
    eligible = set(weights)
    common_parity = len({sum(row) % 2 for row in eligible}) == 1
    raw = bytearray(1 << (size - 3))
    for table in range(1 << size):
        if tuple((table & g).bit_count() for g in groups) in eligible:
            raw[table // 8] |= 1 << (table % 8)
    root = int.from_bytes(raw, "little")

    # Permuting still-unqueried addresses within a group preserves all
    # candidate counts. Try one representative per group, preferring new groups.
    order = []
    for group in groups:
        order.append([i for i in range(size) if group >> i & 1])

    @cache
    def fits(state, budget):
        count = state.bit_count()
        if count <= 1:
            return True
        if count > 1 << budget:
            return False
        options = []
        varying = 0
        for row in order:
            for offset, index in enumerate(row):
                left = (state & columns[index]).bit_count()
                if 0 < left < count:
                    options.append((abs(2 * left - count), offset, index))
                    varying += len(row) - offset
                    break
        # When parity is fixed, the last unknown label is forced.
        if budget >= varying - int(common_parity):
            return True
        for _, _, i in sorted(options):
            child = state & columns[i]
            if fits(child, budget - 1) and fits(state ^ child, budget - 1):
                return True
        return False

    count = root.bit_count()
    depth = next(k for k in range((count - 1).bit_length(), size + 1) if fits(root, k))
    fits.cache_clear()
    return count, depth


def continuation(weights, size):
    """All unqueried addresses are interchangeable during the first task."""
    @cache
    def cost(probed, ones):
        remaining = size - probed
        feasible = [w for w in weights if ones <= w <= ones + remaining]
        if len(feasible) == 1 and feasible[0] in (ones, ones + remaining):
            return weights[feasible[0]]
        return 1 + max(cost(probed + 1, ones + bit) for bit in (0, 1)
                       if any(ones + bit <= w < ones + bit + remaining for w in feasible))
    return cost(0, 0)


def exact_known(n, tables, hidden):
    size = 1 << n
    groups = [sum(1 << a for a in range(size) if a & ~hidden == label)
              for label in range(size) if not label & hidden]
    weights = profiles(tables, groups)
    count, depth = exact_depth(size, groups, weights)
    return [hidden, [list(w) for w in weights], count, depth]


def exact_pair(n, old, new):
    size = 1 << n
    joint = {}
    for f in old:
        pairs = joint.setdefault(f.bit_count(), set())
        for g in new:
            pairs.add(((g & ~f).bit_count(), (g & f).bit_count()))
    after = []
    costs = {}
    for weight, choices in sorted(joint.items()):
        mask = (1 << weight) - 1
        groups = [(1 << size) - 1 - mask, mask]
        count, depth = exact_depth(size, groups, choices)
        costs[weight] = depth
        after.append([weight, [list(v) for v in sorted(choices)], count, depth])
    return [after, continuation(costs, size)]


def witness(size, old, new):
    """A balanced pair with odd intersection, or no support cover."""
    for a in old:
        b = size - 1 - a
        if b in new:
            f = monomial(size, a) ^ monomial(size, b & -b)
            g = monomial(size, b) ^ monomial(size, a & -a)
            return [a, b, f, g]
    return None


def study(n):
    size = 1 << n
    catalog = list(families(n))
    known = [[known_cost(n, f, u) for u in range(size)] for f in catalog]
    pairs = [[pair_cost(n, f, g), witness(size, f, g)] for f, g in product(catalog, repeat=2)]
    indices = [i for i, f in enumerate(catalog) if n < 4 or f in (family(n, 1), family(n, 2))]
    tables = {i: physical_tables(n, catalog[i]) for i in indices}
    exact = []
    for i in indices:
        cases = {}
        for u in range(size):
            # At n=4 the two tested families are invariant under coordinate
            # permutation. Sorted labels preserve the order of visible bits.
            key = u.bit_count() if n == 4 else u
            if key not in cases:
                cases[key] = exact_known(n, tables[i], u)
            exact.append([i, u, *cases[key][1:]])
    sequential = [[i, j, *exact_pair(n, tables[i], tables[j])] for i, j in product(indices, repeat=2)]
    return {"n": n, "families": [list(f) for f in catalog], "known": known,
            "pairs": pairs, "exact": exact, "sequential": sequential}


def evidence():
    raw = PLAN.read_bytes()
    return {"plan": read_json(raw), "sha256": sha256(raw).hexdigest(),
            "studies": [study(n) for n in (2, 3, 4)]}
