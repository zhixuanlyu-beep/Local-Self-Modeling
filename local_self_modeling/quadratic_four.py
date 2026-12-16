"""Check a proof of the exact all-horizon value for four quadratic bits.

The archived permutations are suggestions. No assumption about the program
used to discover them, or about completeness of its group generators, is needed.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from subprocess import run

from .evidence import EvidenceError, check_replay
from .validation import read_json, read_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/quadratic-four.json"
ARCHIVE = ROOT / "results/quadratic-four.json.gz"
ONE = 65535
UNITS = tuple(1 << i for i in range(16))
PAIRS = tuple(a | b for a, b in combinations(UNITS, 2))


def worst_cost(tasks):
    """Minimax trials for successive arbitrary quadratic tasks on four bits."""
    if type(tasks) is not int or tasks < 0:
        raise ValueError("expected a nonnegative integer")
    return min(15 * tasks, 13 * tasks + 15)


def require(test, message):
    if not test:
        raise EvidenceError(message)


def span(rows):
    words = [0]
    for row in rows:
        words += [v ^ row for v in words]
    return words


def residual(x, rows):
    for row in rows:
        if x & (row & -row):
            x ^= row
    return x


def echelon(rows):
    basis = {}
    for x in rows:
        x = residual(x, basis.values())
        if x:
            pivot = x & -x
            for j in basis:
                if basis[j] & pivot:
                    basis[j] ^= x
            basis[pivot] = x
    return [basis[i] for i in sorted(basis)]


def free_units(rows):
    return set(UNITS) - {t & -t for t in rows}


def orthogonal(rows):
    return [u | sum(t & -t for t in rows if t & u) for u in free_units(rows)]


def signature(rows):
    """A separating invariant here, not assumed complete for arbitrary codes."""
    words = span(rows if len(rows) <= 8 else orthogonal(rows))
    # For each ordered pair, histogram weights of words containing both.
    # At most 256 words total. Use nine bits per count.
    pairs = [[0] * 16 for _ in range(16)]
    for word in words:
        active = [j for j in range(16) if word >> j & 1]
        increment = 1 << (9 * len(active))
        for i in active:
            for j in active:
                pairs[i][j] += increment
    return tuple(sorted(tuple(sorted(row)) for row in pairs))


def permutation(code):
    require(type(code) is str and sorted(code) == list("0123456789abcdef"), "invalid permutation")
    columns = [1 << code.index(digit) for digit in "0123456789abcdef"]
    lo, hi = span(columns[:8]), span(columns[8:])
    return lambda word: lo[word & 255] | hi[word >> 8]


def has_subspace(allowed, dimension):
    """Can all nonzero words of some subspace lie in allowed?"""
    needed = (1 << dimension) - 1
    if len(allowed) < needed:
        return False
    if dimension == 1:
        return True
    # Guess the smallest nonzero x. In each pair {y,y+x} keep the
    # representative with the leading bit of x cleared. This is a linear cut.
    for i, x in enumerate(sorted(allowed)):
        if len(allowed) - i < needed:
            break
        cut = {y for y in allowed if x < y < (y ^ x) and (y ^ x) in allowed}
        if has_subspace(cut, dimension - 1):
            return True
    return False


def embeddable(rows):
    # Complement coordinate functions so that address 15 labels the origin.
    candidates = {x for x in span(orthogonal(rows)) if x < 32768 and x.bit_count() == 8}
    return has_subspace(candidates, 4)


def verify_edges(state, following, counts):
    rows, generators, orbits = state
    actions = [permutation(p) for p in generators]
    for action in actions:
        check_replay(echelon(map(action, rows)), rows, "automorphism")
    remaining = {v for v in span(free_units(rows)) if v and v.bit_count() % 2 == 0}
    remaining.difference_update(residual(p, rows) for p in PAIRS)
    edges = {}
    for record in orbits:
        require(type(record) is list and len(record) in (1, 3), "invalid orbit")
        rep = record[0]
        require(type(rep) is int and rep in remaining, "duplicate or impossible coset")
        rows_plus = echelon(rows + [rep])
        if len(record) == 1:
            require(not embeddable(rows_plus), "excluded coset admits a quadratic encoding")
            child = None
            counts["excluded_orbits"] += 1
        else:
            _, child, code = record
            require(type(child) is int and 0 <= child < len(following), "invalid child")
            check_replay(echelon(map(permutation(code), rows_plus)), following[child][0],
                         "permuted successor")
            counts["accepted_orbits"] += 1
        remaining.remove(rep)
        pending = [rep]
        while pending:
            v = pending.pop()
            if child is not None:
                edges[v] = child
            else:
                counts["excluded_cosets"] += 1
            for action in actions:
                w = residual(action(v), rows)
                if w in remaining:
                    remaining.remove(w)
                    pending.append(w)
    require(not remaining, "unclassified successor cosets")
    require(edges, "no continuation to the full code")
    counts["accepted_cosets"] += len(edges)
    return edges


def verified_graph(data):
    """Return only the checked graph and integer weights to the tree solver."""
    raw = PLAN.read_bytes()
    check_replay(sorted(data), ["full", "layers", "plan", "sha256", "values"], "certificate fields")
    check_replay(data["plan"], read_json(raw), "protocol")
    check_replay(data["sha256"], sha256(raw).hexdigest(), "protocol digest")
    layers = data["layers"]
    check_replay(len(layers), 11, "ranks")
    check_replay(len(data["values"]), 11, "price layers")
    check_replay(layers[0][0][0], [ONE], "initial space")
    require(len(layers[0]) == len(layers[-1]) == 1, "expected one root and sink")
    full = [sum(1 << x for x in range(16) if x & t == t) for t in range(16) if t.bit_count() <= 2]
    check_replay(layers[-1], [[echelon(map(permutation(data["full"]), full)), [], []]], "full code")
    counts = Counter()
    reachable = {0}
    lines = []
    for r, (states, prices) in enumerate(zip(layers, data["values"]), 1):
        require(reachable == set(range(len(states))), "unreachable state")
        require(len(prices) == len(states), "wrong price count")
        lines.append(str(len(states)))
        reachable = set()
        signatures = set()
        for state, values in zip(states, prices):
            rows = state[0]
            require(len(rows) == r and all(type(t) is int and 0 < t <= ONE for t in rows),
                    "invalid basis")
            check_replay(echelon(rows), rows, "reduced rows")
            require(not residual(ONE, rows), "missing constant")
            key = signature(rows)
            require(key not in signatures, "equivalent states or signature collision")
            signatures.add(key)
            require(len(values) == 3 and all(type(v) is int and -24 <= v <= 20 for v in values),
                    "invalid potentials")
            require(values[0] >= 0 and (r < 11 or values[0] == 0), "invalid upper potential")
            require(all(r <= h or values[k] == 0 for k, h in enumerate((7, 8), 1)),
                    "nonzero terminal price")
            edges = verify_edges(state, layers[r], counts) if r < 11 else {}
            reachable.update(edges.values())
            payload = [*rows, *values, len(edges), *(x for pair in edges.items() for x in pair)]
            lines.append(" ".join(map(str, payload)))
            counts["states"] += 1
    return "\n".join(lines) + "\n", counts


def verify(data, checker):
    graph, counts = verified_graph(data)
    reply = run([str(checker.resolve())], input=graph, text=True, check=True, stdout=-1)
    check_replay(reply.stdout.splitlines(), ["0 15", "7 14", "8 15"], "weighted decision trees")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checker", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    counts = verify(read_validation(args.archive), args.checker)
    print("Verified quadratic-four", dict(counts), "V(k) = min(15k, 13k+15)")


if __name__ == "__main__":
    main()
