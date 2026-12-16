"""Joint three-task enumeration and explicit witnesses for longer sequences."""

from collections import defaultdict
from functools import cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

from .horizon_learner import early_plan
from .interaction_learner import family
from .interaction_transfer import physical_tables
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/interaction-horizon.json"


def stage(lengths, future):
    """Minimax on an unordered set of completions with leaf continuation costs."""
    @cache
    def solve(left, options):
        if len(options) == 1 and all(w in (0, m) for w, m in zip(options[0][0], left)):
            return options[0][1]
        best = sum(left) + max(v for _, v in options)
        for i, length in enumerate(left):
            if not length:
                continue
            branches = [[], []]
            for row, value in options:
                if row[i] < length:
                    branches[0].append((row, value))
                if row[i]:
                    branches[1].append((row[:i] + (row[i] - 1,) + row[i + 1:], value))
            if not all(branches):
                continue
            rest = left[:i] + (length - 1,) + left[i + 1:]
            first = solve(rest, tuple(branches[0]))
            if first + 1 < best:
                best = min(best, 1 + max(first, solve(rest, tuple(branches[1]))))
        return best

    result = solve(lengths, tuple(sorted(future.items())))
    solve.cache_clear()
    return result


def triple(size, tables):
    """A leaf always comes from three functions on one and the same cube."""
    joint = defaultdict(set)
    full = (1 << size) - 1
    for a in tables[0]:
        for b in tables[1]:
            blocks = (full ^ (a | b), a & ~b, b & ~a, a & b)
            cells = joint[tuple(t.bit_count() for t in blocks)]
            for c in tables[2]:
                cells.add(tuple((t & c).bit_count() for t in blocks))

    middle = defaultdict(dict)
    end = []
    for lengths, counts in sorted(joint.items()):
        cost = stage(lengths, dict.fromkeys(counts, 0))
        end.append([list(lengths), len(counts), cost])
        a_weight = lengths[1] + lengths[3]
        middle[a_weight][lengths[2:]] = cost
    next_cost = {(w,): stage((size - w, w), outcomes) for w, outcomes in middle.items()}
    return {"joint_count": sum(map(len, joint.values())), "after_two": end,
            "after_one": [[w, next_cost[(w,)]] for w in sorted(middle)],
            "cost": stage((size,), next_cost)}


def cyclic(n, degrees):
    """A single top-order correlation. All proper marginals are uniform."""
    blocks = early_plan(n, [family(n, d) for d in degrees])
    if not blocks:
        raise ValueError("expected a minimal cover")
    rows = []
    for x in range(1 << n):
        code = 0
        for i, mask in enumerate(blocks):
            neighbor = blocks[(i + 1) % len(blocks)]
            other = int(bool(x & (neighbor & -neighbor)))
            code |= (int(x & mask == mask) ^ other) << i
        rows.append(code)
    return rows


def almost_uniform(n, k):
    """A conditional two-bit map loses one bit at just one setting."""
    if not 2 <= k <= n:
        raise ValueError("expected 2 <= k <= n")
    cut = n // 2 - 1
    left, right = (1 << cut) - 1, ((1 << (n - 2)) - 1) ^ ((1 << cut) - 1)
    outputs = []
    for x in range(1 << n):
        s, t = x >> (n - 2) & 1, x >> (n - 1)
        y = s ^ (t * int(x & left == left))
        z = t ^ (s * int(x & right == right))
        outputs.append((x & ((1 << (k - 2)) - 1)) | (y << (k - 2)) | (z << (k - 1)))
    return outputs


def quadratic(y, n):
    return sum((y >> i & 3) == 3 for i in range(0, n, 2)) % 2


def toggle(n, a, b):
    """An alternative physical encoding under which a two-point edit is legal."""
    if n < 4 or n % 2 or not 0 <= a < b < (1 << n):
        raise ValueError("expected even n >= 4 and two different addresses")
    direction = a ^ b
    # The derivative of the quadratic along direction is a nonconstant
    # affine bit. Pick a parallel line in the opposite derivative class.
    j = ((direction & -direction).bit_length() - 1) ^ 1
    c, d = a ^ (1 << j), b ^ (1 << j)
    permutation = list(range(1 << n))
    permutation[a], permutation[b] = b, a
    permutation[c], permutation[d] = d, c
    return permutation


def full_history(n):
    digest = sha256()
    for a, b in combinations(range(1 << n), 2):
        permutation = toggle(n, a, b)
        digest.update(bytes(permutation))
        digest.update(bytes(quadratic(y, n) ^ (y in (a, b)) for y in permutation))
    return [n, (1 << n) * ((1 << n) - 1) // 2, digest.hexdigest()]


def evidence():
    raw = PLAN.read_bytes()
    records = []
    for n in (3, 4):
        linear = family(n, 1)
        extra = family(n, 2) if n == 3 else (*linear, 3)
        tables = [physical_tables(n, terms) for terms in (linear, extra)]
        for flags in product((0, 1), repeat=3):
            result = triple(1 << n, [tables[i] for i in flags])
            records.append({"n": n, "families": list(flags), **result})
    return {"plan": read_json(raw), "sha256": sha256(raw).hexdigest(), "triples": records,
            "cyclic": [[n, ds, cyclic(n, ds)] for n, ds in
                       ((4, [1, 2, 1]), (5, [2, 2, 2]), (6, [2, 2, 2]), (7, [2, 2, 2, 2]))],
            "defects": [[n, k, almost_uniform(n, k)] for n in range(2, 9) for k in range(2, n + 1)],
            "full_history": [full_history(n) for n in (4, 6)]}
