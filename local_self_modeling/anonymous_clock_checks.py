"""Computational controls for the clock period, extremal words and parity lemma."""
from collections import Counter
from functools import cache
from itertools import product

from .anonymous_clock import BITS, challenge, fast_word, image, materialize, path, short_word, slots
from .anonymous_exact import expand, evaluate
from .anonymous_ramp import depths, steps

ALPHABET = tuple(product(range(4), repeat=2))


def require(yes, why):
    if not yes:
        raise ValueError(why)


def shortest(n):
    """Count periodic words by composing exact start-to-end relations on counts."""
    width = n+1
    top = (1 << width)-1

    @cache
    def move(code, mask, r):
        return image(n, r, ALPHABET[code], mask)

    def finite(mapping):
        for r in BITS:
            block = mapping[width*r:width*(r+1)]
            available = top
            while available:
                following = 0
                for j, dest in enumerate(block):
                    if (available >> j) & 1:
                        following |= dest
                if following == available:
                    return False
                available = following
        return True

    initial = tuple(1 << j for j in range(width))*2
    counts, sizes, viable = {initial: 1}, [], []
    for period in range(1, 2*n):
        next_counts = Counter()
        for state, count in counts.items():
            for code in range(16):
                dest = tuple(move(code, mask, index//width) for index, mask in enumerate(state))
                next_counts[dest] += count
        counts = next_counts
        sizes.append(len(counts))
        viable.append(sum(count for state, count in counts.items() if finite(state)))
        require(sum(counts.values()) == 16**period, "lost words")
    examples = set()
    for p, up, other in product(BITS, repeat=3):
        word = short_word(n, p, up, other)
        for shift in range(len(word)):
            rotated = tuple(word[shift:]+word[:shift])
            for r in BITS:
                expected = 5*n-4 if r == p else 7*n-6
                require(max(depths(slots(rotated), n, r)) == expected, "short-period cost")
            examples.add(rotated)
    require(viable == [0]*(2*n-2)+[len(examples)] and len(examples) == 8*(2*n-1),
            "unexpected shortest period")
    return dict(n=n, relations=sizes, finite=viable)


def canonical(v):
    """Reflect the mismatch count separately for each relation and exchange relations."""
    h = len(v)//2
    a, b = v[:h], v[h:]
    a, b = min(a, a[::-1]), min(b, b[::-1])
    return min(a+b, b+a)


def minimal(vectors, bound, width):
    """A smaller vector is at least as easy to extend by a common future word."""
    at_most = [[0]*(bound+1) for _ in range(width)]
    kept = []
    for v in sorted(vectors, key=lambda x: (sum(x), x)):
        matches = at_most[0][v[0]]
        for j, entry in enumerate(v):
            matches &= at_most[j][entry]
            if not matches:
                break
        if not matches:
            bit = 1 << len(kept)
            kept.append(v)
            for j, entry in enumerate(v):
                for k in range(entry, bound+1):
                    at_most[j][k] |= bit
    return kept


def window(n):
    """All error-avoiding words. Record longest feasible suffixes ending at each count."""
    width, bound = 2*(n+1), 3*n-2
    options = []
    for row in ALPHABET:
        back = [[] for _ in range(width)]
        for r, e in product(BITS, range(n+1)):
            destinations = image(n, r, row, 1 << e)
            for j in range(n+1):
                if (destinations >> j) & 1:
                    back[r*(n+1)+j].append(r*(n+1)+e)
        options.append(back)
    layer = [(0,)*width]
    sizes = []
    for _ in range(4*n-2):
        pool = set()
        for v, back in product(layer, options):
            child = []
            for indices in back:
                val = max((v[i] for i in indices), default=-1)+1
                if val > bound:
                    break
                child.append(val)
            else:
                pool.add(canonical(tuple(child)))
        layer = minimal(pool, bound, width)
        sizes.append(len(layer))
    require(0 not in sizes[:-1] and sizes[-1] == 0, "unexpected first impossible length")
    return dict(n=n, layers=sizes)


def simplified(row, r):
    """A full flip (forced sign or free) or a test (required sign or neutral)."""
    signs = [2*((c & 1) ^ r*g)-1 for g, c in enumerate(row)]
    holds = [s for s, c in zip(signs, row) if c < 2]
    available = holds or signs
    return bool(holds), available[0] if len(set(available)) == 1 else 0


def parity_mask(n, word):
    """Intersect initial parities forced by every tight oriented interval."""
    admissible = 3
    for orientation in (-1, 1):
        flips = 0
        for i, (test, sign) in enumerate(word):
            left = int(test and sign == -orientation)
            score = left
            for stop, d in word[i:]:
                if not stop:
                    score += 1 if d == orientation else -1
                total = score+int(stop and d == orientation)
                if total > n:
                    return 0
                if total == n:
                    start = left if orientation > 0 else n-left
                    admissible &= 1 << ((start+flips) % 2)
            flips += int(not test)
    return admissible


def parity(n, length):
    """Direct paths on the simplified constraints, split by initial parity."""
    counts = [0]*4
    symbols = tuple(product((True, False), (-1, 0, 1)))
    top = (1 << (n+1))-1
    starts = [sum(1 << j for j in range(bit, n+1, 2)) for bit in BITS]

    def visit(word, even, odd):
        if len(word) == length:
            value = int(bool(even))+2*bool(odd)
            require(value == parity_mask(n, word), "parity lemma")
            counts[value] += 1
            return
        for test, sign in symbols:
            def move(mask):
                if test:
                    if not sign:
                        return mask
                    return mask & ~(1 if sign < 0 else 1 << n)
                return ((mask << 1) & top if sign >= 0 else 0) | (mask >> 1 if sign <= 0 else 0)
            visit(word+[(test, sign)], move(even), move(odd))

    visit([], *starts)
    return dict(n=n, length=length, counts=counts)


def simultaneous(n):
    """Track both real paths while forbidding a strong interval for relation zero."""
    full = (1 << (n+1))-1
    seen = {(full, full, 0, 0)}
    history = []
    options = [(row, *simplified(row, 0)) for row in ALPHABET]

    @cache
    def advance(row, r, before):
        return image(n, r, row, before)

    for _ in range(3*n-1):
        nxt = set()
        for a, b, up, down in seen:
            for row, hold, sign in options:
                if hold:
                    if up+(sign == 1) > n or down+(sign == -1) > n:
                        continue
                    u, v = max(up, int(sign == -1)), max(down, int(sign == 1))
                else:
                    u = max(0, up+(1 if sign == 1 else -1))
                    v = max(0, down+(1 if sign == -1 else -1))
                    if u > n or v > n:
                        continue
                x, y = advance(row, 0, a), advance(row, 1, b)
                require(x or y, "both paths lost without a strong interval")
                nxt.add((x, y, u, v))
        seen = nxt
        history.append(len(seen))
    return dict(n=n, reachable=history)


def worst(table, n, r):
    heights = depths(table, n, r)
    best = max(heights)
    s = heights.index(best)
    q, e = divmod(s, n+1)
    goals = []
    while heights[s]:
        g, s = next((g, j) for g, j in steps(table, n, r, s) if heights[j]+1 == heights[s])
        goals.append(g)
    return best, materialize(table, n, r, q, e, goals)


def constructions(n, indexed):
    output = []
    for word, expected in ((short_word(n), [5*n-4, 7*n-6]), (fast_word(n), [3*n-1]*2)):
        table = slots(word)
        results = [worst(table, n, r) for r in BITS]
        require([x[0] for x in results] == expected, "clock construction")
        row = dict(period=len(word), costs=expected)
        if indexed:
            real = evaluate(expand(dict(slots=table)), n, n)
            require(real["maximum"] == max(expected), "physical maximum")
            row["words"] = [record for _, record in results]
            row["challenge"] = challenge(n, table, len(word)-1)
        output.append(row)
    # After omitting phase zero, none of the first n-1 windows works.
    for skip, r in product(range(1, n), BITS):
        require(path(n, r, (fast_word(n)*2)[skip:skip+3*n-1]) is None, "shorter lookahead")
    return dict(n=n, short=output[0], fast=output[1])


def validate_all(config):
    return dict(periods=[shortest(n) for n in config["exact_periods"]],
                windows=[window(n) for n in config["exact_windows"]],
                guards=[parity(n, 6) for n in (2, 3, 4, 5)],
                simultaneous=[simultaneous(n) for n in config["exact_windows"] if n >= 3],
                examples=[constructions(n, n in config["full_physical"])
                          for n in range(2, config["constructions_through"]+1)])
