"""Finite upper constructions and exact small-state checks for anonymous learning."""
from collections import deque
from itertools import product

from .anonymous_memory import machine


def strikes(k):
    """Use 2k global states and no mutable decoder table."""
    def update(q, m, g):
        guess, count = divmod(q, k)
        a = m ^ (g*guess)
        if not g:
            return a, 1-m, q
        if count+1 < k:
            return a, 1-m, q+1
        return a, m, (1-guess)*k
    return machine(2*k, update)


def from_blank():
    """An error at a certified 1 under the original guess refutes that guess."""
    def update(q, m, g):
        a = m ^ (g*q)
        after = max(m, q)
        return a, (1-a) ^ (g*after), after
    return machine(2, update)


def ranks(rule, counts, relation):
    """Each bin consists of interchangeable bodies with the same label and goal access."""
    n = len(rule)//4
    domain = list(product(range(n), *(range(size+1) for size in counts)))
    left = dict.fromkeys(domain, 0)
    parents = {s: [] for s in domain}
    for state in domain:
        q, *ones = state
        for i, size in enumerate(counts):
            z = i % 2
            for m in (0, 1):
                if (ones[i] if m else size-ones[i]) == 0:
                    continue
                for g in range(2 if i < 2 else 1):
                    edit = rule[4*q+2*m+g]
                    if edit % 2 == z ^ (relation*g):
                        continue
                    target = ones[:]
                    target[i] += edit//2 % 2-m
                    parents[edit//4, *target].append(state)
                    left[state] += 1
    queue = deque(s for s in domain if not left[s])
    values = dict.fromkeys(domain, 0)
    while queue:
        s = queue.popleft()
        for p in parents[s]:
            left[p] -= 1
            values[p] = max(values[p], values[s]+1)
            if not left[p]:
                queue.append(p)
    return {s: (None if left[s] else values[s]) for s in domain}


def small_cycle(table, relation):
    """Two actual bodies, fixed z=(0,1), all starts. Test the failure graph."""
    n = len(table)//4
    mark = [0]*(4*n)

    def visit(s):
        if mark[s]:
            return mark[s] == 1
        mark[s] = 1
        for b in range(2):
            m = s >> b & 1
            for g in (0, 1):
                edit = table[4*(s//4)+2*m+g]
                if edit & 1 != b ^ (relation*g):
                    encoded = (s % 4) ^ ((m ^ (edit >> 1 & 1)) << b)
                    if visit(4*(edit//4)+encoded):
                        return True
        mark[s] = 2
        return False

    return any(visit(s) for s in range(len(mark)))


def small_controller_checks():
    one = sum(not any(small_cycle(table, r) for r in (0, 1))
              for table in product(range(4), repeat=4))
    blank = sum(all(ranks(table, (1, 1), r)[0, 0, 0] is not None for r in (0, 1))
                for table in product(range(4), repeat=4))
    # For each r a finite error graph must have a sink with both classes correct.
    # Two global states force a distinct perfect decoder in each orientation.
    remaining, successes = 0, []
    for first, sign0, sign1 in product((0, 1), repeat=3):
        outputs = [m ^ (sign0 if q == 0 else sign1) ^ (g*(first ^ q))
                   for q, m, g in product((0, 1), repeat=3)]
        edits = [[2*target+a for target in range(4) if target != i//2]
                 for i, a in enumerate(outputs)]
        for table in product(*edits):
            remaining += 1
            if not any(small_cycle(table, r) for r in (0, 1)):
                successes.append(table)
    return dict(single=one, single_blank=blank, after_decoder_test=remaining, two=successes)


def replay(table, r, z, state, local, word):
    """Every question on a worst path must actually be answered incorrectly."""
    local = list(local)
    for b, g in word:
        code = table[4*state+2*local[b]+g]
        if code & 1 == z[b] ^ (g*r):
            raise ValueError("unexpected success in mistake witness")
        local[b], state = code//2 % 2, code//4
    return [state, local]


def achieving(k, n):
    z = [0]*(k-1)+[1]*(n-k+1)
    clean = [[b, 1] for b in range(k-1)]+[[b, 0] for b in range(k-1, n)]
    clean += [[k-1, 1]]+[[b, 0] for b in range(k-1)]
    robust = [[b, 1] for b in range(k)]+[[k-1, 0]]
    robust += [[0, 1], [0, 0]]*(k-1)+[[0, 1]]+[[b, 0] for b in range(k, n)]
    if len(clean) != n+k or len(robust) != n+2*k:
        raise ValueError("mistake total")
    if replay(from_blank(), 1, z, 0, [0]*n, clean) != [1, z]:
        raise ValueError("blank terminal state")
    for r in (0, 1):
        if replay(strikes(k), r, z, r*k, [1-v for v in z], robust) != [r*k, z]:
            raise ValueError("robust terminal state")
    return dict(z=z, blank=clean, robust=robust)


def capacity_checks():
    clean, robust = [], []
    for k in range(2, 10):
        for zeros, r in product(range(1, k), (0, 1)):
            for extra in ((0, 0), (0, 2), (1, 1), (2, 0)):
                counts = (zeros, k-zeros)+extra
                result = ranks(from_blank(), counts, r)
                fixed = [result[h, 0, 0, 0, 0] for h in (0, 1)]
                if fixed[0] is None or fixed[0] > sum(counts)+k:
                    raise ValueError("failure from prescribed start")
                clean.append([k, zeros, r, *extra, *fixed])
            if k <= 8:
                result = ranks(strikes(k), (zeros, k-zeros), r)
                if None in result.values() or max(result.values()) != 3*k:
                    raise ValueError("robust strike bound")
                robust.append([k, zeros, r, max(result.values())])
    loop = [[0, 1], [0, 0]]
    if replay(from_blank(), 0, [0, 1], 1, [0, 0], loop) != [1, [0, 0]]:
        raise ValueError("damaged-start cycle")
    return dict(blank=clean, strikes=robust, reset_rule=from_blank(), damaged_loop=loop,
                achieving=[achieving(k, k+2) for k in (2, 3, 4, 8, 16, 32, 64)])
