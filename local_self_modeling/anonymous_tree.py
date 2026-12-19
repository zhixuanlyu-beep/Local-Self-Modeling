"""Trusted-history mistake bounds for anonymous bodies with arbitrary local contents.

The learner never observes the body index or a goal-zero body's eligibility.
A successful query leaves the explicit upper policies unchanged.
"""
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path

from .anonymous_capacity import ranks, strikes


def bound(n, k):
    if not 2 <= k <= n:
        raise ValueError("need 2 <= k <= n")
    return n+min(n, 2*k)-int(n == 2*k)


# During the initial phase track the number of failures, goal-one failures
# and the last written value for each label inferred under inversion.
START = (0, 0, -1, -1)


def predict(q, m, g):
    if isinstance(q, int):
        return m ^ q ^ g
    return m


def repair(n, k, q, m, g):
    """Called only after a failure. An integer state fixes the inversion encoding."""
    if isinstance(q, int):
        return q, 1-m
    count, aux, *last = q
    z = (1-m) ^ g  # label if the true relation is inversion
    if count == n:
        # A further failure rules out copy. Align with the *other* label's token.
        sign = last[1-z] ^ (1-z) if -1 not in last else 0
        return sign, z ^ sign
    if n != 2*k:
        # Below equality only the total failure counter is needed.
        return (count+1, 0, -1, -1), 1-m
    last[z] = 1-m
    aux = min(k, aux+g)
    if count+1 == n and -1 in last and aux == k:
        # k distinct goal-one corrections of the same class cannot occur under copy.
        return last[z] ^ z, 1-m
    return (count+1, aux, *last), 1-m


def policy_cost(n, k, counts, r):
    """All local starts for one fixed label distribution and relation."""
    ranges = tuple(range(c+1) for c in counts)
    if n > 2*k:
        values = ranks(strikes(k), counts, r)
        return max(values[0, *x] for x in product(*ranges)), len(values)

    @cache
    def value(q, ones):
        worst = 0
        for i, size in enumerate(counts):
            for m in (0, 1):
                if not (ones[i] if m else size-ones[i]):
                    continue
                for g in range(2 if i < 2 else 1):
                    if predict(q, m, g) == (i % 2) ^ (g*r):
                        continue
                    state, b = repair(n, k, q, m, g)
                    nxt = ones[:i]+(ones[i]+b-m,)+ones[i+1:]
                    worst = max(worst, 1+value(state, nxt))
        return worst

    cost = max(value(START, ones) for ones in product(*ranges))
    states = value.cache_info().currsize
    value.cache_clear()
    return cost, states


def all_starts(n, k):
    cells = []
    for zero, extra, r in product(range(1, k), range(n-k+1), range(2)):
        counts = (zero, k-zero, extra, n-k-extra)
        cost, states = policy_cost(n, k, counts, r)
        cells.append([zero, extra, r, cost, states])
    if max(row[3] for row in cells) != bound(n, k):
        raise ValueError(f"wrong upper cost at n={n}, k={k}")
    return dict(n=n, k=k, cells=cells)


def belief_arena(n, k, blind=False):
    """Build the possible failure transitions using anonymous population counts.

    Each mask denotes a set of physical possibilities. Transitions with the
    same offset are batched into a single shift. The blind control reads g
    and is restricted to m XOR d and a flip decision independent of m.
    """
    if blind:
        states = list(product((0, 1), range(k+1), range(n-k+1)))
    else:
        states = []
        for r, a, b in product(range(2), range(1, k), range(n-k+1)):
            sizes = (a, k-a, b, n-k-b)
            states.extend((r, sizes, x) for x in product(*(range(s+1) for s in sizes)))
    pos = {s: i for i, s in enumerate(states)}
    shifts = {key: {} for key in product(range(2), repeat=3 if blind else 4)}

    def append(key, before, after):
        delta = pos[after]-before
        shifts[key][delta] = shifts[key].get(delta, 0) | (1 << before)

    for i, state in enumerate(states):
        if blind:
            r, e, t = state
            for g, d, flip in shifts:
                wrong = (1-d) ^ (r*g)
                change = (1-2*wrong)*flip
                if (e if wrong else k-e):
                    append((g, d, flip), i, (r, e+change, t))
                if not g and (t if wrong else n-k-t):
                    append((g, d, flip), i, (r, e, t+change))
            continue
        r, sizes, x = state
        for z, size in enumerate(sizes):
            for m in (0, 1):
                if not (x[z] if m else size-x[z]):
                    continue
                for g, b in product(range(2 if z < 2 else 1), (0, 1)):
                    y = (z % 2) ^ (r*g)
                    target = x[:z]+(x[z]+b-m,)+x[z+1:]
                    append((m, g, y, b), i, (r, sizes, target))
    return (1 << len(states))-1, {key: tuple(v.items()) for key, v in shifts.items()}


def game(n, k, blind=False):
    """Exact finite minimax. Test both sides of the claimed threshold."""
    root, moves = belief_arena(n, k, blind)
    if blind:
        options = [[(g, d, f) for d, f in ((0, 1), (1, 1), (0, 0), (1, 0))] for g in (1, 0)]
    else:
        options = [[(m, g, y, bit) for bit in (1-m, m) for y in (1-m, m)]
                   for m, g in product((0, 1), (1, 0))]

    @cache
    def after(mask, key):
        out = 0
        for delta, valid in moves[key]:
            out |= (mask & valid) << delta if delta >= 0 else (mask & valid) >> -delta
        return out

    @cache
    def win(mask, remaining):
        if not mask:
            return True
        if remaining < 0:
            return False
        return all(any(win(after(mask, key), remaining-1) for key in choices) for choices in options)

    cost = bound(n, k)+int(blind and n == 2*k)
    if win(root, cost-1) or not win(root, cost):
        raise ValueError(f"minimax prediction failed at {(n, k, blind)}")
    win.cache_clear()
    after.cache_clear()
    return [n, k, root.bit_length(), cost]


def alternating(rule, initial, n):
    """Realize 2n forced failures when all n bodies admit both goals."""
    q, m, answers = initial, 0, []
    for i in range(2*n):
        g = i % 2
        item = rule[4*q+2*m+g]
        answers.append((m, g, 1-(item % 2)))
        q, m = item//4, (item//2) % 2
    changes = sum(a[2] != b[2] for a, b in zip(answers, answers[1:]))
    r = int(changes >= n)
    z, local, word = [], [], []
    for m, g, y in answers:
        label = y ^ (g*r)
        if not z or z[-1] != label:
            z.append(label)
            local.append(m)
        word.append([len(z)-1, g])
    if len(z) > n:
        raise ValueError("too many runs")
    while len(z) < n:
        z.append(1-z[0])
        local.append(0)
    return dict(states=len(rule)//4, initial=initial, n=n, z=z, local=local,
                relation=r, changes=changes, word=word)


def study(plan, **_):
    from .anonymous_memory import random_table
    from .anonymous_credit import check_sufficient_statistic, load_strategies, validate

    folder = Path(__file__).resolve().parents[1]/"experiments"
    extra = ["anonymous-history-law", "anonymous-credit"]
    protocols = {name: sha256((folder/(name+".json")).read_bytes()).hexdigest() for name in extra}
    examples = []
    for n, q in product((2, 3, 5, 8, 16, 64, 256), (1, 3, 11)):
        table = random_table(q, 71+n)
        examples.append(dict(rule=table, **alternating(table, q-1, n)))
    strategies = load_strategies()
    for proof in strategies:
        if proof["k"] <= 5:
            validate(proof)
    exact = {(n, k) for n in range(2, 7) for k in range(2, n+1)}
    exact.update((n, k) for k in range(2, 9) for n in (k, k+1))
    exact.update(((17, 2), (12, 3)))
    return dict(protocols=protocols, alternating=examples, strategies=strategies,
                statistics=[[n, k, check_sufficient_statistic(n, k)]
                            for n in range(1, 9) for k in range(1, n+1)],
                exact=[game(n, k) for n, k in sorted(exact)],
                blind=[game(n, k, True) for k in range(2, 7)
                       for n in (2*k-1, 2*k, 2*k+1)],
                policy=[all_starts(n, k) for k in range(2, 7)
                        for n in sorted({k, k+1, 2*k-1, 2*k, 2*k+1})])
