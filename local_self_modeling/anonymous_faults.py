"""Interpolate between a trusted reset and arbitrary local contents."""
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path

from .anonymous_capacity import achieving, replay, strikes
from .anonymous_memory import adversary, cases, machine
from .validation import read_json


def one_sided(budget):
    """Use B+1 counter values and one absorbing inversion hypothesis."""
    if type(budget) is not int or budget < 0:
        raise ValueError("a nonnegative integer fault budget is required")

    def update(q, m, g):
        after = min(budget+1, q+m)
        a = m ^ (g*int(q > budget))
        return a, (1-a) ^ (g*int(after > budget)), after
    return machine(budget+2, update)


def fault_game(rule, counts, relation, budget, arbitrary=False):
    """Longest reachable failure path, with zero-cost one-bit fault edges.

    An initial-only adversary can choose any vector with at most B ones.
    Online play starts from clean local zeros except in the arbitrary-start arm.
    Successful trials do not edit these rules and may be removed.
    """
    active = set()

    @cache
    def dfs(q, ones, left):
        key = q, ones, left
        if key in active:
            raise ValueError("unbounded errors reachable")
        active.add(key)
        best = 0
        for i, size in enumerate(counts):
            for m in (0, 1):
                if not (ones[i] if m else size-ones[i]):
                    continue
                new = ones[:i]+(ones[i]+1-2*m,)+ones[i+1:]
                if left:
                    best = max(best, dfs(q, new, left-1))
                for g in range(2 if i < 2 else 1):
                    edit = rule[4*q+2*m+g]
                    if edit & 1 == (i % 2) ^ (g*relation):
                        continue
                    bits = ones if (edit >> 1 & 1) == m else new
                    best = max(best, 1+dfs(edit >> 2, bits, left))
        active.remove(key)
        return best

    starts = product(*(range(size+1) for size in counts))
    if arbitrary:
        costs = [max(dfs(q, codes, budget) for codes in starts
                     for q in range(len(rule)//4))]
    else:
        costs = [max(dfs(0, codes, 0) for codes in starts if sum(codes) <= budget),
                 dfs(0, (0,)*len(counts), budget)]
    states = dfs.cache_info().currsize
    dfs.cache_clear()
    return [*costs, states]


def verify_path(table, z, r, state, local, path, budget, k):
    """Encode a local fault as [body, -1]. Return the final state and cost."""
    faults = 0
    local = list(local)
    for b, g in path:
        if not 0 <= b < len(z) or g not in (-1, 0, 1) or (g == 1 and b >= k):
            raise ValueError("out-of-domain query")
        if g == -1:
            local[b] ^= 1
            faults += 1
        else:
            state, local = replay(table, r, z, state, local, [(b, g)])
    if faults > budget:
        raise ValueError("too many faults")
    return state, local, len(path)-faults


def witness(n, k, budget):
    clean = achieving(k, n)
    z = clean["z"]
    initial = [[0, 1], [0, 0]]*budget+clean["blank"]
    online = [[0, 1], [0, -1]]*budget+initial
    for path, faults in ((initial, 0), (online, budget)):
        if verify_path(one_sided(budget), z, 1, 0, [0]*n, path, faults, k) != (
                budget+1, z, n+k+2*budget+faults):
            raise ValueError("one-sided cost")
    block = [[b, 1] for b in range(k)]+[[k-1, 0]]+[[b, 1] for b in range(k)]
    cyclic = (block+[[k-1, -1]])*budget+block+[[b, 0] for b in range(n) if b != k-1]
    for r in (0, 1):
        if verify_path(strikes(k), z, r, r*k, [1-v for v in z], cyclic, budget, k) != (
                r*k, z, n+budget+2*k*(budget+1)):
            raise ValueError("cyclic cost")
    return dict(k=k, n=n, budget=budget, z=z, initial=initial, online=online, cyclic=cyclic)


def study(plan, **_):
    protocol = Path(__file__).resolve().parents[1]/"experiments/anonymous-memory.json"
    forced = [dict(name=name, evidence=adversary(rule, q))
              for name, rule in cases(read_json(protocol.read_bytes()))
              for q in (0, len(rule)//4-1)]
    rows = []
    for k, budget in product(range(2, 7), range(4)):
        for n in (k, k+1):
            panel = []
            for zeros, r, x in product(range(1, k), range(2), range(n-k+1)):
                counts = (zeros, k-zeros, x, n-k-x)
                a, b, t = fault_game(one_sided(budget), counts, r, budget)
                c, s = fault_game(strikes(k), counts, r, budget, arbitrary=True)
                panel.append([zeros, r, x, a, b, c, t, s])
            worst = [max(row[i] for row in panel) for i in (3, 4, 5)]
            if worst != [n+k+2*budget, n+k+3*budget, n+budget+2*k*(budget+1)]:
                raise ValueError(f"fault bound at {(k, n, budget)}: {worst}")
            rows.append(dict(k=k, n=n, budget=budget, worst=worst, panel=panel))
    maxima = [witness(n, k, b) for k, b in product((2, 3, 5, 8, 16, 32), (0, 1, 2, 5, 11))
              for n in (k, k+3)]
    return dict(memory_protocol=sha256(protocol.read_bytes()).hexdigest(), forced=forced,
                games=rows, maxima=maxima)
