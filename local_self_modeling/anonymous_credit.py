"""Build finite adversary certificates, and check the population encoding."""
from functools import cache
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .validation import read_json


def load_strategies():
    """Synthesize afresh. No dependency on a SAT solver or on an existing archive."""
    with TemporaryDirectory() as path:
        exe = Path(path)/"history"
        src = Path(__file__).resolve().parents[1]/"scripts/solve_anonymous_history.cpp"
        subprocess.run(["g++", "-O3", "-std=c++17", str(src), "-o", str(exe)], check=True)
        data = subprocess.check_output([str(exe)])
    proofs = [read_json(line) for line in data.splitlines()]
    if [(p["k"], p["n"]) for p in proofs] != [
            (k, n) for k in range(2, 9) for n in range(2*k-2, 2*k+2)]:
        raise ValueError("incomplete proof panel")
    return proofs


def update(group, m, g, b):
    total = list(group[:2])
    eligible = list(group[2:4])
    # Require a token before making the edit. Only a goal-one question
    # requires this to be an eligible body.
    total[m] = max(1, total[m])
    eligible[m] = max(g, eligible[m])
    if m != b:
        total[m] -= 1
        total[b] += 1
        eligible[m] = max(0, eligible[m]-1)
        eligible[b] += g
    return (*total, *eligible, max(group[4], sum(eligible)))


def possible(group, size, eligible):
    t0, t1, a0, a1, peak = group
    if t0+t1 > size or peak > eligible:
        return set()
    return {(x, e) for e in range(a1, eligible-a0+1)
            for x in range(max(e, t1), min(e+size-eligible, size-t0)+1)}


def check_sufficient_statistic(size, eligible):
    """Exhaust every reachable single-class summary against the explicit belief."""
    first = (0,)*5
    stack, seen = [first], {first}
    while stack:
        key = stack.pop()
        before = possible(key, size, eligible)
        for m, g, b in product(range(2), repeat=3):
            after = set()
            for x, e in before:
                if (e if m else eligible-e):
                    after.add((x+b-m, e+b-m))
                if g == 0 and (x-e if m else size-eligible-x+e):
                    after.add((x+b-m, e))
            nxt = update(key, m, g, b)
            if possible(nxt, size, eligible) != after:
                raise ValueError(f"incorrect compressed belief at {key} for {(m, g, b)}")
            if after and nxt not in seen:
                stack.append(nxt)
                seen.add(nxt)
    return len(seen)


def validate(proof):
    """Follow every action against the stored goal policy. No backward synthesis."""
    n, k = proof["n"], proof["k"]
    exceptions = {tuple(row) for row in proof["exceptions"]}
    used = set()

    def fits(w):
        return w[0]+w[1]+w[5]+w[6] <= n and max(w[4], 1)+max(w[9], 1) <= k

    def change(world, label, g, b):
        groups = [world[:5], world[5:]]
        groups[label] = update(groups[label], 0, g, b)
        if b:
            groups = [(v, u, d, c, p) for u, v, c, d, p in groups]
        return groups[0]+groups[1]

    def visit(a, b, left):
        for w in (a, b):
            if fits(w) and w[0]+w[1]+w[5]+w[6]+left <= n:
                return
        if not fits(a) or not fits(b) or not left:
            raise ValueError("invalid stopping rule")
        x, y = a[5:]+a[:5], b[5:]+b[:5]
        expand(*min((a, b), (b, a), (x, y), (y, x)), left)

    @cache
    def expand(a, b, left):
        key = (left, *a, *b)
        goal = int(any(a) and (a[0]+b[0] == 0 or a[5]+b[5] == 0))
        if key in exceptions:
            goal ^= 1
            used.add(key)
        for y, bit in product(range(2), repeat=2):
            visit(change(a, y, goal, bit), change(b, y ^ goal, goal, bit), left-1)

    visit((0,)*10, (0,)*10, proof["depth"])
    seen = expand.cache_info().currsize
    expand.cache_clear()
    if seen != proof["nodes"] or exceptions != used or len(used) != len(proof["exceptions"]):
        raise ValueError("unused or incorrect adversary certificate")
    return seen
