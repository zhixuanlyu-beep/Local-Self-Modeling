"""Meet in the middle on clock periods and prepend rows to bounded words."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json

if __package__:
    from .audit_anonymous_general import indexed, require, witness
else:
    from audit_anonymous_general import indexed, require, witness

ROOT = Path(__file__).resolve().parents[1]
ROWS = tuple(product(range(4), repeat=2))


def adjacency(n, row):
    for r, e in product(range(2), range(n+1)):
        index = r*(n+1)+e
        destinations = []
        for goal, code in enumerate(row):
            displacement = 1 if (code+goal*r) % 2 else -1
            if 0 <= e+displacement <= n:
                destinations.append(index+displacement*(code//2))
        yield destinations


def join(first, second):
    return frozenset((x, z) for x, y in first for b, z in second if y == b)


def acyclic(edges):
    live = {x for x, _ in edges}
    while live:
        before = {x for x, y in edges if y in live}
        if before == live:
            return False
        live = before
    return True


def census(n):
    edges = [frozenset((i, j) for i, dest in enumerate(adjacency(n, row)) for j in dest)
             for row in ROWS]
    return period_counts(edges, 2*n+2, 2*n-1)


def period_counts(edges, width, limit):
    """Exclude every pair of half-words making a loop, then test longer cycles."""
    identity = frozenset((i, i) for i in range(width))
    parts = [Counter({identity: 1})]
    for _ in range((limit+1)//2):
        layer = Counter()
        for suffix in edges:
            for prefix, mult in parts[-1].items():
                layer[join(prefix, suffix)] += mult
        parts.append(layer)
    totals = []
    for length in range(1, limit+1):
        left = parts[length//2]
        right = list(parts[length-length//2].items())
        forbid = {}
        for i, (b, _) in enumerate(right):
            for v, w in b:
                forbid[w, v] = forbid.get((w, v), 0) | (1 << i)
        total = 0
        for a, k in left.items():
            mask = (1 << len(right))-1
            for key in a:
                mask &= ~forbid.get(key, 0)
            while mask:
                j = mask.bit_length()-1
                mask ^= 1 << j
                b, h = right[j]
                if acyclic(join(a, b)):
                    total += k*h
        totals.append(total)
    return totals


def frontier(pool, width, cap):
    """Remove dominated words in lexicographic order, indexing by coordinate."""
    bitsets = [[0]*(cap+1) for _ in range(width)]
    for vector in sorted(pool):
        dominated = -1
        for thresholds, h in zip(bitsets, vector):
            dominated &= thresholds[h]
            if not dominated:
                break
        if dominated:
            continue
        yield vector
        # Nested thresholds encode all preceding surviving words.
        bit = 1 << bitsets[0][-1].bit_length()
        for thresholds, h in zip(bitsets, vector):
            for j in range(h, cap+1):
                thresholds[j] |= bit


def backwards(n):
    """Compute longest prefixes from the beginning, as opposed to suffixes at the end."""
    m, cap = n+1, 3*n-2
    transitions = [list(adjacency(n, row)) for row in ROWS]
    values = [(0,)*(2*m)]
    counts = []
    for _ in range(4*n-2):
        pool = set()
        for future, moves in product(values, transitions):
            v = []
            for successors in moves:
                child = 1+max((future[j] for j in successors), default=-1)
                if child > cap:
                    break
                v.append(child)
            else:
                a, b = v[:m], v[m:]
                parts = sorted((min(a, a[::-1]), min(b, b[::-1])))
                pool.add(tuple(parts[0]+parts[1]))
        values = list(frontier(pool, 2*m, cap))
        counts.append(len(values))
    return counts


def direct_table(n, short):
    """Make a full rule by decoding each phase and local bit independently."""
    rule = []
    period = 2*n-int(short)
    for q, m, g in product(range(period), range(2), range(2)):
        if short:
            flip = q not in (0, n-1)
            d = (q != 0) ^ (g and q >= n)
        else:
            flip = not (g == 1 and q % n == n-1)
            d = g and q >= n
        rule.append(4*((q+1) % period)+2*(m ^ flip)+(m ^ d))
    return rule


def fixed_cost(n, rule, r):
    """Back up an entire period until the horizon no longer changes the costs."""
    period = len(rule)//4
    value = [0]*(n+1)
    for _ in range(n+2):
        last = value
        peak = 0
        for q in reversed(range(period)):
            current = [0]*(n+1)
            for g in range(2):
                edit = rule[4*q+g]
                drift = 1 if (edit+g*r) % 2 else -1
                jump = drift*((edit % 4)//2)
                for i in range(n+1):
                    if 0 <= i+drift <= n:
                        current[i] = max(current[i], value[i+jump]+1)
            value = current
            peak = max(peak, max(value))
        if value == last:
            return peak
    raise ValueError("period did not stabilize")


def parity_counts(n, length):
    # 0,1,2 denote decrease, increase, free flip. The final three are holds.
    masks = Counter({(frozenset(range(0, n+1, 2)), frozenset(range(1, n+1, 2))): 1})
    for _ in range(length):
        layer = Counter()
        for initial, cardinality in masks.items():
            for code in range(6):
                def transition(states):
                    return frozenset(e+d*(code < 3) for e in states for d in (-1, 1)
                                     if (code % 3 == 2 or code % 3 == int(d > 0)) and 0 <= e+d <= n)
                layer[tuple(map(transition, initial))] += cardinality
        masks = layer
    counts = [0]*4
    for (even, odd), number in masks.items():
        counts[int(bool(even))+2*bool(odd)] += number
    return counts


def audit():
    checks = (ROOT/"experiments/anonymous-clock-checks.json").read_bytes()
    with gzip.open(ROOT/"results/anonymous-clock.json.gz") as src:
        report = json.load(src)["result"]
    require(report["checks"] == sha256(checks).hexdigest(), "check list drift")
    config = json.loads(checks)["validation"]
    for row, n in zip(report["periods"], config["exact_periods"], strict=True):
        require(row["n"] == n and row["finite"] == census(n) == [0]*(2*n-2)+[8*(2*n-1)],
                "period count")
    for row, n in zip(report["windows"], config["exact_windows"], strict=True):
        counts = backwards(n)
        require(row["n"] == n and row["layers"] == counts and counts[-1] == 0
                and all(counts[:-1]), "backward horizon")
    for row, n in zip(report["guards"], range(2, 6), strict=True):
        require(row["n"] == n and row["length"] == 6 and row["counts"] == parity_counts(n, 6),
                "initial parity")
    for item, n in zip(report["examples"], range(2, config["constructions_through"]+1), strict=True):
        require(item["n"] == n, "population")
        for kind, target in (("short", [5*n-4, 7*n-6]), ("fast", [3*n-1]*2)):
            row = item[kind]
            rule = direct_table(n, kind == "short")
            require(row["period"] == len(rule)//4, "period")
            require([fixed_cost(n, rule, r) for r in (0, 1)] == row["costs"] == target, "costs")
            if n in config["full_physical"]:
                require(indexed(rule, n, n) == max(target), "indexed maximum")
                def check(path, length):
                    witness(dict(witness=path, maximum=length, states=row["period"],
                                 n=n, k=n, rule=rule))
                for r, word in enumerate(row["words"]):
                    require(word["r"] == r, "wrong relation")
                    check(word, target[r])
                scan = row["challenge"]
                require(0 <= scan["skipped"] < n and scan["initial"] ==
                        (scan["scan_start"]+scan["skipped"]) % row["period"], "skipped prefix")
                check(scan, 3*n-1)
    print("Verified period counts, backward windows, parity and both clock families through n=64.")


if __name__ == "__main__":
    audit()
