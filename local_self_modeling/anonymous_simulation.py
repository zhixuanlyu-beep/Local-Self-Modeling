"""Convert general failure tables to orientation rules on full populations.

The extra shared bit is the simulated local read. A projected failure has
a physical witness in the original rule at the boundary of a sorted prefix.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

from .anonymous_capacity import ranks, replay
from .anonymous_exact import expand
from .anonymous_ramp import depths, steps
from .anonymous_tree import START, predict, repair
from .validation import read_validation

ROOT = Path(__file__).resolve().parents[1]


def project(rule):
    """Compact (q,v),g -> (q',b),a XOR v,b XOR v. Ignore successful edits."""
    if not rule or len(rule) % 4 or any(type(x) is not int or not 0 <= x < len(rule)
                                       for x in rule):
        raise ValueError("invalid failure table")
    return [4*(digit//2) + ((digit % 4) ^ (3*(i//2 % 2)))
            for i, digit in enumerate(rule)]


def accessible(slots):
    """Keep states reachable abstractly from any (q,0), and return their names."""
    if not slots or len(slots) % 4:
        raise ValueError("expected a projected table")
    order = list(range(0, len(slots)//2, 2))
    where = {p: i for i, p in enumerate(order)}
    reduced = []
    for p in order:
        for g in (0, 1):
            digit = slots[2*p+g]
            target = digit//4
            if target not in where:
                where[target] = len(order)
                order.append(target)
            reduced.append(4*where[target]+digit % 4)
    return order, reduced


def canonical(n, v, e):
    if n < 2 or v not in (0, 1) or not 0 <= e <= n:
        raise ValueError("invalid sorted population")
    z = [v ^ ((e+i) % 2) for i in range(n)]
    return z, [b ^ int(i < e) for i, b in enumerate(z)]


def lift(rule, n, r, p, e, goals):
    """Translate projected failures to an indexed history of the original rule."""
    slots = project(rule)
    q, v = divmod(p, 2)
    z, local = canonical(n, v, e)
    word = []
    for g in goals:
        if g not in (0, 1):
            raise ValueError("invalid goal")
        digit = slots[2*p+g]
        u = 1 ^ (digit % 2) ^ (r*g)
        i = e-u
        if not 0 <= i < n:
            raise ValueError("unavailable mismatch class")
        word.append((i, g))
        e += (1-2*u)*(digit//2 % 2)
        p = digit//4
    final = replay(rule, r, z, q, local, word)
    if (z, final[1]) != canonical(n, p % 2, e) or final[0] != p//2:
        raise ValueError("failed physical lift")
    return dict(z=z, q=q, local=local, r=r, word=[2*i+g for i, g in word], final=final)


def identities(n):
    ones, checks = [0, 0], 0
    for v, e in product(range(2), range(n+1)):
        labels, bits = canonical(n, v, e)
        ones[v] = max(ones[v], sum(bits))
        for u, f, r, g in product(range(2), repeat=4):
            i = e-u
            if not 0 <= i < n:
                continue
            a = 1 ^ v ^ u ^ (r*g)
            if bits[i] != v or a == labels[i] ^ (r*g):
                raise ValueError("invalid boundary read")
            changed = bits.copy()
            changed[i] ^= f
            if (labels, changed) != canonical(n, v ^ f, e+f*(1-2*u)):
                raise ValueError("prefix not preserved")
            checks += 1
        if sum(bits) > (n+1)//2:
            # Every possible last flip from v=0 can supply this interior state.
            if n % 2 or not v or e % 2 == 0 or not 0 < e < n:
                raise ValueError("unexpected high-weight configuration")
            for sign in (-1, 1):
                old_z, old = canonical(n, 0, e-sign)
                if old_z != labels or sum(old) > n//2:
                    raise ValueError("missing low-weight predecessor")
    return dict(n=n, ones=ones, checks=checks)


def compare(records):
    histogram, per_start, total = Counter(), Counter(), 0
    paths = 0
    for record in records:
        rule = record["rule"]
        slots = project(rule)
        peaks = []
        for r in (0, 1):
            original = ranks(rule, (1, 1), r)
            projected = depths(slots, 2, r)
            peaks.append(max(projected))
            if max(original.values()) != record["costs"][r]:
                raise ValueError("source rank")
            counts = {}
            for s in sorted(range(len(projected)), key=projected.__getitem__):
                p, e = divmod(s, 3)
                z, local = canonical(2, p % 2, e)
                x, y = [local[z.index(label)] for label in (0, 1)]
                drop = original[p//2, x, y]-projected[s]
                if drop < 0:
                    raise ValueError("error inflation")
                per_start[drop] += 1
                # Count all legal goal strings including the empty one at each start.
                counts[s] = 1+sum(counts[t] for _, t in steps(slots, 2, r, s))
                paths += counts[s]
                total += 1
        histogram[max(record["costs"]), max(peaks)] += 1
    return dict(tables=len(records), starts=total, paths=paths,
                drops=sorted(per_start.items()),
                worst=[[x, y, value] for (x, y), value in sorted(histogram.items())])


def trusted(n, k):
    """Compile the previous reliable-history construction in discovery order."""
    if not 2 <= k <= n <= 2*k:
        raise ValueError("outside the reliable-history counter construction")
    queue, where, table = [START], {START: 0}, []
    for q in queue:
        for m, g in product(range(2), repeat=2):
            after, b = repair(n, k, q, m, g)
            if after not in where:
                where[after] = len(queue)
                queue.append(after)
            table.append(4*where[after]+2*b+predict(q, m, g))
    return table


def restricted():
    rule = trusted(4, 2)
    costs = []
    for extra, r in product(range(3), range(2)):
        values = ranks(rule, (1, 1, extra, 2-extra), r)
        costs.append(max(v for s, v in values.items() if s[0] == 0))
    slots = project(rule)
    table = expand(dict(slots=slots))
    z, local = [0, 1, 1, 1], [1, 0, 0, 0]
    prefix, loop = [1, 4, 3, 6], [1, 0]
    pivot = replay(table, 0, z, 0, local, [divmod(w, 2) for w in prefix])
    end = replay(table, 0, z, *pivot, [divmod(w, 2) for w in loop])
    if max(costs) != 7 or pivot != end:
        raise ValueError("incomplete partial-representative control")
    return dict(rule=rule, costs=costs, slots=slots, z=z, local=local, r=0, p=0,
                prefix=prefix, pivot=pivot, loop=loop)


def study(plan, **_):
    source = ROOT/"results/anonymous-exact.json.gz"
    survivors = read_validation(source)["result"]["scan"]["survivors"]
    histories = []
    for n in range(2, 65):
        rule = trusted(n, n)
        # Force an alternating sequence. The goal-only path must survive for one r,e.
        for r, e in product(range(2), range(n+1)):
            try:
                witness = lift(rule, n, r, 0, e, [0, 1]*n)
            except ValueError as exc:
                if str(exc) != "unavailable mismatch class":
                    raise
                continue
            histories.append(witness)
            break
        else:
            raise ValueError("missing trusted lower witness")
    return dict(source=sha256(source.read_bytes()).hexdigest(),
                identity=[identities(n) for n in range(2, 65)], trusted=histories,
                comparison=compare(survivors), restricted=restricted())
