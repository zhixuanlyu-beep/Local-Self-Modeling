"""Alternating phases with a shared boundary failure, for arbitrary resets.

The compact digit is d + 2*f + 4*q'. The command is m XOR d, the write
on failure is m XOR f. Correct answers leave the complete state fixed.
"""
from hashlib import sha256
from itertools import product
from pathlib import Path

from .anonymous_ramp import depths, physical, steps
from .validation import canonical_json

MODES = ("threshold", "omit_hold", "always_keep", "always_reverse")


def policy(n, limit=None, mode="threshold"):
    if type(n) is not int or n < 2:
        raise ValueError("need at least two bodies")
    if limit is None:
        limit = (n+1)//2
    if type(limit) is not int or not 1 <= limit < n or mode not in MODES:
        raise ValueError("invalid phase policy")
    return limit


def domain(n):
    """Active relation, active and previous signs, interior clock, displacement."""
    return [(r, s, t, h, delta) for r, s, t in product((0, 1), (-1, 1), (-1, 1))
            for h in range(n) for delta in range(-h-1, h+1)]


def update(n, limit, mode, state, g):
    r, s, t, h, delta = state
    d = int(s > 0) ^ (r*g)
    w = s*(1-2*g)
    if h < n-1:
        return d, 1, (r, s, t, h+1, delta+t*w)
    # A hold still tests a unit of capacity at the virtual endpoint.
    keep = delta >= -limit+int(w != t)
    if mode == "omit_hold":
        keep = delta >= -limit
    elif mode == "always_keep":
        keep = True
    elif mode == "always_reverse":
        keep = False
    new_sign = t if keep else -t
    flip = int(w == new_sign)
    return d, flip, (1-r, new_sign, s, 0, flip-1)


def slots(n, limit=None, mode="threshold"):
    limit = policy(n, limit, mode)
    states = domain(n)
    indices = {row: i for i, row in enumerate(states)}
    table = []
    for state in states:
        for g in (0, 1):
            d, f, new = update(n, limit, mode, state, g)
            table.append(d+2*f+4*indices[new])
    return table


def cost(n, limit=None):
    limit = policy(n, limit)
    return 2*n-1+max(limit, n-limit)


def goals(n, limit=None, retain=True):
    """The two possible ties, one just above and one just below the threshold."""
    limit = policy(n, limit)
    correction = (n-1+limit) % 2
    displacement = -limit+(correction if retain else -correction)
    descending = (n-1-displacement)//2
    boundary = correction if retain else 1-correction
    length = limit if retain else n-limit
    return [0]*n+[1]*descending+[0]*(n-1-descending)+[boundary]+[0]*(length-1)


def maximum(table, n, r, limit, mode):
    rank = depths(table, n, r)
    value = max(rank)
    if mode == "threshold":
        left = domain(n).index((r, 1, 1, 0, 0))
        if rank[left*(n+1)] != value or value != cost(n, limit):
            raise ValueError("wrong phase maximum")
        return [physical(table, n, r, left, 0, goals(n, limit, retain))
                for retain in (True, False)]
    s = rank.index(value)
    q, e = divmod(s, n+1)
    word = []
    while rank[s]:
        g, s = next((g, t) for g, t in steps(table, n, r, s) if rank[t]+1 == rank[s])
        word.append(g)
    return [physical(table, n, r, q, e, word)]


def arithmetic(n):
    checked = 0
    for limit in range(1, n):
        excess = max(limit, n-limit)
        # For a prohibited window, i+j=n+excess+1 and j >= excess+1.
        for delta, charge in product(range(-n, n), (0, 1)):
            if delta >= -limit+charge:
                span = n+excess+1+delta-charge
            else:
                span = excess+1-delta-(1-charge)
            if span <= n:
                raise ValueError("seam did not exceed available width")
            checked += 1
    return checked


def panel(n, limit, mode):
    table = slots(n, limit, mode)
    peaks = [maximum(table, n, r, limit, mode) for r in (0, 1)]
    return dict(n=n, limit=limit, mode=mode, states=len(table)//2,
                digest=sha256(canonical_json(table)).hexdigest(), paths=peaks)


def study(plan, **_):
    check = Path(__file__).resolve().parents[1]/"experiments/anonymous-overlap-checks.json"
    rows = []
    for n in range(2, 33):
        c = (n+1)//2
        for limit in range(1, n) if n <= 14 else [c]:
            rows.append(panel(n, limit, "threshold"))
        if n <= 14:
            rows.extend(panel(n, c, mode) for mode in MODES[1:])
    return dict(checks=sha256(check.read_bytes()).hexdigest(), rows=rows,
                arithmetic=[arithmetic(n) for n in range(2, 129)])
