"""A ceil(3k/2)-state orientation family for arbitrary starts and n=k.

Slot 2*q+g stores (a XOR m) + 2*(new_m XOR m) + 4*new_q.
Edges are mistakes. Successful queries leave both levels of state alone.
"""
from collections import deque
from hashlib import sha256
from pathlib import Path

from .anonymous_capacity import replay
from .anonymous_exact import expand
from .anonymous_suffix import worst_word


def slots(k, free=None):
    """S=0, G=1, H=2, C_i=3+i, D_j=k+j for j>=1. D_0 means S."""
    if type(k) is not int or k < 4:
        raise ValueError("ramp requires k >= 4")
    if free is None:
        free = k//2-2
    if type(free) is not int or not 0 <= free <= k-2:
        raise ValueError("invalid count of unrestricted forward steps")
    a = k-2-free
    table = [6, 12, 1, 1, 7, 11]
    for i in range(k-2):
        advance = 4*(4+i if i < k-3 else 2)+3
        exit_step = 4*(k+i if i else 0)+2
        table.extend([exit_step if i < a else advance, advance])
    for j in range(1, a):
        if j == 1:
            table.extend([4*(k+1)+2, 2])
        else:
            table.extend([4*(k+j-1)+2]*2)
    return table


def controller(k):
    if type(k) is not int or k < 2:
        raise ValueError("need both labels")
    if k == 2:
        return [2, 4, 2, 11, 5, 11]
    if k == 3:
        return [10, 4, 10, 11, 14, 15, 17, 17, 18, 2]
    return slots(k)


def costs(k):
    """Per-relation maximum over all global states and all local assignments."""
    if type(k) is not int or k < 4:
        raise ValueError("cost identity requires k >= 4")
    a = (k+1)//2
    return a*(2*k-a+1)+k-2, a*(a-1)+(k-a)*(k+1)+k+2


def steps(table, k, r, s):
    q, e = divmod(s, k+1)
    for g in (0, 1):
        v = table[2*q+g]
        u = 1 ^ (v % 2) ^ (r*g)
        if e if u else k-e:
            yield g, (v//4)*(k+1)+e+(1-2*u)*(v//2 % 2)


def depths(table, k, r):
    """Compute suffix ranks by peeling sinks in the mismatch graph."""
    size = len(table)//2*(k+1)
    parents, remaining, rank = [[] for _ in range(size)], [0]*size, [0]*size
    for s in range(size):
        for _, t in steps(table, k, r, s):
            parents[t].append(s)
            remaining[s] += 1
    leaves = deque(i for i, out in enumerate(remaining) if not out)
    while leaves:
        t = leaves.popleft()
        for s in parents[t]:
            remaining[s] -= 1
            rank[s] = max(rank[s], rank[t]+1)
            if not remaining[s]:
                leaves.append(s)
    if any(remaining):
        raise ValueError("cycle in mismatch graph")
    return rank


def physical(table, k, r, q, e, goals, extra=False):
    """Lift to explicit body indices. 2 as a goal selects the extra body at goal 0."""
    n = k+int(extra)
    z = [0]+[1]*(n-1)
    initial = [value ^ int(i < e) for i, value in enumerate(z)]
    state, word = q, []
    for signal in goals:
        g = signal % 2
        v = table[2*state+g]
        u = 1 ^ (v & 1) ^ (r*g)
        if signal == 2:
            if not extra:
                raise ValueError("missing goal-zero body")
            i = k
        else:
            i = e-u
            if not 0 <= i < k:
                raise ValueError("no representative with that mismatch")
            e += (1-2*u)*(v//2 % 2)
        word.append(2*i+g)
        state = v//4
    rule = expand(dict(slots=table))
    end = replay(rule, r, z, q, initial, [divmod(code, 2) for code in word])
    return dict(r=r, q=q, local=initial, word=word, final=end)


def maximum(table, k, r):
    ranks = depths(table, k, r)
    q, e = (2, 0) if not r else (4, k)
    s = q*(k+1)+e
    total = max(ranks)
    if total != costs(k)[r] or ranks[s] != total:
        raise ValueError("maximum mismatch")
    goals = []
    while ranks[s]:
        g, s = next((g, t) for g, t in steps(table, k, r, s) if ranks[t]+1 == ranks[s])
        goals.append(g)
    return physical(table, k, r, q, e, goals)


def bad_cycles(k):
    """Both a too-early release and one additional restricted body break the rule."""
    a = (k+1)//2
    # Enter S with e=a-1. In r=1 take a-1 negative steps, then all positive.
    # If k is even, one H self-loop removes the single excess increment.
    early = [1]*a+[0]*(k-a-1)+[1]*int(k % 2 == 0)+[0, 1]
    first = physical(slots(k, k-1-a), k, 1, 0, a-1, early)
    # In r=0 divert H's increase and the next S correction to the spare body.
    restricted = [1]*(k-1)+[2, 0, 2, 0]+[0, 0]*(k-2)
    second = physical(slots(k), k, 0, 0, 1, restricted, extra=True)
    for word in (first, second):
        if word["final"] != [word["q"], word["local"]]:
            raise ValueError("negative control did not close")
    return first, second


def study(plan, **_):
    checks = Path(__file__).resolve().parents[1]/"experiments/anonymous-ramp-checks.json"
    small = []
    for k in (2, 3):
        rule = expand(dict(slots=controller(k)))
        small.append(dict(rule=rule, **worst_word(rule, k, k)))
    panels = []
    for k in range(4, 129):
        table = controller(k)
        if len(table) != 2*((3*k+1)//2):
            raise ValueError("state count")
        maxima = [maximum(table, k, r) for r in (0, 1)]
        early, extra = bad_cycles(k)
        panels.append(dict(k=k, slots=table, maxima=maxima, early=early, extra=extra))
    return dict(checks=sha256(checks.read_bytes()).hexdigest(), small=small, panels=panels)
