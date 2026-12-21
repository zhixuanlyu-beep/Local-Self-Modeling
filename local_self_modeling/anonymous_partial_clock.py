"""Clocks when only k out of n bodies have both goals.

All witnesses keep one fixed set of numbered bodies. A deleted row in the
counting argument becomes a real goal-zero error on a fresh single-goal body.
"""
from argparse import ArgumentParser
from collections import deque
from hashlib import sha256
from itertools import product
from json import dumps
from pathlib import Path

from .anonymous_capacity import replay
from .anonymous_clock import BITS, fast_word, slots, validate
from .anonymous_exact import expand
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT/"experiments/anonymous-partial-clock-checks.json"


def parameters(n, k, h=None):
    if type(n) is not int or type(k) is not int or not 2 <= k <= n:
        raise ValueError("expected n >= k >= 2")
    if h is not None and (type(h) is not int or h < k):
        raise ValueError("the two-block construction requires h >= k")


def cost(n, k, h):
    parameters(n, k, h)
    laps, residue = divmod(n-k, h-k+1)
    return 2*h*laps+h-1+2*k+residue


def optimum(n, k):
    parameters(n, k)
    return 2*n+k-1


def materialize(n, k, table, r, q, e, y, script):
    """Select the first body on the required side of each mismatch cut."""
    labels = [0]+[1]*(n-1)
    local = [z ^ int(i < e if i < k else i-k < y) for i, z in enumerate(labels)]
    initial, fresh, word = q, k, []
    for code in script:
        g = int(code == 1)
        edit = table[2*q+g]
        needed = 1 ^ (edit & 1) ^ (r*g)
        change = (1-2*needed)*(edit//2 % 2)
        if code is None:
            # These bits have never been read. Pick their initial values once.
            if y or fresh >= n:
                raise ValueError("fresh body budget")
            i = fresh
            fresh += 1
            local[i] = labels[i] ^ needed
        elif code == 2:
            if fresh > k or not 0 <= y-needed < n-k:
                raise ValueError("invalid single-goal body")
            i = k+y-needed
            y += change
        else:
            if code not in BITS or not 0 <= e-needed < k:
                raise ValueError("invalid representative")
            i = e-needed
            e += change
        word.append([i, g])
        q = edit//4
    rule = expand(dict(slots=table))
    final = replay(rule, r, labels, initial, local, word)
    if final[0] != q:
        raise ValueError("shared endpoint")
    return dict(r=r, z=labels, local=local, initial=initial, word=word, final=final)


def attaining(n, k, h, r=0):
    """An exact worst path for both priorities and every block length h >= k."""
    parameters(n, k, h)
    if r not in BITS:
        raise ValueError("invalid relation")
    d = h-k+1
    laps, residue = divmod(n-k, d)
    start = r*h+h-k-residue
    script = [None]*residue+[0]*(k-1)+[1]
    # Each gap starts at one mismatch. Arrive at k-1 or k, then at k-1.
    rise = k-2+d % 2
    gap = [1]*rise+[0, 1]*((h-1-rise)//2)+[1-d % 2]
    full = [None]*d+[0]*(k-2)+[1]
    script += (gap+full)*laps+gap+[0]*(k-1)
    if len(script) != cost(n, k, h) or script.count(None) != n-k:
        raise ValueError("incorrect gap or residue")
    return materialize(n, k, slots(fast_word(h)), r, start, k, 0, script)


def fewest_fresh(k, r, rows):
    """Least number of deleted rows and an attaining script for this window."""
    values = [0]*(k+1)
    history = []
    for row in rows:
        after = [v+1 for v in values]
        parents = [(i, None) for i in range(k+1)]
        for g, edit in enumerate(row):
            sign = 2*((edit & 1) ^ (r*g))-1
            jump = sign*(edit//2 % 2)
            for e, v in enumerate(values):
                if 0 <= e+sign <= k and v < after[e+jump]:
                    after[e+jump] = v
                    parents[e+jump] = e, g
        history.append(parents)
        values = after
    best = min(values)
    e, choices = values.index(best), []
    for parents in reversed(history):
        e, g = parents[e]
        choices.append(g)
    return best, e, choices[::-1]


def challenge(n, k, table, start=0):
    """Look ahead 2n+2k-2 rows. The chosen start skips at most k-1 phases."""
    length = optimum(n, k)
    validate(table, start)
    q, phases, rows = start, [], []
    for _ in range(length+k-1):
        phases.append(q)
        rows.append(table[2*q:2*q+2])
        q = table[2*q]//4
    for skip, r in product(range(k), BITS):
        fresh, e, sequence = fewest_fresh(k, r, rows[skip:skip+length])
        if fresh <= n-k:
            data = materialize(n, k, table, r, phases[skip], e, 0, sequence)
            return dict(scan_start=start, skipped=skip, fresh=fresh, **data)
    raise ValueError("counterexample to the mixed window theorem")


def analyze(n, k, table, r, include_word=True):
    """Exact longest paths in (phase, representative errors, single-goal errors)."""
    parameters(n, k)
    validate(table)
    if r not in BITS:
        raise ValueError("invalid relation")
    width = n-k+1
    period = len(table)//2
    total = period*(k+1)*width
    edges = [[] for _ in range(total)]
    parents = [[] for _ in edges]

    def state(q, e, y):
        return (q*(k+1)+e)*width+y

    def add(x, j, label):
        edges[x].append((j, label))
        parents[j].append(x)

    for q, e, y in product(range(period), range(k+1), range(width)):
        x = state(q, e, y)
        for g in BITS:
            instruction = table[2*q+g]
            s = 2*((instruction & 1) ^ (r*g))-1
            shift = s*(instruction//2 % 2)
            p = instruction//4
            if 0 <= e+s <= k:
                add(x, state(p, e+shift, y), g)
            if g == 0 and 0 <= y+s < width:
                add(x, state(p, e, y+shift), 2)
    live = list(map(len, edges))
    pending = deque(i for i, number in enumerate(live) if not number)
    heights = [0]*total
    while pending:
        v = pending.popleft()
        for i in parents[v]:
            heights[i] = max(heights[i], heights[v]+1)
            live[i] -= 1
            if not live[i]:
                pending.append(i)
    best = None if any(live) else max(heights)
    if not include_word:
        return best
    sequence = []
    if best is None:
        x = next(i for i, number in enumerate(live) if number)
        visited = {}
        while x not in visited:
            visited[x] = len(sequence)
            x, question = next(pair for pair in edges[x] if live[pair[0]])
            sequence.append(question)
        origin = x
        sequence = sequence[visited[x]:]
    else:
        origin = x = heights.index(best)
        while heights[x]:
            x, question = next(pair for pair in edges[x] if heights[pair[0]]+1 == heights[x])
            sequence.append(question)
    phase, y = divmod(origin, width)
    q, e = divmod(phase, k+1)
    result = materialize(n, k, table, r, q, e, y, sequence)
    if best is None and result["final"] != [q, result["local"]]:
        raise ValueError("cycle did not close on the numbered bodies")
    return dict(maximum=best, witness=result)


def study(plan, **_):
    from .anonymous_partial_clock_checks import checks
    raw = CHECKS.read_bytes()
    return dict(checks=sha256(raw).hexdigest(), **checks(read_json(raw)["checks"]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("k", type=int)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--block", type=int, help="length h of each priority block (default n)")
    source.add_argument("--slots", type=Path, help="compact JSON orientation slots")
    parser.add_argument("--start", type=int, default=0, help="first clock phase to inspect")
    parser.add_argument("--exact", action="store_true", help="exact costs or cycles for both relations")
    args = parser.parse_args()
    try:
        n, k = args.n, args.k
        h = n if args.block is None else args.block
        parameters(n, k, h)
        table = read_json(args.slots.read_bytes()) if args.slots else slots(fast_word(h))
        validate(table, args.start)
        data = ([analyze(n, k, table, r) for r in BITS] if args.exact
                else challenge(n, k, table, args.start))
        print(dumps(dict(slots=table, results=data)))
    except (TypeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
