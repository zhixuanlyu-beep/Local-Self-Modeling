"""Extrapolation after the original strike-counter scan. Exact s versus k witnesses."""
from hashlib import sha256
from itertools import product

from .mistake_memory import edges, longest
from .validation import canonical_json


def start_state(z, relation, count, threshold, *, cycle=False):
    encoder = [1-v for v in z]
    if cycle:
        encoder[0] = 0
    decoder = [int(not cycle), relation, int(cycle), relation]
    cells = encoder+decoder
    return sum(x << i for i, x in enumerate(cells+[relation*threshold+count]))


def attaining(n, k, zeros, threshold):
    """First switch out of a correct guess, then switch back after s conflicts."""
    a, b = 0, zeros
    rest = [i for i in range(k) if i not in (a, b)]
    return ([n+b, b, n+b] + [n+i for i in rest] + [n+a, a, a] + [n+b, n+b, b] +
            [n+b, b]*(threshold-2) + [n+a, n+b] + list(range(k, n)))


def error(z, relation, threshold, state, label):
    """One literal error step, using the newly inferred reference label."""
    n = len(z)
    control, cells = divmod(state, 1 << (n+4))
    guess, count = divmod(control, threshold)
    g, b = divmod(label, n)
    table = [cells >> i & 1 for i in range(n+4)]
    m = table[b]
    position = n+2*m+g
    command = table[position]
    if command == z[b] ^ (relation*g):
        raise ValueError("witness contains a success")
    if m == ((1-command) ^ (g*guess)):
        table[position] = 1-command
    elif g == 0 or count+1 < threshold:
        count += g
        table[b] = 1-m
    else:
        count, guess = 0, 1-guess
        table[position] = 1-command
    table.append(guess*threshold+count)
    return sum(value << j for j, value in enumerate(table))


def witness(z, k, zeros, r, s):
    n = len(z)
    if s >= k:
        start = start_state(z, r, s-k, s)
        path = attaining(n, k, zeros, s)
        if len(path) != n+2*s+5:
            raise ValueError("path length")
        state = start
        for label in path:
            state = error(z, r, s, state, label)
        return [start, path, state]

    # Only use s+1 of the representatives, including an opposite-class pair.
    selected = ([0, zeros]+[i for i in range(k) if i not in (0, zeros)])[:s+1]
    start = state = start_state(z, r, 0, s, cycle=True)
    path, step_at = [], {}
    anchor = 0
    while state not in step_at:
        step_at[state] = len(path)
        other = next(i for i in selected if z[i] != z[anchor])
        block = [other]
        if s > 1:
            block += [other]+[i for i in selected if i not in (anchor, other)]
        for i in block:
            path.append(n+i)
            state = error(z, r, s, state, n+i)
        anchor = block[-1]
        if len(step_at) > 2*(s+1):
            raise ValueError("switch invariant violated")
    return [start, path[:step_at[state]], path[step_at[state]:]]


def extension():
    direct = []
    for k in range(2, 6):
        for zeros, r, s, extra in product(range(1, k), (0, 1), range(1, k+3), (0, 1)):
            z = (0,)*zeros+(1,)*(k-zeros)+(extra,)
            case = longest(edges(z, r, s, True, k))
            if case["maximum"] != (None if s < k else len(z)+2*s+5):
                raise ValueError("direct extension failure")
            direct.append([k, zeros, r, s, extra, case["maximum"]])
    traces, finite, loops = sha256(), 0, 0
    for k in range(2, 13):
        for n, zeros, r, s in product((k, k+3), range(1, k), (0, 1), range(1, k+4)):
            z = (0,)*zeros+(1,)*(k-zeros)+tuple(i % 2 for i in range(n-k))
            path = witness(z, k, zeros, r, s)
            traces.update(canonical_json([n, k, zeros, r, s, path]))
            finite += int(s >= k)
            loops += int(s < k)
    return dict(direct=direct, finite=finite, cycles=loops, sha256=traces.hexdigest())
