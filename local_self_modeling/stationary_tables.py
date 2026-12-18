"""Simultaneous fair-path and stochastic checks for all active-address update tables."""
from collections import Counter, deque
from functools import cache
from itertools import product

from .autonomous_composition import TRAIN, TRIALS

STATES = range(256)
EFFECTS = tuple(product(range(2), repeat=4))
COVERED = tuple(e for e in EFFECTS if e[0] != e[1])
PARITY = (0, 1, 1, 0)
TEN = (0, 1, 2, 3, 0, 1, 2, 3, 4, 5)
MIXED = (4, 5, 0, 1, 2, 3, 0, 1, 2, 3)
RULE_COUNT = 4**8
ALL = (1 << RULE_COUNT)-1
ANONYMOUS = sum(1 << (n*257) for n in range(256))


def rule_number(fn):
    return sum(fn(m, g, a) << (2*(4*g+2*m+a)) for m, g, a in product(range(2), repeat=3))


PROPOSED = rule_number(lambda m, g, a: 1 if g == 0 and m == a else 2)


def trial(state, effect, question):
    b, g = question
    m = (state >> b) & 1
    a = (state >> (4+2*m+g)) & 1
    return m, a, a ^ g ^ effect[b]


def step(state, effect, question, rule=PROPOSED):
    b, g = question
    m, a, failed = trial(state, effect, question)
    if failed:
        edit = (rule >> (2*(4*g+2*m+a))) & 3
        if edit & 1:
            state ^= 1 << b
        if edit & 2:
            state ^= 1 << (4+2*m+g)
    return state


def score(state, effect):
    return sum(not trial(state, effect, q)[2] for q in TRIALS)


def digit_mask(i, edit):
    """Column of the base-four truth table, bit r refers to rule r."""
    span = 4**i
    period = (1 << (4*span))-1
    block = ((1 << span)-1) << (edit*span)
    return block*(ALL//period)


DIGITS = [[digit_mask(i, d) for d in range(4)] for i in range(8)]


def graph(effect):
    """Edges per question and combined reverse predecessors, labelled by rule sets."""
    edges = [[] for _ in TRAIN]
    incoming = [{} for _ in STATES]
    terminal = []
    for s in STATES:
        terminal.append(ALL if score(s, effect) == 8 else 0)
        for i, (b, g) in enumerate(TRAIN):
            m, a, failed = trial(s, effect, (b, g))
            if not failed:
                edges[i].append(((s, ALL),))
                continue
            u, v = 1 << b, 1 << (4+2*m+g)
            targets = (s, s ^ u, s ^ v, s ^ u ^ v)
            row = tuple(zip(targets, DIGITS[4*g+2*m+a]))
            edges[i].append(row)
            for nxt, mask in row[1:]:
                incoming[nxt][s] = incoming[nxt].get(s, 0) | mask
    return edges, [list(d.items()) for d in incoming], terminal


def ancestors(seeds, incoming):
    reach = seeds.copy()
    pending = deque(i for i, bits in enumerate(reach) if bits)
    queued = list(map(bool, reach))
    while pending:
        q = pending.popleft()
        queued[q] = False
        for s, mask in incoming[q]:
            new = reach[s] | (reach[q] & mask)
            if new != reach[s]:
                reach[s] = new
                if not queued[s]:
                    queued[s] = True
                    pending.append(s)
    return reach


def fair_failures(edges, incoming, terminal):
    """Greatest fixed point from nonterminals of visiting all six edge labels."""
    bad = [ALL ^ bits for bits in terminal]
    while True:
        smaller = bad.copy()
        # For each label there must be a path taking it and returning to bad.
        # A target has no outgoing non-self transition, so it cannot be crossed.
        for rows in edges:
            seeds = []
            for row in rows:
                bits = 0
                for nxt, mask in row:
                    bits |= mask & bad[nxt]
                seeds.append(bits)
            smaller = [x & y for x, y in zip(smaller, ancestors(seeds, incoming))]
        if smaller == bad:
            return bad
        bad = smaller


def classify(effect):
    edges, incoming, terminal = graph(effect)
    may = ancestors(terminal, incoming)
    can_get_stuck = ancestors([ALL ^ bits for bits in may], incoming)
    fair = fair_failures(edges, incoming, terminal)
    result = {}
    for name, good in (("reachable", may), ("iid", [ALL ^ b for b in can_get_stuck]),
                       ("fair", [ALL ^ b for b in fair])):
        universal = ALL
        for bits in good:
            universal &= bits
        result[name] = (good[0], universal)
    return result


def ordered_outcomes(effect, rule=PROPOSED):
    """Exact permutation counts for the ten-trial multiset, equal trials indistinct."""
    @cache
    def suffix(state, counts):
        if not any(counts):
            return Counter({state: 1})
        values = Counter()
        for i, count in enumerate(counts):
            if count:
                nxt = step(state, effect, TRAIN[i], rule)
                values.update(suffix(nxt, counts[:i]+(count-1,)+counts[i+1:]))
        return values

    counts = tuple(TEN.count(i) for i in range(len(TRAIN)))
    endings = suffix(0, counts)
    histogram = Counter()
    for s, n in endings.items():
        histogram[score(s, effect)] += n
    return dict(tables=dict(endings), scores=dict(histogram))


def block_witness(effect, starts, rule=PROPOSED):
    """Propagate first-complete blocks, retaining one path per surviving state."""
    success = {s for s in STATES if score(s, effect) == 8}
    frontier = {s: (s, ()) for s in starts if s not in success}
    sizes, seen = [], set()
    while frontier:
        keys = tuple(sorted(frontier))
        if keys in seen:
            return dict(bound=None, sizes=sizes)
        seen.add(keys)
        sizes.append(len(keys))
        source, prefix = min(frontier.values(), key=lambda pair: (len(pair[1]), pair))
        final = dict(initial=source, incomplete=prefix)
        queue = deque((s, 0) for s in keys)
        paths = {(s, 0): info for s, info in frontier.items()}
        frontier = {}
        while queue:
            s, mask = queue.popleft()
            start, path = paths[s, mask]
            for i, q in enumerate(TRAIN):
                nxt = step(s, effect, q, rule)
                if nxt in success:
                    continue
                used = mask | (1 << i)
                if used == 63:
                    frontier.setdefault(nxt, (start, path+(i,)))
                elif (nxt, used) not in paths:
                    paths[nxt, used] = start, path+(i,)
                    queue.append((nxt, used))
    return dict(bound=len(sizes), sizes=sizes, **final) if sizes else dict(bound=0, sizes=[])


def controls(effect):
    from .causal_self_model import reference

    table = direct = 0
    trained = [0]*4
    for i in TEN:
        b, g = q = TRAIN[i]
        table = step(table, effect, q)
        address = 2*b+g
        a = (direct >> address) & 1
        if a ^ g ^ effect[b]:
            direct ^= 1 << address
        a = trained[b] ^ g
        if a ^ g ^ effect[b]:
            trained[b] ^= 1

    def baseline(repair):
        rows = reference(False, repair, effect)["rows"][::4]
        return sum(row[-1] == g for row, (_, g) in zip(rows, TRIALS))

    return dict(blank_six=baseline(None), repeat=baseline(False), phase=baseline(True),
                stationary=score(table, effect), direct=sum(
                    ((direct >> (2*b+g)) & 1) ^ effect[b] == g for b, g in TRIALS),
                installed=sum(trained[b] == effect[b] for b, g in TRIALS))


def masks(result):
    return {name: [v.to_bytes(8192, "little").hex() for v in values]
            for name, values in result.items()}


def rule_scan():
    common = {name: [ALL, ALL] for name in ("reachable", "iid", "fair")}
    panels = []
    for effect in COVERED:
        values = classify(effect)
        panels.append(dict(effect=effect, mask=masks(values)))
        for name, pair in values.items():
            for j, v in enumerate(pair):
                common[name][j] &= v
    return dict(panels=panels, common=masks(common),
                counts={k: [v.bit_count() for v in pair] for k, pair in common.items()},
                anonymous={k: [(v & ANONYMOUS).bit_count() for v in pair]
                           for k, pair in common.items()})
