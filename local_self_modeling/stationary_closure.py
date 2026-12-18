"""Refinement of a stationary IC training tick to an eight-bit transition table."""
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import os

from .causal_self_model import CELLS
from .evidence import check_replay
from .framework_native_noise_study import diamonds
from .native_cycle_closure import rule_drops
from .native_free_transfer import read_pair
from .native_validation import modules
from .stationary_native import initialize, tick
from .stationary_tables import COVERED, STATES, TRAIN, TRIALS

DOMAIN = tuple(product(STATES, range(4), range(2), range(2)))


def spec(state, body, goal, effect):
    """Independent case split. Freeze m, then issue, then compare, then repair."""
    cells = [state // (2**index) % 2 for index in range(8)]
    m = cells[body]
    addr = 4 + 2*m + goal
    action = cells[addr]
    issued = cells + [body//2, body%2, m, goal, action]
    if action == (effect ^ goal):
        flags = [0, 0, 0]
    elif goal == 0 and m == action:
        cells[body] = 1 - m
        flags = [1, 1, 0]
    else:
        cells[addr] = 1 - action
        flags = [1, 0, 1]
    return issued + cells + flags


def native_row(Net, macros, args, reverse):
    state, body, goal, effect = args
    net = initialize(Net, macros, state)
    expected = spec(*args)
    check_replay(read_pair(Net, net, CELLS), expected[:8], "independent input packets")
    steps = []
    row = tick(Net, macros, net, body, goal, effect, reverse, steps=steps)
    check_replay(row, expected, f"native refinement {args}")
    return [list(args), row, steps]


def batch(group, *, upstream, revision, reverse):
    primitive, _, _, macros = modules(upstream, revision, extra=("lafont_ic_macro_builder",))
    return [native_row(primitive.Net, macros, args, reverse) for args in group]


def native_rows(upstream, revision, reverse, *, domain=DOMAIN, workers=None):
    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    run = partial(batch, upstream=upstream, revision=revision, reverse=reverse)
    if workers == 1:
        return run(domain)
    groups = [domain[i:i+64] for i in range(0, len(domain), 64)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [row for group in pool.map(run, groups) for row in group]


def resource_counts(rows):
    counts = Counter(tuple(r[-1]) for r in rows)
    return [[list(k), counts[k]] for k in sorted(counts)]


def graph(rows, effect):
    """Read success and successors solely from certified native outputs."""
    address = {(s, b, g): bits for (s, b, g, e), bits, _ in rows if e == effect[b]}
    final = {s for s in STATES if all(address[s, b, g][21] == 0 for b, g in TRIALS)}
    edges = [[sum(bit << i for i, bit in enumerate(address[s, b, g][13:21]))
              for b, g in TRAIN] for s in STATES]
    return edges, final


def block_relation(edges):
    """First-completion relation as source bit sets propagated through a label mask."""
    full = (1 << len(edges[0])) - 1
    stack = deque((s, 0) for s in range(len(edges)))
    sources = {(s, 0): 1 << s for s in range(len(edges))}
    queued = set(stack)
    while stack:
        item = stack.popleft()
        queued.remove(item)
        s, mask = item
        for label, t in enumerate(edges[s]):
            key = (t, mask | (1 << label))
            old = sources.get(key, 0)
            new = old | sources[item]
            if new != old:
                sources[key] = new
                if key[1] != full and key not in queued:
                    stack.append(key)
                    queued.add(key)
    return [sources.get((s, full), 0) for s in range(len(edges))]


def ranks(relation, final):
    """First k at which no bad k-block endpoint remains, for each initial table."""
    n = len(relation)
    remaining = set(range(n)) - final
    values = [0 if s in final else None for s in range(n)]
    k = 0
    while remaining:
        k += 1
        previous = 0
        for t in remaining:
            previous |= relation[t]
        failures = {s for s in range(n) if previous & (1 << s)}
        if failures == remaining:
            break
        for s in remaining - failures:
            values[s] = k
        remaining = failures
    return values


def incomplete(edges, values, start):
    """Return full blocks leading to a nonterminal even one block short of the bound."""
    s = start
    path = []
    full = (1 << len(edges[0])) - 1
    for rank in range(values[start]-1, 0, -1):
        queue = deque([(s, 0, [])])
        seen = {(s, 0)}
        while queue:
            u, mask, prefix = queue.popleft()
            if mask == full:
                if values[u] == rank:
                    s = u
                    path.append(prefix)
                    break
                continue
            for label, v in enumerate(edges[u]):
                key = (v, mask | (1 << label))
                if key not in seen:
                    queue.append((*key, prefix+[label]))
                    seen.add(key)
        else:
            raise ValueError("incomplete path unavailable")
    return dict(start=start, blocks=path, end=s)


def recovery(rows, effect):
    edges, final = graph(rows, effect)
    relation = block_relation(edges)
    values = ranks(relation, final)
    if None in values:
        raise ValueError("some table never has a sufficient finite coverage budget")
    worst = values.index(max(values))
    return dict(effect=list(effect), ranks=values, terminal=sorted(final),
                blank=incomplete(edges, values, 0), arbitrary=incomplete(edges, values, worst))


def study(plan, *, upstream, reverse=False):
    primitive, *_ = modules(upstream, plan["revision"])
    drops = rule_drops(primitive)
    contexts = diamonds(primitive.Net)
    rows = native_rows(upstream, plan["revision"], reverse)
    return dict(rows=rows, resources=resource_counts(rows), drops=drops, diamonds=contexts,
                recovery=[recovery(rows, effect) for effect in COVERED])


def sample_inputs():
    """One context per (m, g, a, error) including both write destinations."""
    for m, g, a, failure in product(range(2), repeat=4):
        body = 2*(a ^ failure) + (m ^ g)
        state = (85 if g else 170) ^ (102 if failure else 0)
        for index, value in ((body, m), (4+2*m+g, a)):
            if (state >> index) & 1 != value:
                state ^= 1 << index
        yield (state, body, g, failure ^ a ^ g)


def spot_check(upstream):
    from pathlib import Path
    from .validation import read_json, read_validation

    root = Path(__file__).resolve().parents[1]
    plan = read_json((root / "experiments/stationary-closure.json").read_bytes())
    saved = read_validation(root / "results/stationary-closure.json.gz")["result"]
    primitive, *_ = modules(upstream, plan["revision"])
    check_replay(rule_drops(primitive), saved["drops"], "pinned primitive descent")
    check_replay(diamonds(primitive.Net), saved["diamonds"], "pinned local commutations")
    sample = tuple(sample_inputs())
    expected = [saved["rows"][DOMAIN.index(args)] for args in sample]
    for last in (False, True):
        rows = native_rows(upstream, plan["revision"], last, domain=sample, workers=1)
        check_replay(rows, expected, "stationary closure native sample")
    return 2*len(sample)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Spot-check the pinned IC on all (m,g,a,failure) values.")
    parser.add_argument("--upstream", required=True)
    print("Verified", spot_check(parser.parse_args().upstream), "native samples across two orders")
