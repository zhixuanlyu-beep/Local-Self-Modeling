"""Check finite suffix certificates by joining reachable states with preimages."""
from hashlib import sha256
from pathlib import Path

from .anonymous_exact import expand
from .anonymous_suffix import worst_word
from .anonymous_tree import belief_arena
from .validation import read_json, read_validation

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/"results/certificates/anonymous-scale.json.gz"


def layout(proof, height, width):
    """Group internal nodes by possible distance to a leaf, including repeated DAGs."""
    rows = [None]+proof["nodes"]
    if proof["root"] != len(rows)-1:
        raise ValueError("wrong root")
    lengths, short, long, paths = [1], [0], [0], [1]
    groups = [[] for _ in range(height+1)]
    reached = bytearray(len(rows))
    for i, (q, a, b, c, d) in enumerate(rows[1:], 1):
        if not 0 <= q < width or min(a, b, c, d) < 0 or max(a, b, c, d) >= i:
            raise ValueError("illegal question or cyclic certificate")
        reached[a] = reached[b] = reached[c] = reached[d] = 1
        lengths.append(((lengths[a] | lengths[b] | lengths[c] | lengths[d]) << 1)
                       & ((1 << (height+1))-1))
        short.append(1+min(short[a], short[b], short[c], short[d]))
        long.append(1+max(long[a], long[b], long[c], long[d]))
        paths.append(paths[a]+paths[b]+paths[c]+paths[d])
        code = lengths[-1]
        while code:
            bit = code & -code
            groups[bit.bit_length()-1].append(i)
            code ^= bit
    if short[-1] < height or not all(reached[:-1]):
        raise ValueError("short branch or unreachable node")
    return rows, lengths, groups, dict(paths=paths[-1], shortest=short[-1], longest=long[-1])


def images(source, target, edges, memo, reverse):
    for mask in source:
        if mask not in memo:
            out = 0
            for delta, valid in edges:
                if reverse:
                    out |= valid & (mask >> delta if delta >= 0 else mask << -delta)
                else:
                    part = mask & valid
                    out |= part << delta if delta >= 0 else part >> -delta
            if not out:
                raise ValueError("impossible fragment")
            memo[mask] = out
        target.add(memo[mask])


def join(proof, cut=3):
    """All possible suffixes have a fixed-world realization at the chosen cut.

    Each element of a frontier is the set of possible physical states for
    ONE fragment. Distinct masks must never be combined by taking their union.
    """
    n, k, height = proof["n"], proof["k"], proof["ceiling"]+1
    blind = proof["orientation"]
    if type(blind) is not bool or not 2 <= k <= n or not 0 < cut < height:
        raise ValueError("invalid proof parameters")
    full, moves = belief_arena(n, k, blind)
    rows, lengths, groups, stats = layout(proof, height, 2 if blind else 4)
    edges = []
    for q in range(2 if blind else 4):
        for a in range(4):
            key = (q, a//2, a % 2) if blind else (q//2, q % 2, 1-a//2, a % 2)
            edges.append(moves[key])

    # At every node with a leaf exactly height steps below, start a new world.
    forward = {i: {full} for i in groups[height]}
    for remaining in range(height, cut, -1):
        next_layer, memo = {}, [{} for _ in edges]
        for i, masks in forward.items():
            q, *children = rows[i]
            for a, child in enumerate(children):
                if (lengths[child] >> (remaining-1)) & 1:
                    edge = 4*q+a
                    images(masks, next_layer.setdefault(child, set()), edges[edge],
                           memo[edge], False)
        forward = next_layer

    # Propagate from every leaf to compute all admissible starting sets for the tail.
    back = {0: {full}}
    for length in range(1, cut+1):
        next_layer, memo = {}, [{} for _ in edges]
        for i in groups[length]:
            q, *children = rows[i]
            masks = next_layer[i] = set()
            for a, child in enumerate(children):
                if child in back:
                    edge = 4*q+a
                    images(back[child], masks, edges[edge], memo[edge], True)
        back = next_layer

    pairs = 0
    for i, prefixes in forward.items():
        tails = back[i]
        pairs += len(prefixes)*len(tails)
        for mask in prefixes:
            if any(not mask & tail for tail in tails):
                raise ValueError("no common world at cut")
    if not pairs:
        raise ValueError("empty certificate")
    return dict(**stats, cut=cut, pairs=pairs, worlds=full.bit_length())


def study(plan, **_):
    inputs = {name: (ROOT/f"experiments/anonymous-{name}.json").read_bytes()
              for name in ("orientation-cost", "scale-checks")}
    checks = read_json(inputs["scale-checks"])
    if sha256(ARCHIVE.read_bytes()).hexdigest() != checks["certificate"]:
        raise ValueError("unexpected certificate")
    data = read_validation(ARCHIVE)
    lower, upper = [], []
    for proof, spec in zip(data["lower"], checks["lower"], strict=True):
        if [proof[x] for x in ("orientation", "n", "k", "ceiling", "root")] != spec:
            raise ValueError("lower specification")
        lower.append(dict(spec=spec, **join(proof)))
    for entry, spec in zip(data["upper"], checks["upper"], strict=True):
        n, low, cost, states = spec
        rule = expand(entry)
        if entry["n"] != n or len(rule) != 4*states:
            raise ValueError("upper table size")
        panels = [worst_word(rule, n, k) for k in range(low, n+1)]
        if any(x["maximum"] != cost for x in panels):
            raise ValueError("unexpected maximum")
        upper.append(dict(spec=spec, panels=panels))
    return dict(inputs={k: sha256(v).hexdigest() for k, v in inputs.items()},
                certificate=checks["certificate"], lower=lower, upper=upper)
