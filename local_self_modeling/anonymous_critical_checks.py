"""Finite cross-checks for the two critical-population theorems."""
from collections import Counter
from functools import cache
from itertools import product

from . import anonymous_critical as game
from .anonymous_alignment import Range
from .anonymous_alignment_checks import arbitrary
from .anonymous_capacity import strikes
from .anonymous_population import Counts, minimum, update

ANSWERS = tuple(product(range(2), repeat=2))


def orientation_tree(budget):
    """Use a single synthetic label to count the compulsory representatives."""
    k = (budget+1)//2
    step = cache(Counts.update)
    front = {((Range(), Range()), (Counts(), Counts())): 1}
    layers = []
    for t in range(2*budget):
        nxt = {}
        done = 0
        for (axes, counts), ways in front.items():
            g = int(game.aligned(axes))
            if g:
                for r, (axis, c) in enumerate(zip(axes, counts)):
                    j = c.both_one if not axis.right else c.both_zero
                    if 2*j > t+1-sum(axes[1-r]):
                        raise ValueError("one-class inequality")
            for d, f in ANSWERS:
                ranges = game.ranges(axes, g, d, f)
                after = []
                for r, c in enumerate(counts):
                    v = 1 ^ d ^ (r*g)
                    after.append(step(c, v, g, v ^ f))
                if sum(map(sum, ranges)) > t+2:
                    raise ValueError("two expansions")
                possible = False
                for r, c in enumerate(after):
                    width = sum(ranges[r])
                    if width != c.zero+c.one:
                        raise ValueError("offset width")
                    if t+1-width >= budget and c.peak <= k:
                        possible = True
                if possible:
                    done += ways
                else:
                    if any(c.peak > k or c.zero+c.one > budget for c in after):
                        raise ValueError("lost orientation world")
                    key = ranges, tuple(after)
                    nxt[key] = nxt.get(key, 0)+ways
        layers.append([len(front), done])
        front = nxt
        if not front:
            break
    if front:
        raise ValueError("orientation tree open")
    return dict(budget=budget, layers=layers)


def reductions():
    """All signs, writes and allowed continuations, including nested restarts."""
    class NeedAnswer(Exception):
        pass

    def enumerate_from(pattern, suffix):
        letters = list(pattern)

        def ask(g):
            index = len(letters)-len(pattern)
            if index == len(suffix):
                raise NeedAnswer(g)
            return suffix[index]

        try:
            start, ranks = game.reduce_pattern(letters, ask)
        except NeedAnswer as more:
            for d, f in ANSWERS:
                yield from enumerate_from(pattern, suffix+((more.args[0], d, f),))
            return
        if ranks != sorted(set(ranks), reverse=True):
            raise ValueError("unbounded restart")
        yield dict(letters=letters, ranks=ranks, skipped=start)

    alphabet = list(product(range(2), repeat=3))
    for size in (2, 3):
        for pattern in product(alphabet, repeat=size):
            if game.SIZE[game.obstruction(pattern)] == size:
                yield from enumerate_from(pattern, ())


def check_active(state, t, a):
    if state.excess(t) < -1:
        raise ValueError("excess")
    for r, pair in enumerate(state.worlds):
        if (minimum(pair)[0] > a or minimum(pair)[1] > a//2 or state.u(t, r) > a):
            raise ValueError("premature loss")
        if not game.aligned(state.axes):
            continue
        if state.excess(t) < 0 and sum(state.axes[r]) >= a:
            raise ValueError("aligned at capacity")
        if sum(state.axes[r]) < 2:
            continue
        m = state.m
        z = m ^ int(not state.axes[r].left)
        cost = pair[z][3-m] == max(1, pair[z].peak)
        if (pair[1-z][3-m] or state.u(t, r)-2*minimum(pair)[1]+2 < 2*cost):
            raise ValueError("outward-label inequality")


def critical_tree(k, rows):
    """All response branches after each distinct reduction, with path counts."""
    a = 2*k
    seeds = {}
    for row in rows:
        tail = row["letters"][row["skipped"]:]
        for bit in (0, 1):
            root = game.restore(tail, bit)
            seeds.setdefault(len(tail), set()).add(root)
    step = cache(update)
    front = Counter()
    layers = []
    for t in range(2, 2*a+1):
        front.update(seeds.get(t, set()))
        nxt = Counter()
        hits = clipped = repeats = 0
        for original, ways in front.items():
            state = game.clip(original, t, a)
            clipped += int(state is not original)
            r = game.finish(state, t, a)
            if r is not None:
                pair = state.worlds[r]
                width = sum(c.zero+c.one for c in pair)
                if (width > a or minimum(pair)[1] > k or
                        not (sum(state.axes[r]) <= width <= sum(state.axes[r])+1)):
                    raise ValueError("unavailable physical finish")
                hits += ways
                continue
            check_active(state, t, a)
            g = game.goal(state)
            repeats += int(bool(state.again))
            for d, f in ANSWERS:
                child = game.advance(state, g, d, f, step=step)
                nxt[child] += ways
        layers.append([len(front), hits, clipped, repeats])
        front = nxt
    if front:
        raise ValueError("critical tree open")
    return dict(k=k, seeds=sum(map(len, seeds.values())), layers=layers)


def control(k, omit):
    """These prefix reductions lose both worlds if one change is removed."""
    a = 2*k
    if omit == "clip":
        letters = [(0, 1, 1), (1, 1, 0), (0, 1, 1), (0, 1, 1)]
    elif omit == "repeat":
        letters = [(0, 1, 1), (0, 0, 1), (0, 0, 1)]
    else:
        raise ValueError("unknown ablation")
    state = game.restore(letters)
    for t in range(len(letters), 2*a):
        if omit != "clip":
            state = game.clip(state, t, a)
        if omit == "repeat":
            state = state._replace(again="")
        if game.finish(state, t, a) is not None:
            raise ValueError("control succeeded")
        g = game.goal(state)
        if omit == "clip":
            d = 1 if t < a+2 else 1 ^ g
            f = 1
        else:
            d = g if 5 <= t < a+2 else 0
            f = int(t not in (3, a+1))
        letters.append((g, d, f))
        state = game.advance(state, g, d, f)
    needs = [list(minimum(pair)) for pair in state.worlds]
    if any(b <= a and cost <= k for b, cost in needs):
        raise ValueError("ablation still fits")
    return dict(k=k, omit=omit, letters=letters, needs=needs)


def samples(k):
    states = 1+7*k % 31
    general = arbitrary(states)
    slots = general[:2*states]
    oriented = []
    for n in sorted({k, 2*k-1, 2*k, 2*k+1, 3*k}):
        oriented.append(game.orientation(game.upper_slots(n, k), n, k))
        oriented.append(game.orientation(slots, n, k, (n+k) % states))
    paths = []
    for bit in (0, 1):
        paths.append(game.challenge(strikes(k), k, start=(k*bit), bit=bit))
        paths.append(game.challenge(general, k, start=(k+bit) % states, bit=bit))
    return dict(k=k, oriented=oriented, general=paths)


def validate():
    rows = list(reductions())
    return dict(reductions=rows, trees=[critical_tree(k, rows) for k in (2, 3, 4)],
                offsets=[orientation_tree(a) for a in range(2, 10)],
                controls=[control(k, omit) for k in range(3, 34) for omit in ("clip", "repeat")],
                panels=[samples(k) for k in [*range(2, 25), 63, 128, 257]])
