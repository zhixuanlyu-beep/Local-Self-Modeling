"""Finite checks of the two-label accounting and the goal-one exception."""
from functools import cache
from hashlib import sha256
from itertools import product

from .anonymous_alignment import Policy, allowance, challenge, trusted
from .anonymous_capacity import strikes
from .anonymous_population import EMPTY, minimum, summarize, update


def cost_ok(u, q, full=0):
    return (u == 1 and sum(q) == 2 and not full) or u >= 2*sum(q)-2+full


def block(ceilings, initial, u, moves):
    """One axis. Before the block both axes are at their upper vertex.

    Represent a label's two lower bounds as compulsory bodies on the left
    and right of the vertex. Initially the right sides vanish. An outward
    demand touches label zero and an inward demand touches label one.
    """
    q, left, right = list(ceilings), list(initial), [0, 0]
    other_pos = other_high = 0  # relative to the other axis's old upper end
    original = u
    for sign, flip in moves:
        z = int(sign < 0)
        src, dst = (right, left) if sign > 0 else (left, right)
        if flip:
            src[z] = max(src[z]-1, 0)
            dst[z] += 1
        else:
            src[z] = max(src[z], 1)
        q[z] = max(q[z], src[z]+dst[z])
        # The other axis has opposite demand, even when the write is held.
        high = max(other_high, other_pos-sign)
        other_pos -= sign*flip
        u += 1-(high-other_high)
        other_high = high
        if not cost_ok(u, q):
            raise ValueError("block over budget")
    returns = []
    for counts, distance in [(left, other_high-other_pos), (right, 1+other_pos)]:
        full = sum(a == b for a, b in zip(counts, q))
        if not cost_ok(u+distance, q, full):
            raise ValueError("unsafe return")
        returns.append([distance, full])
    return dict(q=ceilings, left=initial, u=original, moves=moves, after=q,
                gain=u-original, returns=returns)


def blocks():
    """Five representatives of the equivalence classes of (ceiling, compulsory)."""
    classes = [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
    for first, second in product(classes, repeat=2):
        q, left = zip(first, second)
        full = sum(a == b for a, b in (first, second))
        starts = [2*sum(q)-2+full]
        if first == second == (1, 0):
            starts.append(1)
        for u, sign, flip in product(starts, (1, -1), (0, 1)):
            if not (sign < 0 and u == 1 and not flip):
                yield block(q, left, u, [(sign, flip)])
            if sign > 0 or u == 1:
                for follow in (sign, -sign):
                    yield block(q, left, u, [(sign, 0), (follow, flip)])


def check_state(state, t, counts):
    for r, world in enumerate(counts):
        w = sum(state[r])
        u = t+1-sum(state[1-r])
        q = [max(1, label.peak) for label in world]
        if (u < w or w != sum(c.zero+c.one for c in world)
                or not cost_ok(u, q)):
            raise ValueError("range or population inequality")
        if state.goal() and not state.extra:
            full = sum(c.both_zero+c.both_one == p for c, p in zip(world, q))
            if not cost_ok(u, q, full):
                raise ValueError("unsafe aligned state")


def frontier(budget):
    """Explore all responses without assuming finite shared memory."""
    next_counts = cache(update)
    advance = cache(Policy.advance)
    current = {(Policy(), 0, EMPTY, EMPTY): 1}
    layers, answers = [], 0
    for t in range(1, 2*budget+1):
        next_layer = {}
        leaves = 0
        for (state, m, x, y), ways in current.items():
            g = state.goal()
            for a, b in product((0, 1), repeat=2):
                event = m, g, a, b
                u, v = next_counts(x, 0, event), next_counts(y, 1, event)
                child = advance(state, t-1, a ^ m, b ^ m)
                check_state(child, t, (u, v))
                r = child.finish(t, budget)
                if r is None:
                    key = child, b, u, v
                    next_layer[key] = next_layer.get(key, 0)+ways
                else:
                    size, reps = minimum((u, v)[r])
                    if size > budget or reps > 1+budget//2:
                        raise ValueError("impossible zero finish")
                    leaves += ways
        layers.append([len(current), leaves])
        answers += leaves
        current = next_layer
        if not current:
            break
    if current:
        raise ValueError("alignment tree still open")
    return dict(budget=budget, layers=layers, paths=answers)


def uncorrected(n):
    """The one-ask version loses the tight odd case. Axis zero is X."""
    if n < 3 or n % 2 != 1:
        raise ValueError("expected odd n >= 3")
    state, events, m = Policy(), [], 0
    for j in range(1, 2*n+1):
        g = state.goal()
        positive = int(not (4 <= j <= n+1 and g))
        flip = int(j not in (2, n+1))
        a, b = m ^ positive, m ^ flip
        events.append([m, g, a, b])
        m = b
        state = state.advance(j-1, positive, flip)._replace(extra=False)
        if state.finish(j, n) is not None:
            # Continue on zero after any switch. Here the physical relation
            # would already have been lost.
            break
    while len(events) < 2*n:
        events.append([m, 0, 1-m, 1-m])
        m ^= 1
    req = [list(minimum(summarize(events, r))) for r in (0, 1)]
    if req[0][0] <= n or req[1][1] <= (n+1)//2:
        raise ValueError("expected a failed control")
    return dict(n=n, needs=req, events=events)


def arbitrary(states):
    return [int.from_bytes(sha256(f"align:{states}:{i}".encode()).digest()[:8], "big")
            % (4*states) for i in range(4*states)]


def panel(n, k):
    table = strikes(k)
    states = 1+(3*n+k) % 29
    general = arbitrary(states)
    paths = []
    for m in (0, 1):
        paths.append(trusted(n, k, m))
        paths.append(challenge(table, n, k, (n+k+m) % (2*k), m))
        paths.append(challenge(general, n, k, (n+2*k+m) % states, m))
    if any(len(item["word"]) != n+allowance(n, k) for item in paths):
        raise ValueError("path length")
    return dict(n=n, k=k, paths=paths)


def validate():
    return dict(blocks=list(blocks()), trees=[frontier(a) for a in range(2, 11)],
                controls=[uncorrected(n) for n in range(3, 66, 2)],
                panels=[panel(n, k) for n, k in
                        ([(n, k) for n in range(2, 25) for k in range(2, n+1)]
                         + [(50, 11), (98, 49), (99, 50), (127, 64), (512, 150)])])
