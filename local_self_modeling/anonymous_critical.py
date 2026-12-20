"""Two ways to lose a mistake at n=2k. Construct a complete physical window."""
from argparse import ArgumentParser
from hashlib import sha256
from json import dumps
from pathlib import Path

from .anonymous_alignment import Range, allowance, materialize
from .anonymous_capacity import replay, strikes
from .anonymous_exact import expand
from .anonymous_minority import Position
from .anonymous_population import minimum, realize, update
from .anonymous_simulation import project
from .validation import read_json


def aligned(axes):
    x, y = axes
    return bool(sum(x) and (x.left == y.left == 0 or x.right == y.right == 0))


def ranges(axes, g, d, f):
    return tuple(axis.move(d ^ (r*g), f) for r, axis in enumerate(axes))


def upper_slots(n, k):
    """An orientation-only trusted upper rule, returned in compact form."""
    allowance(n, k)
    if n >= 2*k:
        return [v for i, v in enumerate(strikes(k)) if i % 4 < 2]
    slots = []
    for q in range(n+2):
        for g in (0, 1):
            d = g if q > n else 0
            f = 1 ^ (g if q == n else 0)
            slots.append(d+2*f+4*min(q+1, n+1))
    return slots


def offsets(n, k, transcript, r):
    """Realize mismatches, then supply legal fixed labels independent of the rule."""
    # Use a spare, unused label-one representative to invoke the two-class
    # assignment algorithm. Every requested label in this auxiliary game is zero.
    events = []
    for g, d, f in transcript:
        a = 1 ^ (r*g)
        m = d ^ a
        events.append((m, g, a, m ^ f))
    fake, bits, word = realize(n+1, k+1, events, r)
    dummy = fake.index(1, 0, k+1)
    if any(fake[i] for i, _ in word):
        raise ValueError("unused class was queried")
    bits.pop(dummy)
    z = [i % 2 for i in range(n)]
    return z, [m ^ tag for m, tag in zip(bits, z)], [[i-int(i > dummy), g] for i, g in word]


def orientation(slots, n, k, start=0):
    """The physical start is prescribed. The actual read bits need not be consecutive."""
    allowance(n, k)
    if (not slots or len(slots) % 2 or type(start) is not int or not 0 <= start < len(slots)//2
            or any(type(x) is not int or not 0 <= x < 2*len(slots) for x in slots)):
        raise ValueError("invalid compact rule or start")
    budget = min(n, 2*k)
    q, axes, letters = start, (Range(), Range()), []
    stop = r = None
    for t in range(1, n+budget+1):
        g = int(stop is None and aligned(axes))
        digit = slots[2*q+g]
        d, f, q = digit % 2, digit//2 % 2, digit//4
        letters.append((g, d, f))
        axes = ranges(axes, g, d, f)
        if stop is None:
            for i, axis in enumerate(axes):
                if t-sum(axis) >= budget:
                    r, stop = i, t
                    break
    if stop is None or stop > 2*budget:
        raise ValueError("orientation deadline")
    z, local, word = offsets(n, k, letters, r)
    final = replay(expand(dict(slots=slots)), r, z, start, local, word)
    if final[0] != q:
        raise ValueError("wrong final orientation state")
    return dict(n=n, k=k, switch=stop, r=r, z=z, local=local, word=word,
                initial=start, final_shared=q, final_local=final[1])


# The last-write case. A letter is (goal, direction bit on axis zero, flip).
# The number of letters in each obstruction and the questions it can require.
SIZE = (0, 2, 2, 2, 2, 3, 3)
TAILS = ((), (), (0, 0), (0, 0), (0, 0), (0,), (1, 0, 0, 0))


def obstruction(letters):
    """Locate a local violation of a necessary response for a hypothetical winner."""
    if len(letters) < 2:
        return 0
    (p, d, f), (g, e, h) = letters[-2:]
    if p == g:
        return (1 if not g else 4) if not h or e != (d ^ (1-f)) else 0
    if not h:
        return 2 if p else 3
    if len(letters) >= 3:
        u, v, w = letters[-3]
        if u == g and w and f and v != e:
            return 5+g
    return 0


def restore(letters, bit=0):
    """Rebuild a short suffix without changing any of its questions."""
    state = Position(m=bit)
    for g, d, f in letters:
        state = advance(state, g, d, f)
    return state._replace(again="")


def reduce_pattern(letters, ask):
    """Only shorter-priority obstructions can interrupt a prescribed tail."""
    rank = obstruction(letters)
    if not rank:
        raise ValueError("no obstruction")
    ranks = []
    while True:
        ranks.append(rank)
        start = len(letters)-SIZE[rank]
        for j, g in enumerate(TAILS[rank]):
            if rank == 6 and j == 3 and aligned(restore(letters[start:]).axes):
                return start, ranks
            letters.append(ask(g))
            new = obstruction(letters)
            if new:
                if new >= rank:
                    raise ValueError("obstruction order")
                rank = new
                break
        else:
            return start, ranks


def advance(state, g, d, f, *, step=update):
    axes = ranges(state.axes, g, d, f)
    event = state.m, g, state.m ^ d, state.m ^ f
    worlds = tuple(step(pair, r, event) for r, pair in enumerate(state.worlds))
    again = "hold" if g and not f and aligned(state.axes) else ""
    return Position(axes, worlds, event[3], again)


def clip(state, t, a, *, excess=-1):
    """Omit one endpoint for choosing future goals. Keep all population demands."""
    if state.excess(t) != excess or t <= a:
        return state
    for side in (0, 1):
        for r in (0, 1):
            edge = state.axes[r]
            if edge[side] == 1 and state.axes[1-r][side] == 0:
                axes = list(state.axes)
                axes[r] = Range(edge.left-int(not side), edge.right-side)
                return state._replace(axes=tuple(axes), again="")
    return state


def finish(state, t, a):
    for r, axis in enumerate(state.axes):
        if t-max(axis) >= a and sum(axis) <= a and minimum(state.worlds[r])[1] <= a//2:
            return r
    return None


def goal(state):
    # In the rank-one opening both intervals are identical and unmarked.
    # Wait for two edges before using the outward-label invariant.
    if sum(state.axes[0]) == sum(state.axes[1]) == 1 and all(
            not c.peak for pair in state.worlds for c in pair):
        return 0
    return int(bool(state.again) or aligned(state.axes))


def play(k, ask, bit=0):
    """ask(g) returns a letter. The oracle may depend on all prior questions."""
    a = 2*k
    letters = []
    for i in range(2*a+1):
        letters.append(ask(0 if not i else (i-1) % 2))
        if obstruction(letters):
            break
    else:
        # From the second question on, both signs are constant and all writes flip.
        r = 1 ^ letters[1][1] ^ letters[2][1]
        return dict(paper=letters, skipped=1, ranks=[], clip=None, switch=2*a, r=r)
    start, ranks = reduce_pattern(letters, ask)
    v = bit ^ (sum(f for _, _, f in letters[:start]) % 2)
    state = restore(letters[start:], v)
    cut = stop = r = None
    for t in range(len(letters)-start, 2*a+1):
        if r is None:
            adjusted = clip(state, t, a)
            if adjusted is not state:
                if cut is not None:
                    raise ValueError("second clip")
                state, cut = adjusted, t
            r = finish(state, t, a)
            if r is not None:
                stop = t
        if t < 2*a:
            letter = ask(goal(state) if r is None else 0)
            letters.append(letter)
            if r is None:
                state = advance(state, *letter)
    if r is None or len(letters) > 4*a+12:
        raise ValueError("critical deadline")
    return dict(paper=letters, skipped=start, ranks=ranks, clip=cut, switch=stop, r=r)


def challenge(rule, k, start=0, bit=0):
    """Find 4k physical mistakes in a general table on 2k bodies."""
    allowance(2*k, k)
    slots = project(rule)
    if (type(start) is not int or not 0 <= start < len(rule)//4 or type(bit) is not int
            or bit not in (0, 1)):
        raise ValueError("invalid paper start")
    states = [2*start+bit]
    events = []

    def ask(g):
        p = states[-1]
        digit = slots[2*p+g]
        d, f = digit % 2, digit//2 % 2
        events.append((p % 2, g, (p % 2) ^ d, (p % 2) ^ f))
        states.append(digit//4)
        return g, d, f

    path = play(k, ask, bit)
    first = path["skipped"]
    q, v = divmod(states[first], 2)
    physical = materialize(2*k, k, v, path["switch"], path["r"], events[first:])
    final = replay(rule, path["r"], physical["z"], q, physical["local"], physical["word"])
    if final != [states[-1]//2, physical["final_local"]]:
        raise ValueError("physical replay")
    return dict(**physical, initial=q, final_shared=final[0], paper_start=start, paper_bit=bit,
                **{key: path[key] for key in ("skipped", "ranks", "clip", "paper")})


def study(plan, **_):
    from .anonymous_critical_checks import validate

    source = Path(__file__).resolve().parents[1]/"experiments/anonymous-critical-checks.json"
    return dict(checks=sha256(source.read_bytes()).hexdigest(), **validate())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("k", type=int, help="number of representatives")
    parser.add_argument("--orientation", type=int, metavar="N", help="trusted compact rule on N bodies")
    parser.add_argument("--rule", type=Path, help="JSON failure table, or slots with --orientation")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--bit", type=int, default=0, help="first paper read for the general rule")
    args = parser.parse_args()
    try:
        k, n = args.k, args.orientation
        allowance(2*k if n is None else n, k)
        rule = read_json(args.rule.read_bytes()) if args.rule else None
        if n is None:
            result = challenge(strikes(k) if rule is None else rule, k, args.start, args.bit)
        elif args.bit:
            parser.error("the orientation challenge chooses reads by physical assignment")
        else:
            result = orientation(upper_slots(n, k) if rule is None else rule, n, k, args.start)
        print(dumps(result))
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
