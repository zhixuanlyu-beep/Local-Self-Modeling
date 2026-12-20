"""Finite checks of the trusted minority policy, including its two ablations."""
from functools import cache
from itertools import product

from .anonymous_alignment import Range
from .anonymous_alignment_checks import arbitrary, cost_ok
from .anonymous_capacity import strikes
from .anonymous_minority import Position, at_peak, challenge, trusted
from .anonymous_population import minimum, update


def check_live(state, t, k, terminal):
    """Check all inequalities used before the last repeat. No sampling."""
    if not t:
        return
    a = 2*k
    e = state.excess(t)
    us = [state.u(t, r) for r in (0, 1)]
    if (e < -1 or max(us) > a or (e < 0 and max(us) < a-1)):
        raise ValueError("range budget")
    if state.again == "late":
        if (e != -1 or min(us) < a-2 or sorted(min(x) for x in state.axes) != [0, 1]):
            raise ValueError("bad late geometry")
    tight = []
    for r, pair in enumerate(state.worlds):
        axis = state.axes[r]
        q = [max(1, c.peak) for c in pair]
        if (sum(q) > k or sum(axis) != sum(c.zero+c.one for c in pair)
                or sum(axis) > a+1 or us[1-r]+min(axis) > a):
            raise ValueError("unusable live axis")
        if terminal:
            continue
        full = sum(map(at_peak, pair)) if state.aligned() else 0
        if not cost_ok(us[r], q, full):
            raise ValueError("representative inequality")
        if state.aligned() and us[r] == a-1 and sum(q) == k and full:
            outward = state.dangerous(t, k, r)
            if outward and e < 0:
                raise ValueError("second simultaneous expansion")
            tight.append(outward)
    if len(set(tight)) > 1:
        raise ValueError("opposite tight labels")


def frontier(k):
    step = cache(update)
    current = {(Position(), None): 1}
    layers, answers = [], 0
    for t in range(4*k+1):
        nxt = {}
        leaves = early = late = guards = 0
        for (state, remaining), ways in current.items():
            check_live(state, t, k, remaining is not None)
            g = state.goal(t, k)
            if state.again == "early":
                early += 1
            if state.again == "late":
                late += 1
                remaining = 3
            if state.aligned() and not g:
                guards += 1
            for a, b in product((0, 1), repeat=2):
                child = state.advance(t, k, g, a, b, step=step)
                r = child.finish(t+1, k)
                if r is None:
                    if remaining == 1:
                        raise ValueError("late repeat did not force a finish")
                    key = (child, None if remaining is None else remaining-1)
                    nxt[key] = nxt.get(key, 0)+ways
                else:
                    size, reps = minimum(child.worlds[r])
                    if size > 2*k+1 or reps > k or t+1-max(child.axes[r]) < 2*k:
                        raise ValueError("bad switch")
                    leaves += ways
        layers.append([len(current), leaves, early, guards, late])
        answers += leaves
        current = nxt
        if not current:
            break
    if current:
        raise ValueError("open strategy tree")
    return dict(k=k, layers=layers, paths=answers)


def terminals(k):
    """P at the upper end, R one below. Include potentially unreachable cases."""
    a = 2*k

    def walk(p, r, t, commands):
        if commands:
            if t-max(r) >= a or t-max(p) >= a:
                return [(commands, int(t-max(r) >= a))]
            if len(commands) >= 3:
                raise ValueError("late geometry")
        g = int(not commands or p.right == r.right == 0)
        out = []
        for s, f in product((0, 1), repeat=2):
            x, y = p.move(s, f), r.move(s ^ g, f)
            if not commands and s and t+1-sum(r) == a-1 and t+1-max(y) < a:
                raise ValueError("the other axis must finish on a costly outward mark")
            out.extend(walk(x, y, t+1, commands+str(2*s+f)))
        return out

    for u, v in product((a-2, a-1), (a-2, a-1, a)):
        if max(u, v) >= a-1:
            yield dict(k=k, u=u, v=v, leaves=walk(Range(u+1, 0), Range(v, 1), u+v, ""))


def control(k, omit):
    """Remove just one amendment and exhibit a complete losing answer string."""
    if omit not in ("guard", "late"):
        raise ValueError("unknown ablation")
    a = 2*k
    state, events = Position(), []
    for t in range(2*a+1):
        g = state.goal(t, k)
        if omit == "guard":
            if state.aligned():
                g = 1
            positive, flip = (1 if t < a else g), 1
        else:
            if state.again == "late":
                g = 0
            positive, flip = (1 ^ g if a <= t < 2*a-2 else 1), int(t != 2*a-1)
        event = [state.m, g, state.m ^ positive, state.m ^ flip]
        events.append(event)
        state = state.advance(t, k, *event[1:])
        if state.finish(t+1, k) is not None:
            raise ValueError("ablation unexpectedly succeeded")
    needs = [list(minimum(pair)) for pair in state.worlds]
    if any(b <= a+1 and d <= k for b, d in needs):
        raise ValueError("counterplay fits")
    return dict(k=k, omit=omit, events=events, needs=needs)


def panel(n, k):
    table = strikes(k)
    states = 1+(3*n+k) % 29
    general = arbitrary(states)
    paths = []
    for m in (0, 1):
        paths.append(trusted(n, k, m))
        paths.append(challenge(table, n, k, (n+k+m) % (2*k), m))
        paths.append(challenge(general, n, k, (n+2*k+m) % states, m))
    if any(len(p["word"]) != n+2*k for p in paths):
        raise ValueError("wrong length")
    return dict(n=n, k=k, paths=paths)


def validate():
    sizes = [(n, k) for k in range(2, 26) for n in (2*k+1, 2*k+2, 3*k, 4*k+5)]
    sizes += [(127, 63), (512, 211), (1025, 512), (4096, 41)]
    return dict(trees=[frontier(k) for k in range(2, 6)],
                terminals=[row for k in (2, 3, 100) for row in terminals(k)],
                controls=[control(k, omit) for k in range(2, 34) for omit in ("guard", "late")],
                panels=[panel(n, k) for n, k in sorted(set(sizes))])
