"""Exact absolute tracking of an unknown integrator after a finite memory cut."""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement


def validate(gains, h, q):
    if (not gains or gains[0] < 1 or any(x >= y for x, y in zip(gains, gains[1:]))
            or type(h) is not int or h < 0 or q < 0):
        raise ValueError("need strictly increasing gains >= 1, a horizon and a noise radius")


def windows(gains, m, q):
    """Maximal groups sharing a prefix, including isolated singletons."""
    last = -1
    for left, low in enumerate(gains):
        right = left
        while right+1 < len(gains) and m*(gains[right+1]-low) <= 2*q:
            right += 1
        if right > last:
            yield tuple(range(left, right+1))
            last = right


def regimes(gains, h, q, group):
    """v=0 and the right limit after each separation, retaining equalities at zero."""
    m = h//2
    pairs = {(i, j): (2*q/(gains[j]-gains[i])-m if j != i else F(1))
             for i, j in combinations_with_replacement(group, 2)}
    yield F(0), False, [ij for ij, cut in pairs.items() if cut >= 0]
    if h % 2:
        for v in sorted(set(c for c in pairs.values() if 0 <= c < 1)):
            yield v, True, [ij for ij, cut in pairs.items() if cut > v]


def decoder_indices(n, slots):
    return [max(k for k in slots if k <= i) for i in range(n)]


def rank_regime(gains, indices, adaptive, regime):
    """Infimal tolerance, identifying when a strictly positive right step is essential."""
    v, open_left, pairs = regime
    flat = F(0)
    rising = 1-gains[0]*(1-v) if not adaptive else F(-1)
    for i, j in pairs:
        low, high, code = gains[i], gains[j], gains[indices[i]]
        flat = max(flat, (high-code)/(high+code))
        if adaptive:
            rising = max(rising, 1-low*(1-v), (2*high-code-(1-v)*code*high)/(2*high+code))
    return max(flat, rising), open_left and rising >= flat


def peak(gains, indices, adaptive, regime, t):
    """Move a rational distance into an open regime at a certified tolerance."""
    v, open_left, pairs = regime
    if not open_left:
        return v
    if adaptive:
        top = F(1)
        for i, j in pairs:
            code = (1-t)/gains[indices[i]]
            top = min(top, 1-(1-t)/gains[i], 1+(1+t)/gains[j]-2*code)
    else:
        top = 1-(1-t)/gains[0]
    if top <= v:
        raise ValueError("no margin to make a strict separation")
    return (top+v)/2


def policies(gains, h, q, adaptive=True, offset=F(1, 10000)):
    """All memory budgets at once. Every returned controller has an attainable loss."""
    gains, q, offset = tuple(map(F, gains)), F(q), F(offset)
    validate(gains, h, q)
    if offset <= 0:
        raise ValueError("positive approximation offset required")
    n = len(gains)
    adaptive = bool(adaptive and h >= 3 and h % 2)
    groups = list(windows(gains, h//2, q)) if adaptive else [tuple(range(n))]
    options = [list(regimes(gains, h, q, g)) for g in groups]
    answers = []
    incumbent = None
    for budget in range(1, n+1):
        for extra in combinations(range(1, n), budget-1):
            slots = (0,)+extra
            indices = decoder_indices(n, slots)
            chosen = [min(rows, key=lambda r: rank_regime(gains, indices, adaptive, r))
                      for rows in options]
            cost, open_cost = max(rank_regime(gains, indices, adaptive, r) for r in chosen)
            key = (cost, open_cost, len(slots), slots)
            if incumbent is None or key < incumbent:
                incumbent = key
                tolerance = cost+min(offset, (1-cost)/2) if open_cost else cost
                peaks = [peak(gains, indices, adaptive, r, tolerance) for r in chosen]
                chosen_policy = dict(infimum=str(cost), attained=not open_cost, loss=str(tolerance),
                                     slots=list(slots), adaptive=adaptive, peaks=list(map(str, peaks)))
        answers.append(chosen_policy.copy())
    return answers


def solve(gains, h, q, memory, *, adaptive=True, offset=F(1, 10000)):
    if type(memory) is not int or memory <= 0:
        raise ValueError("positive memory budget required")
    series = policies(gains, h, q, adaptive, offset)
    return series[min(len(series), memory)-1]


class Controller:
    """The only transfer to deliver() is a slot number. Configuration is fixed."""

    def __init__(self, gains, h, q, policy):
        self.gains, self.h, self.q = tuple(map(F, gains)), h, F(q)
        validate(self.gains, h, self.q)
        self.loss = F(policy["loss"])
        self.code = tuple((1-self.loss)/self.gains[k] for k in policy["slots"])
        self.adaptive = policy["adaptive"]
        self.peaks = tuple(map(F, policy["peaks"]))
        self.groups = (tuple(windows(self.gains, h//2, self.q)) if self.adaptive
                       else (tuple(range(len(self.gains))),))
        if (not self.code or not 0 <= self.loss < 1 or len(self.groups) != len(self.peaks)
                or any(not 0 <= v < 1 for v in self.peaks)):
            raise ValueError("invalid frozen policy")

    def learn(self, report):
        """report(t, u) consumes the command, returning a reading. No future goal."""
        live = list(range(len(self.gains)))
        position, step = F(0), 0

        def advance(u):
            nonlocal position, step, live
            step += 1
            position += u
            reading = F(report(step, u))
            live = [i for i in live if abs(reading-self.gains[i]*position) <= self.q]
            if not live:
                raise ValueError("impossible sensor history")

        m = self.h//2
        for _ in range(m):
            advance(F(1))
        group = next(k for k, g in enumerate(self.groups) if g[0] <= live[0] and live[-1] <= g[-1])
        v = self.peaks[group]
        if self.h % 2:
            advance(v)
        label = max(k for k, c in enumerate(self.code) if c*self.gains[live[0]] >= 1-self.loss)
        end = max(v, 1-self.code[label]) if self.adaptive else v
        if m:
            brake = (end-position)/m
            for _ in range(m):
                advance(brake)
        return label

    def deliver(self, label, goal):
        if not 0 <= label < len(self.code) or abs(goal) > 1:
            raise ValueError("invalid frozen label or late goal")
        c = self.code[label]
        return c*F(goal)-(1-c if self.adaptive else self.peaks[0])


def study(plan, **_):
    from .terminal_tracking_checks import experiment
    return experiment(plan)
