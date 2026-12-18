"""When can the history of feasible law sets replace raw noisy observations?"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from math import comb

from .support_game import dominates, projection, replay_policy, solve
from .support_panel import catalogue, panel


def bits(value, length):
    return tuple(int(c) for c in f"{value:0{length}b}")


def codebook(f, k):
    """Four emission words. The pair with larger error allowance is arranged first."""
    if not 0 <= k <= f or f < 1:
        raise ValueError("need integer f >= 1 and a mode in 0..f")
    m = min(k, f-k)
    p, length = 2*(f-m)+1, 2*f+2
    # Third and fourth differ on m deleted ones and m+1 added ones.
    left = (0,)*length, (1,)*p+(0,)*(length-p)
    tail = (1,)*(length-p)
    right = ((1,)*(f-m)+(0,)*(f-m+1)+tail,
             (0,)*m+(1,)*(f-2*m)+(1,)*(m+1)+(0,)*(f-2*m)+tail)
    return left + right if k == m else right + left


def feasible(f, m, k, *, enumerate_tapes=False):
    """Test exclusive decoding using either raw tapes or analytic ball separation."""
    codes = codebook(f, k)
    allowance = (f-m, f-m, m, m)
    if enumerate_tapes:
        words = [int("".join(map(str, row)), 2) for row in codes]
        for tape in range(1 << len(codes[0])):
            if sum((tape ^ w).bit_count() <= r for w, r in zip(words, allowance)) > 1:
                return False
        return True
    return all(sum(a != b for a, b in zip(codes[i], codes[j])) > allowance[i]+allowance[j]
               for i, j in combinations(range(4), 2))


def fixture(f):
    """Compile the cut-memory experiment to the same delivery game as earlier studies."""
    if f < 1:
        raise ValueError("positive error budget required")
    width = f.bit_length()
    length = 2*f+2
    menu = [(0,)*f + bits(k, width) + (0,)*length + bits(i, 2)
            for k in range(f+1) for i in range(4)]

    def machine(i):
        def edge(state, action):
            phase, t, v = state
            if phase == "group":
                target = ("group", t+1, 0) if t+1 < f else ("mode", 0, 0)
                return target, i//2
            if phase == "mode":
                mode = v*2+action
                if t+1 < width:
                    return ("mode", t+1, mode), 0
                if mode > f:
                    return ("dead", 0, 0), 0
                return ("code", 0, mode), 0
            if phase == "code":
                target = ("code", t+1, v) if t+1 < length else ("choice", 0, 0)
                return target, codebook(f, v)[i][t]
            if phase == "choice" and not t:
                return ("choice", 1, action), 0
            if phase == "choice":
                return ("dead", 0, 0), int(v*2+action == i)
            return state, 0

        ids = {("group", 0, 0): 0}
        queue = deque(ids)
        transitions, outputs = [], []
        while queue:
            state = queue.popleft()
            for a in range(2):
                child, y = edge(state, a)
                if child not in ids:
                    ids[child] = len(ids)
                    queue.append(child)
                transitions.append(ids[child])
                outputs.append(y)
        return tuple(transitions), tuple(outputs), 0

    return [machine(i) for i in range(4)], menu


def construction():
    audit = []
    for f in range(1, 33):
        modes = []
        for m in range(f+1):
            winners = [k for k in range(f+1) if feasible(f, m, k)]
            if f <= 4 and winners != [k for k in range(f+1) if feasible(f, m, k, enumerate_tapes=True)]:
                raise ValueError("explicit tapes disagree with distance decoder")
            modes.append(winners)
        audit.append(modes)

    fixtures = []
    for f, budget in ((1, 0), (1, 1), (2, 2)):
        laws, menu = fixture(f)
        row = dict(f=f, errors=budget, horizon=len(menu[0]), menu=menu, laws=laws)
        for reduced in (False, True):
            report = solve(laws, menu, budget, reduced=reduced)
            depth = report["depth"]
            count = 0
            if depth is not None:
                count = replay_policy(laws, menu, budget, report, reduced=reduced)
                if count != sum(comb(depth, k) for k in range(budget+1))*4:
                    raise ValueError("did not cover the disjoint terminal tapes for all four laws")
            row["reduced" if reduced else "raw"] = dict(
                depth=depth, terminal_tapes=count, nodes=len(report["states"]),
                losing=len(report["traps"]))
        fixtures.append(row)
    return dict(modes=audit, fixtures=fixtures)


def tape_check():
    # Even-parity vertices of the three-cube. Each triple has a common radius-one tape.
    words = (0, 3, 5, 6)
    return [[subset, [x for x in range(8) if all((x ^ w).bit_count() <= 1 for w in subset)]]
            for n in (2, 3, 4) for subset in combinations(words, n)]


def check_update(n, max_budget):
    """Post-panel check of the induction step on every retained subvector."""
    profiles = list(product(range(max_budget+1), repeat=n))
    tested = failures = 0
    for hard, easy in product(profiles, repeat=2):
        if not dominates(hard, easy):
            continue
        for truths in product((0, 1), repeat=n):
            virtual = projection(hard, truths)
            for report in (0, 1):
                actual = tuple(k-(b != report) for k, b in zip(easy, truths))
                if min(actual) >= 0:
                    tested += 1
                    if virtual is None or not dominates(virtual, actual):
                        if min(sum(truths), n-sum(truths)) <= 1:
                            raise ValueError("singleton split lost the projection guarantee")
                        failures += 1
    return dict(size=n, max_budget=max_budget, comparisons=tested, no_projection=failures)


def study(plan, **_):
    settings = [(1, 0), (1, 1), (2, 1)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        panels = dict(pool.map(panel, settings))
    return dict(catalogue=catalogue()[0], construction=construction(), tape=tape_check(),
                panels=panels, post_panel_updates=[check_update(n, 2) for n in range(1, 5)])
