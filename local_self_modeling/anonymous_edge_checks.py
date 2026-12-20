"""Regression checks for the edge walk. The uniform proof is analytic."""
from functools import cache
from hashlib import sha256
from itertools import product
from typing import NamedTuple

from .anonymous_edge_game import Band, _play, horizon, target
from .anonymous_exact import expand
from .anonymous_overlap_law import slots
from .anonymous_simulation import project
from .validation import canonical_json


class Axis(NamedTuple):
    life: int = 0
    x: int = 0
    ages: tuple = ()  # last visit to each unit edge from left to right

    def sign(self, limit=None, ignore=False):
        if not self.ages:
            return 1
        low, high = 0, len(self.ages)-1
        if limit is not None:
            while self.ages[low] >= limit:
                low += 1
            while self.ages[high] >= limit:
                high -= 1
        gap = low+high+1-2*self.x
        if gap:
            return 1 if gap > 0 else -1
        if ignore:
            return self.exit()
        return 1 if self.ages[high] < self.ages[low] else -1

    def exit(self):
        return 1 if not self.ages or (self.x and self.ages[self.x-1] == 0) else -1

    def advance(self, n, sign, flip, reflect=False):
        a = [age+1 for age in self.ages]
        j = self.x-int(sign < 0)
        life = self.life+1
        if j < 0:
            a.insert(0, 0)
            j = 0
            if len(a) > n:
                life = a.pop()
        elif j == len(a):
            a.append(0)
            if len(a) > n:
                life = a.pop(0)
                j -= 1
        else:
            a[j] = 0
        x = j+int((sign > 0) == bool(flip))
        if reflect and x == j:
            a.reverse()
            x = len(a)-x
        return Axis(life, x, tuple(a))

    def guaranteed(self, n):
        if not self.life:
            return 0
        j = self.ages.index(0)
        return self.life+n-1-max(j, len(self.ages)-1-j)

    def radius(self, n, length):
        if self.life < length:
            return n
        j = self.ages.index(0)
        return max(abs(i-j) for i, a in enumerate(self.ages) if a < length)


def enumerate_game(n):
    """Reflect each last exit to + and forget axis order. Try all learner moves."""
    stop = target(n)
    visited = set()
    terminals = 0

    @cache
    def walk(pair):
        nonlocal terminals
        if pair in visited:
            raise ValueError("midpoint loop")
        visited.add(pair)
        length = 1
        for fixed, sign, flip in product(range(2), (1, -1), range(2)):
            a, b = pair[fixed], pair[1-fixed]
            u = a.advance(n, sign, flip, True)
            v = b.advance(n, b.sign(), flip, True)
            if max(u.guaranteed(n), v.guaranteed(n)) >= stop:
                terminals += 1
            else:
                length = max(length, 1+walk(tuple(sorted((u, v)))))
        visited.remove(pair)
        return length

    depth = walk((Axis(), Axis()))
    if depth > horizon(n):
        raise ValueError("long policy path")
    return dict(n=n, nodes=walk.cache_info().currsize, terminals=terminals, depth=depth)


def alternating_finish(n, pair):
    """Sufficient stopping test when subsequent questions toggle the goal."""
    for length in range(1, max(a.life for a in pair)+1):
        if length-1-sum(a.radius(n, length) for a in pair) >= (n-1)//2:
            return True
    return False


def counterexample(n, mode):
    """Keep both physical axes and signs. No symmetry is used for loop equality."""
    pending, seen, path = {}, set(), []

    def search(pair):
        if pair in pending:
            return dict(n=n, mode=mode, repeat=pending[pair], moves=path.copy())
        if pair in seen:
            return None
        pending[pair] = len(path)
        order = sorted((0, 1), key=lambda i: -pair[i].life)
        for fixed, forward, flip in product(order, (1, -1), (1, 0)):
            a, b = pair[fixed], pair[1-fixed]
            sign = forward*a.exit()
            limit = {"recent": n, "common": min(a.life, b.life), "exit": None}[mode]
            other = b.sign(limit, ignore=mode == "exit")
            following = (a.advance(n, sign, flip), b.advance(n, other, flip))[::1-2*fixed]
            if alternating_finish(n, following):
                continue
            path.append([fixed, sign, other, flip])
            result = search(following)
            if result:
                return result
            path.pop()
        del pending[pair]
        seen.add(pair)
        return None

    result = search((Axis(), Axis()))
    if result is None:
        raise ValueError("expected a failure of a simplified policy")
    return result


def center(a):
    return (a.low+a.high-int(a.latest < 0))//2


def local_checks():
    """All local cases through width 128, including both sides of a tie."""
    totals = dict(updates=0, inward=0, tied=0, slides=0)
    for width in range(1, 129):
        p = (width-1)//2
        for x, latest in product(range(width+1), (-1, 1)):
            if width > 1 and ((x == 0 and latest > 0) or (x == width and latest < 0)):
                continue
            a = Band(0, width, x, latest)
            m, depth = center(a), min(x, width-x)
            gap = max(m-x, x-m-1)
            if not 0 <= gap <= p or a.inward() != (1 if x <= m else -1):
                raise ValueError("wrong center")
            for sign, flip in product((-1, 1), (0, 1)):
                grow = x+sign not in range(width+1)
                bounds = [width+1, width] if grow and width > 1 else [width+1]
                for n in bounds:
                    b = Band(0, width, x, latest)
                    edge, lost = b.take(n, sign, flip)
                    d = min(b.vertex-b.low, b.high-b.vertex)
                    if (lost is not None) != (grow and n == width):
                        raise ValueError("missed slide")
                    if d < (1-flip if grow else depth-flip):
                        raise ValueError("depth dropped")
                    totals["updates"] += 1
                    if lost is not None:
                        totals["slides"] += 1
                        continue
                    updated = center(b)
                    new_gap = max(updated-b.vertex, b.vertex-updated-1)
                    if (abs(m-updated) > 1 or abs(updated-edge) > abs(m-edge)
                            or new_gap > gap+flip or abs(m-edge) > gap+1):
                        raise ValueError("unbounded shift")
                    if sign == a.inward():
                        if (grow or updated != m or new_gap != max(0, gap-flip)
                                or abs(edge-m) != gap or d < min(depth+flip, p)):
                            raise ValueError("inward movement")
                        if depth >= p and min(edge, width-1-edge) != p:
                            raise ValueError("shallow central edge")
                        totals["inward"] += 1
                        totals["tied"] += 2*x == width
    return totals


def primitive(word):
    for size in range(1, len(word)+1):
        base = word[:size]
        if base*(len(word)//size) == word:
            return base
    raise ValueError("empty period")


def periodic_rule(word):
    """Learn the phase after a single period even with a corrupt shift register."""
    base = primitive(tuple(word))
    d = len(base)
    repeated = [sum(g == base[j-1] == c for j, g in enumerate(base)) for c in (0, 1)]
    favored = int(repeated[1] > repeated[0])
    direction = (1, 1-2*favored)
    outgoing, incoming = [None]*d, []
    axis = 0
    for j, g in enumerate(base):
        if base[j-1] == g:
            arrival = (1, 1-2*g)
            exit_signs = arrival if g == favored else tuple(-s for s in arrival)
        else:
            arrival = tuple(direction[axis]*(1 if i == axis else 1-2*g) for i in (0, 1))
            exit_signs = tuple(s if i == axis else -s for i, s in enumerate(arrival))
            axis ^= 1
        outgoing[j-1] = exit_signs
        incoming.append(arrival)

    states = 1 << d
    table = [4*((2*q+g) % states) for q in range(states) for g in (0, 1)]
    phases = []
    for j, g in enumerate(base):
        q = sum(base[(j-1-i) % d] << i for i in range(d))
        phases.append(q)
        table[2*q+g] += int(incoming[j][0] > 0)+2*int(incoming[j] == outgoing[j])
    return table, phases, direction


def period_row(word):
    table, phases, direction = periodic_rule(word)
    d = len(phases)
    states = len(table)//2
    for i in range(d):
        possible = list(range(states))
        for j in range(d):
            g = word[(i+j) % d]
            possible = sorted({table[2*q+g]//4 for q in possible})
        if possible != [phases[i]]:
            raise ValueError("failed to synchronize")
    drift = []
    for r in (0, 1):
        x, edges = 0, []
        for j in range(d+1):
            g = word[j % d]
            digit = table[2*phases[j % d]+g]
            sign = 2*((digit % 2) ^ (r*g))-1
            edges.append(x-int(sign < 0))
            x += sign*(digit//2 % 2)
        delta = [direction[r]*(b-a) for a, b in zip(edges, edges[1:])]
        if min(delta) < 0 or 2*sum(delta) < d:
            raise ValueError("insufficient periodic drift")
        drift.append(sum(delta))
    return dict(word="".join(map(str, word)), period=d, starts=states*d, drift=drift,
                table=sha256(canonical_json(table)).hexdigest())


def sample_rule(states, variant):
    """A reproducible stream of general tables, with no assumption of good behavior."""
    return [int.from_bytes(sha256(f"edge/{states}/{variant}/{i}".encode()).digest()[:8],
                           "big") % (4*states) for i in range(4*states)]


def witnesses(n, kind, states=0, variant=0):
    rule = (expand(dict(slots=slots(n))) if kind == "overlap"
            else sample_rule(states, variant))
    table = project(rule)
    starts = range(len(table)//2) if kind == "overlap" and n <= 12 else (0,)
    digest = sha256()
    longest = None
    for p in starts:
        example = _play(n, rule, table, p//2, p % 2)
        digest.update(canonical_json(example))
        if longest is None or example["skipped"] > longest["skipped"]:
            longest = example
    return dict(kind=kind, n=n, states=len(rule)//4, variant=variant,
                runs=len(starts), digest=digest.hexdigest(), longest=longest)


def validate():
    return dict(
        local=local_checks(),
        games=[enumerate_game(n) for n in range(2, 7)],
        controls=[counterexample(n, mode) for n, mode in
                  [(3, "exit"), (3, "recent"), (7, "common")]],
        periods=[period_row(w) for d in range(1, 9) for w in product((0, 1), repeat=d)],
        overlap=[witnesses(n, "overlap") for n in [*range(2, 33), 41, 63, 64, 97, 128]],
        general=[witnesses(n, "general", states, i) for n in (2, 5, 8, 13, 52, 257, 1024)
                 for states in (1, 3, 11, 128) for i in range(3)],
    )
