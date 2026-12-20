"""A trusted-start adversary using only the previous write and the two ranges."""
from argparse import ArgumentParser
from hashlib import sha256
from json import dumps
from pathlib import Path
from typing import NamedTuple

from .anonymous_capacity import replay, strikes
from .anonymous_population import realize
from .anonymous_tree import START, predict, repair
from .validation import read_json


def allowance(n, k):
    if type(n) is not int or type(k) is not int or not 2 <= k <= n:
        raise ValueError("need n >= k >= 2")
    return min(n, 2*k-1)


class Range(NamedTuple):
    left: int = 0
    right: int = 0

    def move(self, positive, flip):
        if positive:
            return Range(self.left+flip, max(1, self.right)-flip)
        return Range(max(1, self.left)-flip, self.right+flip)


class Policy(NamedTuple):
    x: Range = Range()
    y: Range = Range()
    extra: bool = False

    def goal(self):
        return int(self.extra or (sum(self.x) and
                                  ((not self.x.left and not self.y.left)
                                   or (not self.x.right and not self.y.right))))

    def advance(self, t, positive, flip):
        """t questions completed. positive is the new direction on relation zero."""
        g = self.goal()
        x = self.x.move(positive, flip)
        y = self.y.move(positive ^ g, flip)
        extra = False
        if g and not self.extra and not flip:
            old = self.x if sum(x) > sum(self.x) else self.y
            extra = sum(old) == t
        return Policy(x, y, extra)

    def finish(self, t, budget):
        for r, axis in enumerate((self.x, self.y)):
            if t-sum(axis) >= budget:
                return r
        return None


def force(n, k, answer, bit=0):
    """answer(m,g) returns the attempted command and new bit after failure."""
    budget = allowance(n, k)
    if type(bit) is not int or bit not in (0, 1):
        raise ValueError("invalid initial local read")
    events = []
    m, state = bit, Policy()
    relation, stop = None, None
    for t in range(n+budget):
        g = state.goal() if relation is None else 0
        a, b = answer(m, g)
        events.append((m, g, a, b))
        if relation is None:
            state = state.advance(t, a ^ m, b ^ m)
            relation = state.finish(t+1, budget)
            if relation is not None:
                stop = t+1
        m = b
    if stop is None or stop > 2*budget:
        raise ValueError("alignment deadline exceeded")
    return materialize(n, k, bit, stop, relation, events)


def materialize(n, k, bit, stop, relation, events):
    """Assign the fixed world and check it from the first question to the last."""
    z, local, word = realize(n, k, events, relation)
    actual = local.copy()
    for (m, g, a, b), (i, goal) in zip(events, word, strict=True):
        if (g != goal or (g and i >= k) or actual[i] != m
                or a == z[i] ^ (relation*g)):
            raise ValueError("unrealized event")
        actual[i] = b
    return dict(n=n, k=k, bit=bit, switch=stop, r=relation, z=z, local=local,
                word=word, final_local=actual)


def challenge(rule, n, k, start=0, bit=0):
    """The chosen shared state is also the actual start. No prefix is discarded."""
    return challenge_with(force, rule, n, k, start, bit)


def challenge_with(strategy, rule, n, k, start, bit):
    if (not rule or len(rule) % 4 or type(start) is not int or not 0 <= start < len(rule)//4
            or any(type(v) is not int or not 0 <= v < len(rule) for v in rule)):
        raise ValueError("invalid rule or start")
    q = start

    def answer(m, g):
        nonlocal q
        digit = rule[4*q+2*m+g]
        q = digit//4
        return digit % 2, digit//2 % 2

    result = strategy(n, k, answer, bit)
    final = replay(rule, result["r"], result["z"], start, result["local"], result["word"])
    if final != [q, result["final_local"]]:
        raise ValueError("bad final state")
    return dict(result, initial=start, final_shared=q)


def trusted(n, k, bit=0):
    """Replay the published upper policy without materializing its whole table."""
    allowance(n, k)
    if n > 2*k:
        return challenge(strikes(k), n, k, bit=bit)
    q = START

    def answer(m, g):
        nonlocal q
        a = predict(q, m, g)
        q, b = repair(n, k, q, m, g)
        return a, b

    return dict(force(n, k, answer, bit), initial=START, final_shared=q)


def study(plan, **_):
    from .anonymous_alignment_checks import validate

    source = Path(__file__).resolve().parents[1]/"experiments/anonymous-partial-edges.json"
    return dict(source=sha256(source.read_bytes()).hexdigest(), **validate())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("--rule", type=Path, help="JSON failure table, default trusted policy")
    parser.add_argument("--start", type=int, default=0, help="shared state of the supplied rule")
    parser.add_argument("--bit", type=int, default=0, help="first local read")
    args = parser.parse_args()
    try:
        if args.rule:
            rule = read_json(args.rule.read_bytes())
            record = challenge(rule, args.n, args.k, args.start, args.bit)
        elif args.start != 0:
            parser.error("--start requires --rule")
        else:
            record = trusted(args.n, args.k, args.bit)
        print(dumps(record))
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
