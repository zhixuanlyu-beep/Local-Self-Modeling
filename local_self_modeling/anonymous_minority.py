"""Sharp trusted-start mistake lower bound for every number of representatives."""
from argparse import ArgumentParser
from hashlib import sha256
from json import dumps
from pathlib import Path
from typing import NamedTuple

from . import anonymous_alignment as alignment
from .anonymous_alignment import Range
from .anonymous_capacity import strikes
from .anonymous_population import EMPTY, minimum, update
from .validation import read_json


def optimum(n, k):
    alignment.allowance(n, k)
    return n+min(n, 2*k)-int(n == 2*k)


def at_peak(cell):
    return cell.both_zero+cell.both_one == max(1, cell.peak)


class Position(NamedTuple):
    """The learner's table is not needed to choose the next question."""
    axes: tuple = (Range(), Range())
    worlds: tuple = (EMPTY, EMPTY)
    m: int = 0
    again: str = ""

    def aligned(self):
        x, y = self.axes
        return bool(sum(x) and (x.left == y.left == 0 or x.right == y.right == 0))

    def excess(self, t):
        return t+1-sum(map(sum, self.axes))

    def u(self, t, r):
        return t+1-sum(self.axes[1-r])

    def dangerous(self, t, k, r):
        # At an upper end the outward label is m, at a lower end it is 1-m.
        z = self.m ^ int(not self.axes[r].left)
        pair = self.worlds[r]
        return (self.u(t, r) == 2*k-1 and at_peak(pair[z]) and minimum(pair)[1] == k)

    def goal(self, t, k):
        if self.again:
            return 1
        return int(self.aligned() and not any(self.dangerous(t, k, r) for r in (0, 1)))

    def advance(self, t, k, g, a, b, *, step=update):
        """Advance from t completed questions. A repeat cannot itself cause a repeat."""
        event = self.m, g, a, b
        axes = tuple(axis.move(a ^ self.m ^ (r*g), b ^ self.m)
                     for r, axis in enumerate(self.axes))
        worlds = tuple(step(pair, r, event) for r, pair in enumerate(self.worlds))
        child = Position(axes, worlds, b)
        if g and not self.again:
            if self.m == b and max(map(sum, axes)) == t+1:
                return child._replace(again="early")
            if child.excess(t+1) == -1 and min(child.u(t+1, r) for r in (0, 1)) >= 2*k-2:
                return child._replace(again="late")
        return child

    def finish(self, t, k):
        for r, axis in enumerate(self.axes):
            if t-max(axis) >= 2*k and sum(axis) <= 2*k+1 and minimum(self.worlds[r])[1] <= k:
                return r
        return None


def force(n, k, answer, bit=0):
    """From a prescribed start, construct a fixed world for n,k and a failure oracle."""
    length = optimum(n, k)
    if n <= 2*k:
        return alignment.force(n, k, answer, bit)
    if type(bit) is not int or bit not in (0, 1):
        raise ValueError("invalid initial local read")
    events, state, m = [], Position(m=bit), bit
    stop = relation = None
    for t in range(length):
        g = state.goal(t, k) if relation is None else 0
        a, b = answer(m, g)
        if a not in (0, 1) or b not in (0, 1):
            raise ValueError("invalid failure answer")
        events.append((m, g, a, b))
        if relation is None:
            state = state.advance(t, k, g, a, b)
            relation = state.finish(t+1, k)
            if relation is not None:
                stop = t+1
        m = b
    if stop is None or stop > 4*k+1:
        raise ValueError("missed the trusted deadline")
    return alignment.materialize(n, k, bit, stop, relation, events)


def challenge(rule, n, k, start=0, bit=0):
    return alignment.challenge_with(force, rule, n, k, start, bit)


def trusted(n, k, bit=0):
    """Challenge the matching upper policy, including both sides of the threshold."""
    optimum(n, k)
    if n <= 2*k:
        return alignment.trusted(n, k, bit)
    return challenge(strikes(k), n, k, bit=bit)


def study(plan, **_):
    from .anonymous_minority_checks import validate

    source = Path(__file__).resolve().parents[1]/"experiments/anonymous-minority-checks.json"
    return dict(checks=sha256(source.read_bytes()).hexdigest(), **validate())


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
        elif args.start:
            parser.error("--start requires --rule")
        else:
            record = trusted(args.n, args.k, args.bit)
        print(dumps(record))
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
