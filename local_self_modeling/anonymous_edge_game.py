"""Sharp mistake lower bound for n dual-goal bodies, arbitrary initialization.

A paper question tests one unit edge per possible relation. Only the final
window is physical. See docs/ANONYMOUS_EDGE_GAME.md for the uniform bound.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from pathlib import Path

from .anonymous_capacity import replay
from .anonymous_exact import expand
from .anonymous_overlap_law import slots
from .anonymous_simulation import canonical, project
from .validation import read_json


def target(n):
    if type(n) is not int or n < 2:
        raise ValueError("need n >= 2")
    return 2*n+(n-1)//2


def horizon(n):
    return 3*(target(n)-n)-1


@dataclass
class Band:
    """Longest feasible suffix, represented by its vertices [low, high]."""
    low: int = 0
    high: int = 0
    vertex: int = 0
    latest: int = 1  # sign of the more recently touched extreme edge

    def inward(self):
        diff = self.low+self.high-2*self.vertex
        return self.latest if not diff else (1 if diff > 0 else -1)

    def take(self, n, sign, flip):
        """Return demanded edge and the old edge evicted, if any."""
        b = self.vertex-int(sign < 0)
        self.vertex += sign*flip
        self.low = min(b, self.low)
        self.high = max(b+1, self.high)
        evicted = None
        if self.high-self.low > n:
            if b == self.low:
                self.high -= 1
                evicted = self.high
            else:
                evicted = self.low
                self.low += 1
        if b == self.low or b == self.high-1:
            self.latest = 1 if b == self.high-1 else -1
        return b, evicted


def challenge(rule, n, start=0, bit=0):
    """Extract a concrete indexed witness from an unrestricted failure table."""
    return _play(n, rule, project(rule), start, bit)


def _play(n, rule, table, start, bit):
    length = target(n)
    if (type(start) is not int or not 0 <= start < len(rule)//4
            or type(bit) is not int or bit not in (0, 1)):
        raise ValueError("invalid paper start")
    p = 2*start+bit
    bands = [Band(), Band()]
    last = [{}, {}]
    discarded = [0, 0]
    history = []
    for t in range(1, horizon(n)+1):
        d0, d1 = table[2*p] % 2, table[2*p+1] % 2
        active = d0 ^ d1
        # The two possible goals give opposite signs on the other axis.
        g = int(2*d0-1 != bands[1-active].inward())
        digit = table[2*p+g]
        flip = digit//2 % 2
        edges = []
        for r, band in enumerate(bands):
            sign = 2*((digit % 2) ^ (r*g))-1
            edge, evicted = band.take(n, sign, flip)
            if evicted is not None:
                discarded[r] = last[r].pop(evicted)
            last[r][edge] = t
            edges.append(edge)
        history.append((p, g, edges))
        p = digit//4
        for r in (0, 1):
            if t-discarded[r] >= length:
                return _realize(rule, n, start, bit, history, discarded[r], r, bands[r].low)
    raise ValueError("midpoint deadline exceeded")


def _realize(rule, n, start, bit, history, cut, r, low):
    window = history[cut:]
    p, g, edges = window[0]
    q, v = divmod(p, 2)
    d = (rule[2*p+g] % 2) ^ v
    e = edges[r]-low+(1 ^ d ^ (r*g))
    z, local = canonical(n, v, e)
    word = [[edges[r]-low, g] for _, g, edges in window]
    if len(word) != target(n) or any(not 0 <= i < n for i, _ in word):
        raise ValueError("wrong physical window")
    final = replay(rule, r, z, q, local, word)
    return dict(n=n, start=start, bit=bit, skipped=cut, initial=q, r=r, z=z,
                local=local, word=word, final=final)


def study(plan, **_):
    from .anonymous_edge_checks import validate

    spec = Path(__file__).resolve().parents[1]/"experiments/anonymous-edge-checks.json"
    return dict(checks=sha256(spec.read_bytes()).hexdigest(), **validate())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, help="number of dual-goal bodies")
    parser.add_argument("--rule", type=Path, help="JSON failure table, default overlap rule")
    parser.add_argument("--start", type=int, default=0, help="paper shared start")
    parser.add_argument("--bit", type=int, default=0, help="paper local read")
    args = parser.parse_args()
    try:
        rule = (read_json(args.rule.read_bytes()) if args.rule
                else expand(dict(slots=slots(args.n))))
        print(dumps(challenge(rule, args.n, args.start, args.bit)))
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
