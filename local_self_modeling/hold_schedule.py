"""Count labeled task orders via paired body-bit projections."""

from collections import Counter
from itertools import combinations
from math import comb, factorial

from .continuing_gate import FULL, outcomes
from .hold_recurrence import match, pulse, reply
from .joint_emergence import protocol


def gaps(bits):
    distances = [next(k for k in range(1, len(bits)+1) if bits[t-k] == bit)
                 for t, bit in enumerate(bits)]
    return min(distances), max(distances)


def orders():
    patterns = {}
    for positions in combinations(range(16), 8):
        zeros = tuple(i for i in range(16) if i not in positions)
        patterns[positions] = (zeros, gaps([int(i in positions) for i in range(16)]))
    counts = Counter()
    for positions, (zeros, first) in patterns.items():
        orbit = {tuple(sorted((i+k)%16 for i in positions)) for k in range(16)}
        if positions != min(orbit):
            continue
        for a in combinations(positions, 4):
            for b in combinations(zeros, 4):
                second = patterns[tuple(sorted(a+b))][1]
                counts[first+second] += len(orbit)
    return [dict(gaps=list(pair), orders=count*factorial(4)**4)
            for pair, count in sorted(counts.items())]


def stationary(records, good, start):
    counts = Counter((p%2, mask) for p, mask in enumerate(good) if mask in (0, FULL))
    wrong = correct = affected = 0
    for row in records:
        bad = ok = 0
        for port in (0, 1):
            low, high = row["gaps"][2*port:2*port+2]
            for width in range(start, start+16):
                if width < low:
                    bad += 4*counts[port, 0]
                if width >= high:
                    ok += 4*counts[port, FULL]
        affected += row["orders"] if bad else 0
        wrong += bad*row["orders"]
        correct += ok*row["orders"]
    return dict(start=start, wrong=wrong, correct=correct, affected=affected)


def boundary():
    def count(length):
        return comb(15-length, 7)*factorial(8)**2
    return [dict(tail=i, head=j, gap=i+j+1, pairs=count(i)*count(j))
            for i in range(9) for j in range(9)]


class Prescribed:
    def __init__(self):
        self.flips = iter((20, 18))

    def randrange(self, n):
        return next(self.flips)


def alternate(good):
    order = [i+offset for i in range(8) for offset in (0, 8)]
    word = hold = history = 0
    rng = Prescribed()
    trace = []
    for t in order*2:
        bit = reply(word, t)
        x = match(history, bit, 1, False)
        history = (history*2+bit) & FULL
        s = good[word % (1<<18)] >> t & 1
        events = []
        for symbol in (s, x):
            word, hold, event = pulse(word, hold, symbol, rng)
            events.append(event)
        trace.append([t, bit, s, x, *events, word, hold])
    return trace


def longest(good):
    p = good.index(FULL)
    order = sorted(range(16), key=lambda t: (t>>2)&1)
    cycle = order+order[::-1]
    bits = [reply(p, t) for t in cycle]
    matches = []
    for w in range(1, 18):
        history = sum(b<<k for k,b in enumerate(reversed(bits[-17:])))
        result = []
        for b in bits:
            result.append(match(history, b, w, False))
            history = (2*history+b) % (1<<17)
        matches.append(result)
    return dict(program=p, cycle=cycle, replies=bits, matches=matches)


def evidence():
    good, _ = outcomes()
    records = orders()
    return dict(protocol("hold-schedule"), orders=records, boundary=boundary(),
                stationary=[stationary(records, good, start) for start in (1, 2)],
                alternating=alternate(good), longest=longest(good))
