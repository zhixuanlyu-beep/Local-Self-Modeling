"""Independent absolute tracking audit using endpoint actions and symbolic limits.

No project imports. A triple (x, y, z) means x + y*epsilon + z*epsilon**2.
All comparisons in this script are affine, so lexicographic order suffices.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations_with_replacement, product
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZERO = (F(0), F(0), F(0))
ONE = (F(1), F(0), F(0))


def check(value, message):
    if not value:
        raise ValueError(message)


def add(x, y):
    return x[0]+y[0], x[1]+y[1], x[2]+y[2]


def neg(x):
    return -x[0], -x[1], -x[2]


def times(x, c):
    return c*x[0], c*x[1], c*x[2]


@lru_cache(maxsize=50000)
def effective(low, high, gain, loss, extra, feedback):
    """Evaluate actual two endpoint commands after the chosen braking distance."""
    slope = times(add(ONE, neg(loss)), 1/gain)
    drift = add(ONE, neg(slope)) if feedback else extra
    position = max(extra, drift)
    for g in (1, -1):
        u = add(times(slope, g), neg(drift))
        if u > ONE or neg(u) > ONE:
            return False
        for b in {low, high}:
            delta = add(times(add(position, u), b), times(ONE, -g))
            if max(delta, neg(delta)) > loss:
                return False
    return True


@lru_cache(maxsize=2000)
def possible_groups(gains, m, q):
    """Enumerate every subset then keep inclusion-maximal common-prefix groups."""
    groups = []
    for mask in range(1, 1 << len(gains)):
        group = tuple(i for i in range(len(gains)) if mask & (1 << i))
        if m*(gains[group[-1]]-gains[group[0]]) <= 2*q:
            groups.append(group)
    return sorted(g for g in groups if not any(set(g) < set(k) for k in groups))


@lru_cache
def presence(n):
    # Index one bit for every possible subset of controller labels.
    return [sum(1 << subset for subset in range(1 << n) if subset & (1 << i)) for i in range(n)]


def branching(h, adaptive):
    return h >= 3 and h % 2 == 1 and adaptive


def frame(gains, h, q, adaptive):
    if branching(h, adaptive):
        return possible_groups(gains, h//2, q)
    return [tuple(range(len(gains)))]


@lru_cache(maxsize=16000)
def minimum_memory(gains, h, q, t, side, adaptive):
    """Find the smallest code size at t-epsilon, t or t+epsilon, with exact ties."""
    loss = (t, F(side), F(0))
    if loss < ZERO:
        return len(gains)+1
    m = h//2
    n = len(gains)
    all_codes = (1 << (1 << n))-1
    feasible = all_codes
    table = presence(n)
    for group in frame(gains, h, q, adaptive):
        pairs = list(combinations_with_replacement(group, 2))
        peaks = {ZERO}
        if h % 2:
            for i, j in pairs:
                if i != j:
                    extra = (2*q/(gains[j]-gains[i])-m, F(0), F(1))
                    if ZERO < extra < ONE:
                        peaks.add(extra)
        possible = 0
        for extra in peaks:
            allowed = feasible
            for i, j in pairs:
                if times(add(times(ONE, m), extra), gains[j]-gains[i]) > times(ONE, 2*q):
                    continue
                options = 0
                for k, b in enumerate(gains):
                    if effective(gains[i], gains[j], b, loss, extra, branching(h, adaptive)):
                        options |= table[k]
                allowed &= options
                if not allowed:
                    break
            possible |= allowed
        feasible &= possible
        if not feasible:
            break
    return min((s.bit_count() for s in range(1 << n) if feasible & (1 << s)), default=n+1)


def delivered(gains, h, q, adaptive, budget, row, offset):
    t = F(row["loss"])
    quoted = F(row["infimum"])
    slots = row["slots"]
    check(slots == sorted(set(slots)) and 0 < len(slots) <= budget and 0 <= slots[0]
          and slots[-1] < len(gains), "invalid labels")
    check(row["adaptive"] == branching(h, adaptive), "wrong controller class")
    check((t == quoted if row["attained"] else quoted < t <= quoted+offset), "approximation")
    for group, raw in zip(frame(gains, h, q, adaptive), row["peaks"], strict=True):
        v = F(raw)
        check(0 <= v < 1 and (h % 2 or v == 0), "invalid extra probe")
        for i, j in combinations_with_replacement(group, 2):
            if (h//2+v)*(gains[j]-gains[i]) <= 2*q:
                b = max((gains[k] for k in slots if k <= i), default=None)
                check(b is not None and effective(gains[i], gains[j], b, times(ONE, t),
                                                 times(ONE, v), row["adaptive"]), "bad delivery")


def audit(report, raw):
    plan = json.loads(raw)
    check(report["protocol"] == plan and report["sha256"] == sha256(raw).hexdigest()
          and report["study"] == "terminal-tracking", "protocol mismatch")
    rows = report["result"]["panels"]
    tests = 0
    domain = product(plan["gains"], plan["horizons"], plan["noise"])
    for (data, h, noise), case in zip(domain, rows, strict=True):
        gains, q = tuple(map(F, data)), F(noise)
        check((data, h, noise) == (case["gains"], case["h"], case["q"]), "panel order")
        for name in ("adaptive", "fixed"):
            adaptive = branching(h, name == "adaptive")
            check(len(case[name]) == len(gains), "budget count")
            for budget, policy in enumerate(case[name], 1):
                t = F(policy["infimum"])
                verdict = [minimum_memory(gains, h, q, t, side, adaptive) <= budget
                           for side in (-1, 0, 1)]
                check(verdict == [False, policy["attained"], True],
                      f"wrong infimum or attainment {data} H={h}, q={q}, M={budget}, {name}")
                delivered(gains, h, q, adaptive, budget, policy, F(plan["offset"]))
                tests += 1
    return tests


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT/"results/terminal-tracking.json.gz")
    with gzip.open(parser.parse_args().archive) as stream:
        n = audit(json.load(stream), (ROOT/"experiments/terminal-tracking.json").read_bytes())
    print("Verified", n, "tracking policies and", 3*n, "symbolic boundary decisions")
