"""Exact independent interval audit of open-loop words for the finite probe theorem."""
import itertools
import json
from fractions import Fraction as F


def common_interval(word, e):
    lo = hi = F(0)
    for u in word:
        # Require overlap of the two disturbance bands at the entering state.
        lo, hi = max(lo, -8 * e - 2 * u), min(hi, 8 * e - 2 * u)
        if lo > hi:
            return None

        def centers(y):
            return (F(5, 8) * y + u / 4, F(7, 8) * y + 3 * u / 4)

        # Both envelopes are increasing, and the feasible polygon is convex.
        lo, hi = max(centers(lo)) - e, min(centers(hi)) + e
    return lo, hi


def boundary(h):
    r = F(7, 8) ** (h - 1)
    return (4 - 3 * r) / (8 * (2 - r))


def audit():
    table = []
    total = 0
    for h in range(1, 9):
        edge = boundary(h)
        counts = {}
        for case, e in [
            ("below", edge - F(1, 10**6)), ("at", edge),
            ("above", edge + F(1, 10**6)), ("quarter", F(1, 4)),
        ]:
            count = sum(common_interval(word, e) is None for word in
                        itertools.product((F(-1, 2), F(1, 2)), repeat=h))
            assert (count > 0) == (e < edge)
            assert (common_interval((F(1, 2),) * h, e) is None) == (e < edge)
            counts[case] = count
            total += 2**h
        table.append({"commands": h, "strict_error_boundary": str(edge),
                      "open_loop_words_that_separate": counts})
    assert common_interval((F(1, 2),), F(1, 8)) == (F(1, 4), F(1, 4))
    return {"word_error_pairs": total, "audit": table}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
