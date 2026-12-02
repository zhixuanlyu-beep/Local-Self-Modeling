"""Exact common ranks for finite signals under bounded differential offsets."""

from fractions import Fraction


def common_order(signals, diameter):
    """Return ordered tie classes and feasible corrected signals, or None."""
    rows = [tuple(map(Fraction, row)) for row in signals]
    size = len(rows[0]) if rows else 0
    diameter = Fraction(diameter)
    if size == 0 or diameter < 0 or any(len(row) != size for row in rows):
        raise ValueError("Expected nonempty, equal-length signals and a nonnegative offset diameter")

    reachable = [{i} for i in range(size)]
    strict = set()
    for first in range(size):
        for second in range(size):
            if first == second:
                continue
            gap = max(row[second]-row[first] for row in rows)
            if gap >= diameter:
                reachable[first].add(second)
            if gap > diameter:
                strict.add((first, second))

    for pivot in range(size):
        for following in reachable:
            if pivot in following:
                following.update(reachable[pivot])
    if any(first in reachable[second] for first, second in strict):
        return None

    levels = []
    for first in range(size):
        tied = tuple(second for second in reachable[first] if first in reachable[second])
        if first == min(tied):
            levels.append(tuple(sorted(tied)))
    levels = sorted(levels, key=lambda level: sum(level[0] in reachable[other[0]] for other in levels if level != other))
    return levels, [_corrected_levels(row, levels, diameter) for row in rows]


def _corrected_levels(row, levels, diameter):
    lower = [max(row[i] for i in level) for level in levels]
    upper = [min(row[i] for i in level)+diameter for level in levels]
    pair_slacks = [(upper[j]-lower[i])/(j-i) for j in range(len(levels)) for i in range(j)]
    step = min(pair_slacks, default=Fraction(1))/2
    adjusted = list(row)
    for j, level in enumerate(levels):
        value = max(lower[i]+(j-i)*step for i in range(j+1))
        for index in level:
            adjusted[index] = value
    return adjusted
