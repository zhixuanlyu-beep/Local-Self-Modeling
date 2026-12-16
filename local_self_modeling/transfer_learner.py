"""Constructive zero-error controller for sequential affine tasks.

The only observation is succeeds(address, command, goal). The initial tuple
contains a zero per address unless old coordinates have already been learned.
Each call returns the effect table and the coordinate tuple for the next task.
"""

from collections import defaultdict
from functools import reduce
from operator import xor


def learn(coordinates, succeeds, *, independent=False):
    """Request one outcome at a time. The caller supplies a stable fixture.

    independent=True is only for an advance course guaranteed to add a
    coordinate. The contract cannot be verified from the sampled bits alone.
    """
    groups = defaultdict(list)
    for address, label in enumerate(coordinates):
        if type(label) is not int or label < 0:
            raise ValueError("coordinate labels must be nonnegative integers")
        groups[label].append(address)
    size, count = len(coordinates), len(groups)
    if (size < 2 or size & (size - 1) or count & (count - 1)
            or set(groups) != set(range(count))
            or any(len(row) * count != size for row in groups.values())):
        raise ValueError("expected equally populated binary coordinates")
    width = size // count
    if independent and width == 1:
        raise ValueError("no hidden coordinate remains")

    replies = {}

    def probe(address):
        if address not in replies:
            ok = succeeds(address, 0, 0)
            if type(ok) not in (bool, int) or ok not in (0, 1):
                raise ValueError("expected a binary success receipt")
            replies[address] = int(not ok)
        return replies[address]

    if not independent:
        offset = probe(groups[0][0])
        independent = any(probe(a) != offset for a in groups[0][1:width // 2 + 1])
        if not independent:
            weights = [probe(groups[1 << i][0]) ^ offset for i in range(count.bit_length() - 1)]
            result = [reduce(xor, (w for i, w in enumerate(weights) if label >> i & 1), offset)
                      for label in range(count)]
            return tuple(result[label] for label in coordinates), tuple(coordinates)

    # Each fiber must be balanced. Stop as soon as one value has filled
    # its quota. Cached answers from the first fiber are used only once.
    table = [None] * size
    for row in groups.values():
        left = [width // 2, width // 2]
        for address in row:
            value = probe(address) if all(left) else int(left[0] == 0)
            left[value] -= 1
            table[address] = value
    return tuple(table), tuple(label + count * value for label, value in zip(coordinates, table))
