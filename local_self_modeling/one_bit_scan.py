"""Symbolic scan on the subgraph with a calibrated reference column."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

SPACE = 7**8
ALL = (1 << SPACE)-1
ENCODER = tuple(f for f in range(256) if f & 0x66 == 0)
DECODER = tuple(f for f in range(256) if f & 0x99 == 0)


@lru_cache(maxsize=1)
def digit_columns():
    by_index = []
    for index in range(8):
        width = 7**index
        column = (1 << width)-1
        for power in range(index+1, 8):
            column = sum(column << (k*7**power) for k in range(7))
        by_index.append([column << (value*width) for value in range(7)])
    return by_index


def packed(number):
    """Translate the index among nonzero digits into the auxiliary octal table."""
    return sum((1+number//7**i % 7) << (3*i) for i in range(8))


def moves(flags, relation):
    """32 states of the two encoders, two auxiliary decoder entries and flag."""
    tables = list(product(range(2), repeat=5))
    index = {row: i for i, row in enumerate(tables)}
    fixed, variable = [], []
    for s, table in enumerate(tables):
        arow, brow = [], []
        for b in (0, 1):
            m, flag = table[b], table[4]
            if m != b:
                new = list(table)
                new[b] ^= 1
                new[4] ^= (flags >> (4*flag+3*m)) & 1
                arow.append(index[tuple(new)])
            a = table[2+m]
            if a != b ^ relation:
                options = []
                for edit in range(1, 8):
                    new = list(table)
                    new[b] ^= edit & 1
                    new[2+m] ^= (edit >> 1) & 1
                    new[4] ^= edit >> 2
                    options.append(index[tuple(new)])
                brow.append((4*flag+2*m+a, options))
        fixed.append(arow)
        variable.append(brow)
    return fixed, variable


def universal(flags, relation):
    fixed, variable = moves(flags, relation)
    digit = digit_columns()
    done = [0]*32
    while True:
        changed = False
        for s, (row, choices) in enumerate(zip(fixed, variable)):
            value = ALL
            for t in row:
                value &= done[t]
            for pos, children in choices:
                solved = 0
                for mask, t in zip(digit[pos], children):
                    solved |= mask & done[t]
                value &= solved
            if value != done[s]:
                done[s] = value
                changed = True
        if not changed:
            break
    bits = ALL
    for v in done:
        bits &= v
    return bits


def sweep(flags):
    left = universal(flags, 0)
    joint = left & universal(flags, 1)
    rules = []
    while joint:
        bit = joint & -joint
        rules.append(packed(bit.bit_length()-1))
        joint -= bit
    return [flags, left.bit_count(), rules]


def panel():
    with ProcessPoolExecutor(max_workers=3) as pool:
        return list(pool.map(sweep, ENCODER))
