"""Classify all truth-table factorizations of the two-address selector."""

from itertools import product

from .active_cell_bound import ESSENTIAL
from .active_cell_organization import analyze
from .active_cells import annotate
from .joint_emergence import protocol
from .undifferentiated_cells import rules

STUDY = "active-cell-parity"
CONTROL = [[1,1,3], [4,0,12], [5,2,11], [4,2,7], [6,7,7], [8,3,6]]
OUTPUTS = [3,5,5,5]


def census(dual):
    # Low nibble: query 0; high nibble: query 1. Body order 00,01,10,11.
    lut = rules()
    branches = {(column, t): lut[t](240, 17*column) & 255
                for column, t in product(range(16), ESSENTIAL)}
    right = branches if dual else {(column, None): 17*column for column in range(16)}
    rows = []
    exceptions = []
    for (x, f), a in branches.items():
        for (y, g), b in right.items():
            for m, combine in enumerate(lut):
                if combine(a, b) & 255 != 0xac:
                    continue
                row = [x, f, y, g, m]
                rows.append(row)
                if dual:
                    varied, constant = ((x, a), (y, b)) if a & 15 not in (0, 15) else ((y, b), (x, a))
                    holds = (varied[0] in (3, 12) and varied[1] & 15 in (3, 12)
                             and constant[0] in (5, 10) and constant[1] & 15 in (0, 15))
                else:
                    holds = x in (6, 9)
                if not holds:
                    exceptions.append(row)
    return dict(candidates=len(branches)*len(right)*16, solutions=rows, exceptions=exceptions)


def evidence():
    control = dict(seed=None, cells=CONTROL, outputs=OUTPUTS)
    return dict(protocol(STUDY), single=census(False), dual=census(True),
                control=annotate(CONTROL, OUTPUTS), organization=analyze(control))
