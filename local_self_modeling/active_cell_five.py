"""Finite construction family for an upper bound on active circuitry."""

from itertools import product

from .active_cell_bound import ESSENTIAL
from .active_cells import annotate, deploy
from .joint_emergence import protocol
from .undifferentiated_cells import FULL, samples, update

STUDY = "active-cell-five"


def evidence():
    first, second = samples("standard")
    winner = None
    total = 0
    for d, m, j, h in product((6, 9), (6, 9), ESSENTIAL, range(16)):
        if h & 1 == (h >> 2) & 1:
            continue
        base = ((3, 5, d), (6, 7, m), (2, 7, j), (1, 5, h))
        # X has no path to D through the other cells. Cache the complete
        # deployment result by the actual second command.
        initial = update(base, (0,) * 4, FULL ^ first, 0, 0)
        valid = set()
        for command in (0, first, FULL ^ first, FULL):
            frozen = update(base, initial, FULL ^ second ^ command, 0, 0)
            if deploy(base, 0, frozen) == FULL:
                valid.add(command)
        if not valid:
            continue
        for extra in product(range(9), range(9), range(16)):
            cells = (*base, extra)
            state = update(cells, (0,) * 5, FULL ^ first, 0, 0)
            for socket, value in enumerate(state):
                if value != FULL:
                    continue
                for command, route in enumerate(state):
                    if route not in valid:
                        continue
                    after = update(cells, state, FULL ^ second ^ route, 0, 0)
                    for release in range(5):
                        if not state[release] and after[release] == FULL:
                            total += 1
                            if winner is None:
                                ports = [socket, command, release, 0]
                                winner = dict(cells=list(map(list, cells)), outputs=ports,
                                              analysis=annotate(cells, ports))
    return dict(protocol(STUDY), candidates=2*2*10*8*9*9*16*125, perfect=total, first=winner)
