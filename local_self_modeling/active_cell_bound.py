"""Exact four-cell expressivity after normalizing roles forced by timing."""

from itertools import permutations, product

from .active_cells import deploy
from .evidence import check_replay
from .joint_emergence import protocol
from .undifferentiated_cells import FULL, samples, update

STUDY = "active-cell-bound"
# The two input columns both matter iff neither single-variable truth table fits.
ESSENTIAL = tuple(t for t in range(16) if t not in (0, 3, 5, 10, 12, 15))


def candidates():
    # D always reads goal and M. The late mux M must use J, in either slot.
    for d, (a, b), m, old, j in product((6, 9), permutations(range(4), 2), ESSENTIAL,
                                       range(4), ESSENTIAL):
        if 2 not in (a, b):
            continue
        fixed = (3, 5, d), (4 + a, 4 + b, m), (2, 4 + old, j)
        for other, h in product(range(8), range(16)):
            # If H cannot distinguish the two first replies the second probe
            # cannot retrieve a bit lost before that probe.
            if (h & 1) != (h >> (3 if other == 1 else 2) & 1):
                yield (*fixed, (1, other, h))


def evidence():
    first, second = samples("standard")
    count = winners = 0
    example = None
    for cells in candidates():
        state = update(cells, (0,) * 4, FULL ^ first, 0, 0)
        sockets = [i for i, v in enumerate(state) if v == FULL]
        if not sockets or 0 not in state:
            continue
        # Only H can carry the second reply, so an always-high release
        # cell must be one of D, M or J. All legal sockets give the same pulse.
        for command, action in enumerate(state):
            frozen = update(cells, state, FULL ^ second ^ action, 0, 0)
            releases = [i for i, v in enumerate(frozen) if v == FULL and not state[i]]
            if not releases:
                continue
            count += len(sockets) * len(releases)
            if deploy(cells, 0, frozen) == FULL:
                winners += len(sockets) * len(releases)
                if example is None:
                    example = dict(cells=list(map(list, cells)), outputs=[sockets[0], command, releases[0], 0])
    return dict(protocol(STUDY), normalized=2*6*16*4*16*8*16*4**3, after_filters=count,
                perfect=winners, example=example)


def verify(report):
    from .active_cell_bound_reference import census
    count, winners, first = census()
    check_replay(report, dict(protocol(STUDY), normalized=100663296, after_filters=count,
                              perfect=winners, example=first), STUDY)
    return 100663296
