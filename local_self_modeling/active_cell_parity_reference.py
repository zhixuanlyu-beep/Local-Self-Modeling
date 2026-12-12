"""Independent scalar decomposition by the constraints on the combiner."""

from itertools import product

from .active_cell_organization_reference import scalar as organization
from .active_cells_reference import scalar
from .evidence import check_replay
from .joint_emergence import protocol


def enumerate_rows(dual):
    tables = [tuple((code // 2**k) % 2 for k in range(4)) for code in range(16)]
    sensitive = [i for i, t in enumerate(tables) if t[:2] != t[2:] and t[::2] != t[1::2]]
    solutions, exceptions = [], []
    for x, f, y, g in product(range(16), sensitive, range(16), sensitive if dual else [None]):
        forced = {}
        for i, q in product(range(4), range(2)):
            left = tables[f][2*q + tables[x][i]]
            right = tables[y][i] if g is None else tables[g][2*q + tables[y][i]]
            need = divmod(i, 2)[q]
            if forced.setdefault(2*left+right, need) != need:
                break
        else:
            for m, table in enumerate(tables):
                if any(table[k] != v for k, v in forced.items()):
                    continue
                row = [x, f, y, g, m]
                solutions.append(row)
                if dual:
                    def matches(column, branch, address):
                        return (all(tables[column][i] ^ tables[column][0] == divmod(i, 2)[address]
                                    for i in range(4))
                                and (tables[branch][0] == tables[branch][1]) == bool(address))
                    valid = any(matches(x, f, j) and matches(y, g, 1-j) for j in range(2))
                else:
                    valid = all(tables[x][2*a+b] ^ tables[x][0] == a ^ b for a, b in product(range(2), repeat=2))
                if not valid:
                    exceptions.append(row)
    return dict(candidates=16**3 * (100 if dual else 10), solutions=solutions, exceptions=exceptions)


def verify(report):
    cells = [[1,1,3], [4,0,12], [5,2,11], [4,2,7], [6,7,7], [8,3,6]]
    ports = [3,5,5,5]
    expected = dict(protocol("active-cell-parity"), single=enumerate_rows(False), dual=enumerate_rows(True),
                    control=scalar(cells, ports), organization=organization(dict(seed=None, cells=cells, outputs=ports)))
    check_replay(report, expected, "selector parity proof and upper witness")
    return sum(expected[k]["candidates"] for k in ("single", "dual"))
